
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


KEYFRAME_INTERVAL = 10
MIN_CONFIDENCE = 0.50
MAX_TRACKS = 4
TRACK_POINTS = 30

ALGORITHM_VERSION = "sfd-universal-klt-mouth-motion-v2"


def _valid_box(box, width, height) -> bool:
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        return False

    y1, y2, x1, x2 = [int(v) for v in box]

    return (
        0 <= y1 < y2 <= height
        and 0 <= x1 < x2 <= width
    )


def _iou(a, b) -> float:
    ay1, ay2, ax1, ax2 = a
    by1, by2, bx1, bx2 = b

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union else 0.0


def _nms(detections, threshold=0.45):
    ordered = sorted(
        detections,
        key=lambda d: d["confidence"],
        reverse=True,
    )

    kept = []

    for candidate in ordered:
        box = (
            candidate["y1"],
            candidate["y2"],
            candidate["x1"],
            candidate["x2"],
        )

        if any(
            _iou(
                box,
                (
                    other["y1"],
                    other["y2"],
                    other["x1"],
                    other["x2"],
                ),
            ) > threshold
            for other in kept
        ):
            continue

        kept.append(candidate)

    return kept


def _sfd_detect(detector, frame):
    rgb = frame[..., ::-1].copy()

    predictions = detector.face_detector.detect_from_batch(
        np.expand_dims(rgb, axis=0)
    )

    if not predictions:
        return []

    raw = predictions[0]

    if raw is None:
        return []

    height, width = frame.shape[:2]
    detections = []

    for item in raw:
        if len(item) < 5:
            continue

        try:
            x1, y1, x2, y2 = [
                float(v) for v in item[:4]
            ]
            confidence = float(item[4])
        except (TypeError, ValueError):
            continue

        x1 = max(0, min(width, int(round(x1))))
        x2 = max(0, min(width, int(round(x2))))
        y1 = max(0, min(height, int(round(y1))))
        y2 = max(0, min(height, int(round(y2))))

        if confidence < MIN_CONFIDENCE:
            continue

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "confidence": confidence,
            "source": "sfd",
        })

    return detections


def _to_box(detection):
    return (
        int(detection["y1"]),
        int(detection["y2"]),
        int(detection["x1"]),
        int(detection["x2"]),
    )


def _points_for_box(gray, box):
    y1, y2, x1, x2 = box

    roi = gray[y1:y2, x1:x2]

    if roi.size == 0:
        return None

    points = cv2.goodFeaturesToTrack(
        roi,
        maxCorners=TRACK_POINTS,
        qualityLevel=0.01,
        minDistance=5,
        blockSize=5,
    )

    if points is None:
        return None

    points[:, 0, 0] += x1
    points[:, 0, 1] += y1

    return points.astype(np.float32)


def _track_box(previous_gray, current_gray, box, points):
    if points is None or len(points) < 4:
        return None, None

    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(
            cv2.TERM_CRITERIA_EPS
            | cv2.TERM_CRITERIA_COUNT,
            30,
            0.01,
        ),
    )

    if next_points is None or status is None:
        return None, None

    good_old = points[status.reshape(-1) == 1]
    good_new = next_points[status.reshape(-1) == 1]

    if len(good_new) < 4:
        return None, None

    displacement = np.median(
        good_new - good_old,
        axis=0,
    ).reshape(2)

    dx, dy = [
        int(round(float(v)))
        for v in displacement
    ]

    y1, y2, x1, x2 = box
    height, width = current_gray.shape[:2]

    updated = (
        max(0, min(height, y1 + dy)),
        max(0, min(height, y2 + dy)),
        max(0, min(width, x1 + dx)),
        max(0, min(width, x2 + dx)),
    )

    if not _valid_box(updated, width, height):
        return None, None

    return (
        updated,
        good_new.reshape(-1, 1, 2).astype(np.float32),
    )


def _mouth_motion_score(previous_gray, current_gray, box):
    """
    Compare lower-face temporal change against upper-face change.
    This is a heuristic, not a guaranteed speech recognizer.
    """

    y1, y2, x1, x2 = box

    previous = previous_gray[y1:y2, x1:x2]
    current = current_gray[y1:y2, x1:x2]

    if previous.size == 0 or current.size == 0:
        return 0.0

    if previous.shape != current.shape:
        return 0.0

    height = current.shape[0]

    if height < 20:
        return 0.0

    previous = cv2.resize(previous, (64, 64))
    current = cv2.resize(current, (64, 64))

    difference = cv2.absdiff(
        previous,
        current,
    ).astype(np.float32)

    upper_motion = float(np.mean(difference[:36, :]))
    lower_motion = float(np.mean(difference[36:, :]))

    return max(
        0.0,
        lower_motion - upper_motion * 0.65,
    )


def _match_detections(tracks, detections, gray, frame_index):
    height, width = gray.shape[:2]
    unmatched = set(range(len(detections)))

    candidates = []

    for track_index, track in enumerate(tracks):
        if track["box"] is None:
            continue

        for detection_index, detection in enumerate(detections):
            overlap = _iou(
                track["box"],
                _to_box(detection),
            )

            if overlap > 0.10:
                candidates.append(
                    (overlap, track_index, detection_index)
                )

    candidates.sort(reverse=True)

    matched_tracks = set()

    for _, track_index, detection_index in candidates:
        if track_index in matched_tracks:
            continue

        if detection_index not in unmatched:
            continue

        box = _to_box(detections[detection_index])

        track = tracks[track_index]
        track["box"] = box
        track["points"] = _points_for_box(gray, box)
        track["history"][frame_index] = box

        matched_tracks.add(track_index)
        unmatched.remove(detection_index)

    # IMPORTANT:
    # A track not matched at this keyframe must not keep its old box.
    # Otherwise KLT may continue tracking a stale face.
    for track_index, track in enumerate(tracks):
        if track_index not in matched_tracks:
            track["box"] = None
            track["points"] = None

    for detection_index in sorted(unmatched):
        if len(tracks) >= MAX_TRACKS:
            break

        box = _to_box(detections[detection_index])

        if not _valid_box(box, width, height):
            continue

        tracks.append({
            "box": box,
            "points": _points_for_box(gray, box),
            "history": [None] * frame_index + [box],
            "score": 0.0,
            "score_samples": 0,
        })


def detect_speaker_boxes(
    video_path,
    sfd_detector,
    universal_detector_factory,
    pads=(0, 0, 0, 0),
):
    """
    Returns one frame-aligned list of (y1,y2,x1,x2) boxes or None.

    SFD runs every 10th frame.
    Universal runs only when SFD finds fewer than two valid faces.
    KLT tracks faces between keyframes.
    """

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(
            f"Cannot open video for face detection: {video_path}"
        )

    universal_detector = None
    tracks = []
    previous_gray = None
    frame_count = 0

    pady1, pady2, padx1, padx2 = pads

    try:
        while True:
            ok, frame = capture.read()

            if not ok:
                break

            height, width = frame.shape[:2]
            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY,
            )

            # Keep every existing track history aligned to this frame.
            for track in tracks:
                track["history"].append(None)

            keyframe = (
                frame_count % KEYFRAME_INTERVAL == 0
                or previous_gray is None
            )

            if keyframe:
                detections = _sfd_detect(
                    sfd_detector,
                    frame,
                )

                if len(detections) < 2:
                    if universal_detector is None:
                        universal_detector = (
                            universal_detector_factory()
                        )

                    fallback = universal_detector.detect(frame)

                    detections.extend(fallback)

                    print(
                        f"[face-detection] frame={frame_count} "
                        f"SFD insufficient; universal fallback "
                        f"returned {len(fallback)} candidates",
                        flush=True,
                    )

                # NMS must run for SFD-only detections too.
                detections = _nms(detections)

                _match_detections(
                    tracks,
                    detections,
                    gray,
                    frame_count,
                )

            else:
                for track in tracks:
                    if track["box"] is None:
                        continue

                    new_box, new_points = _track_box(
                        previous_gray,
                        gray,
                        track["box"],
                        track["points"],
                    )

                    if new_box is None:
                        track["box"] = None
                        track["points"] = None
                        continue

                    track["box"] = new_box
                    track["points"] = new_points
                    track["history"][frame_count] = new_box

            if previous_gray is not None:
                for track in tracks:
                    box = track["history"][frame_count]

                    if box is None:
                        continue

                    score = _mouth_motion_score(
                        previous_gray,
                        gray,
                        box,
                    )

                    track["score"] += score
                    track["score_samples"] += 1

            previous_gray = gray
            frame_count += 1

    finally:
        capture.release()

    if frame_count == 0:
        raise RuntimeError(
            f"No frames found in {video_path}"
        )

    if not tracks:
        print(
            f"[face-detection] No face tracks found: {video_path}",
            flush=True,
        )
        return [None] * frame_count

    for track in tracks:
        track["history"] = (
            track["history"][:frame_count]
            + [None] * max(
                0,
                frame_count - len(track["history"]),
            )
        )

    def average_score(track):
        samples = track["score_samples"]

        if samples <= 0:
            return 0.0

        return track["score"] / samples

    ranked = sorted(
        tracks,
        key=average_score,
        reverse=True,
    )

    selected = ranked[0]

    best_score = average_score(selected)
    second_score = (
        average_score(ranked[1])
        if len(ranked) > 1
        else 0.0
    )

    margin = best_score - second_score

    print(
        "[speaker-selection] "
        f"best_motion={best_score:.4f} "
        f"second_motion={second_score:.4f} "
        f"margin={margin:.4f} "
        f"track_count={len(tracks)}",
        flush=True,
    )

    if not any(
        box is not None
        for box in selected["history"]
    ):
        return [None] * frame_count

    result = []

    for box in selected["history"]:
        if box is None:
            result.append(None)
            continue

        y1, y2, x1, x2 = box

        padded = (
            max(0, y1 - pady1),
            min(height, y2 + pady2),
            max(0, x1 - padx1),
            min(width, x2 + padx2),
        )

        result.append(
            padded
            if _valid_box(padded, width, height)
            else None
        )

    if len(result) != frame_count:
        raise RuntimeError(
            "Internal tracking alignment error: "
            f"{len(result)} boxes for {frame_count} frames."
        )

    return result
