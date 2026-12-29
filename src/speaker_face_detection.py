
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


KEYFRAME_INTERVAL = 10
MIN_SFD_CONFIDENCE = 0.50
DUPLICATE_IOU_THRESHOLD = 0.50
MAX_TRACK_AGE = 12
MIN_TRACK_POINTS = 5


def _valid_detection(item: dict, width: int, height: int):
    try:
        x1 = max(0, min(width, int(round(item["x1"]))))
        y1 = max(0, min(height, int(round(item["y1"]))))
        x2 = max(0, min(width, int(round(item["x2"]))))
        y2 = max(0, min(height, int(round(item["y2"]))))
        confidence = float(item.get("confidence", 0.0))
    except (KeyError, TypeError, ValueError):
        return None

    if x2 <= x1 or y2 <= y1:
        return None

    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "confidence": confidence,
    }


def _iou(a: dict, b: dict) -> float:
    left = max(a["x1"], b["x1"])
    top = max(a["y1"], b["y1"])
    right = min(a["x2"], b["x2"])
    bottom = min(a["y2"], b["y2"])

    intersection = max(0, right - left) * max(0, bottom - top)

    area_a = (
        (a["x2"] - a["x1"])
        * (a["y2"] - a["y1"])
    )

    area_b = (
        (b["x2"] - b["x1"])
        * (b["y2"] - b["y1"])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def _remove_duplicates(detections: list[dict]) -> list[dict]:
    """Keep the stronger detection when two models detect the same face."""

    ordered = sorted(
        detections,
        key=lambda item: item["confidence"],
        reverse=True,
    )

    kept = []

    for candidate in ordered:
        duplicate = any(
            _iou(candidate, existing) >= DUPLICATE_IOU_THRESHOLD
            for existing in kept
        )

        if not duplicate:
            kept.append(candidate)

    return kept


def _sfd_detections(detector, frame: np.ndarray) -> list[dict]:
    rgb = frame[..., ::-1].copy()

    predictions = detector.face_detector.detect_from_batch(
        np.asarray([rgb])
    )

    if not predictions or predictions[0] is None:
        return []

    height, width = frame.shape[:2]
    output = []

    for detection in predictions[0]:
        if len(detection) < 5:
            continue

        try:
            x1, y1, x2, y2 = (
                float(value) for value in detection[:4]
            )
            confidence = float(detection[4])
        except (TypeError, ValueError):
            continue

        if confidence < MIN_SFD_CONFIDENCE:
            continue

        item = _valid_detection({
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "confidence": confidence,
        }, width, height)

        if item is not None:
            output.append(item)

    return output


def _universal_detections(
    universal_detector,
    frame: np.ndarray,
) -> list[dict]:
    if universal_detector is None:
        return []

    height, width = frame.shape[:2]
    output = []

    for detection in universal_detector.detect(frame):
        item = _valid_detection(
            detection,
            width,
            height,
        )

        if item is not None:
            output.append(item)

    return output


def _new_track(track_id: int, detection: dict, gray: np.ndarray):
    track = {
        "id": track_id,
        "box": dict(detection),
        "points": None,
        "age": 0,
        "history": [],
        "motion_score": 0.0,
        "motion_samples": 0,
        "previous_mouth": None,
    }

    _refresh_points(track, gray)
    return track


def _refresh_points(track: dict, gray: np.ndarray) -> None:
    box = track["box"]

    height, width = gray.shape[:2]

    mask = np.zeros((height, width), dtype=np.uint8)

    x1 = max(0, box["x1"])
    y1 = max(0, box["y1"])
    x2 = min(width, box["x2"])
    y2 = min(height, box["y2"])

    if x2 <= x1 or y2 <= y1:
        track["points"] = None
        return

    mask[y1:y2, x1:x2] = 255

    track["points"] = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=35,
        qualityLevel=0.01,
        minDistance=4,
        mask=mask,
        blockSize=5,
    )


def _track_box(track: dict, previous_gray, current_gray) -> None:
    points = track["points"]

    if points is None or len(points) < MIN_TRACK_POINTS:
        _refresh_points(track, current_gray)
        track["age"] += 1
        return

    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            20,
            0.03,
        ),
    )

    if next_points is None or status is None:
        track["points"] = None
        track["age"] += 1
        return

    good = status.reshape(-1) == 1

    old = points.reshape(-1, 2)[good]
    new = next_points.reshape(-1, 2)[good]

    if len(new) < MIN_TRACK_POINTS:
        track["points"] = None
        track["age"] += 1
        return

    displacement = np.median(new - old, axis=0)

    dx = int(round(float(displacement[0])))
    dy = int(round(float(displacement[1])))

    box = track["box"]

    box["x1"] += dx
    box["x2"] += dx
    box["y1"] += dy
    box["y2"] += dy

    height, width = current_gray.shape[:2]

    box["x1"] = max(0, min(width, box["x1"]))
    box["x2"] = max(0, min(width, box["x2"]))
    box["y1"] = max(0, min(height, box["y1"]))
    box["y2"] = max(0, min(height, box["y2"]))

    track["points"] = new.reshape(-1, 1, 2).astype(np.float32)
    track["age"] += 1


def _associate_detections(
    tracks: list[dict],
    detections: list[dict],
    gray: np.ndarray,
) -> list[dict]:
    unmatched = set(range(len(detections)))

    for track in tracks:
        if not unmatched:
            break

        best_index = None
        best_score = -1.0

        for index in unmatched:
            candidate = detections[index]
            overlap = _iou(track["box"], candidate)

            a = track["box"]
            center_a = (
                (a["x1"] + a["x2"]) / 2,
                (a["y1"] + a["y2"]) / 2,
            )

            center_b = (
                (candidate["x1"] + candidate["x2"]) / 2,
                (candidate["y1"] + candidate["y2"]) / 2,
            )

            distance = float(np.hypot(
                center_a[0] - center_b[0],
                center_a[1] - center_b[1],
            ))

            scale = max(
                1.0,
                (a["x2"] - a["x1"]) * 0.5,
                (a["y2"] - a["y1"]) * 0.5,
            )

            proximity = max(0.0, 1.0 - distance / (scale * 2.5))
            score = overlap * 0.75 + proximity * 0.25

            if score > best_score:
                best_score = score
                best_index = index

        if best_index is not None and best_score >= 0.20:
            track["box"] = dict(detections[best_index])
            track["age"] = 0
            _refresh_points(track, gray)
            unmatched.remove(best_index)

    next_id = max(
        (track["id"] for track in tracks),
        default=-1,
    ) + 1

    for index in sorted(unmatched):
        tracks.append(
            _new_track(
                next_id,
                detections[index],
                gray,
            )
        )
        next_id += 1

    return [
        track
        for track in tracks
        if track["age"] <= MAX_TRACK_AGE
    ]


def _mouth_motion(track: dict, gray: np.ndarray) -> None:
    box = track["box"]

    width = box["x2"] - box["x1"]
    height = box["y2"] - box["y1"]

    if width < 12 or height < 12:
        return

    x1 = box["x1"] + int(width * 0.18)
    x2 = box["x1"] + int(width * 0.82)
    y1 = box["y1"] + int(height * 0.58)
    y2 = box["y1"] + int(height * 0.92)

    mouth = gray[y1:y2, x1:x2]

    if mouth.size == 0:
        return

    mouth = cv2.resize(
        mouth,
        (32, 16),
        interpolation=cv2.INTER_AREA,
    )

    previous = track["previous_mouth"]

    if previous is not None:
        difference = cv2.absdiff(mouth, previous)
        track["motion_score"] += float(np.mean(difference))
        track["motion_samples"] += 1

    track["previous_mouth"] = mouth


def detect_speaker_boxes(
    sfd_detector,
    video_path: Path,
    speaker: str,
    universal_detector_factory,
    pads: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> list[tuple[int, int, int, int] | None]:
    """
    Detect on every 10th frame.
    Track between keyframes.
    Use Universal only when SFD returns fewer than two faces.
    Select the most active mouth track, not a fixed screen side.
    """

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(f"Cannot open source video: {video_path}")

    universal_detector = None
    tracks: list[dict] = []
    previous_gray = None
    output_by_track: dict[int, list] = {}
    frame_count = 0

    try:
        while True:
            ok, frame = capture.read()

            if not ok:
                break

            frame_count += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if previous_gray is not None:
                for track in tracks:
                    _track_box(track, previous_gray, gray)

            if (frame_count - 1) % KEYFRAME_INTERVAL == 0:
                sfd = _sfd_detections(sfd_detector, frame)

                if len(sfd) < 2:
                    if universal_detector is None:
                        universal_detector = universal_detector_factory()

                    fallback = _universal_detections(
                        universal_detector,
                        frame,
                    )

                    detections = _remove_duplicates(
                        sfd + fallback
                    )

                    print(
                        f"[face-detection] {speaker} "
                        f"frame={frame_count}: SFD={len(sfd)}, "
                        f"Universal={len(fallback)}",
                        flush=True,
                    )

                else:
                    detections = sfd

                tracks = _associate_detections(
                    tracks,
                    detections,
                    gray,
                )

            for track in tracks:
                _mouth_motion(track, gray)

                output_by_track.setdefault(
                    track["id"],
                    [],
                )

                output_by_track[track["id"]].append(
                    dict(track["box"])
                )

            previous_gray = gray

    finally:
        capture.release()

    if frame_count == 0 or not tracks:
        return [None] * frame_count

    scored = []

    for track in tracks:
        samples = track["motion_samples"]

        average_motion = (
            track["motion_score"] / samples
            if samples
            else 0.0
        )

        scored.append((average_motion, track))

    scored.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    selected_score, selected_track = scored[0]

    if len(scored) > 1:
        second_score = scored[1][0]
        print(
            f"[face-selection] {speaker}: "
            f"top_motion={selected_score:.3f}, "
            f"second_motion={second_score:.3f}",
            flush=True,
        )

    selected_history = output_by_track.get(
        selected_track["id"],
        [],
    )

    # The tracking history is aligned to processed frames.
    # Missing entries are preserved as None rather than guessed.
    boxes = []

    pady1, pady2, padx1, padx2 = pads

    for item in selected_history:
        if item is None:
            boxes.append(None)
            continue

        x1 = max(0, item["x1"] - padx1)
        x2 = min(WIDTH_LIMIT, item["x2"] + padx2)
        y1 = max(0, item["y1"] - pady1)
        y2 = min(HEIGHT_LIMIT, item["y2"] + pady2)

        if x2 <= x1 or y2 <= y1:
            boxes.append(None)
        else:
            boxes.append((y1, y2, x1, x2))

    if len(boxes) < frame_count:
        boxes.extend([None] * (frame_count - len(boxes)))

    return boxes[:frame_count]


WIDTH_LIMIT = 1280
HEIGHT_LIMIT = 720
