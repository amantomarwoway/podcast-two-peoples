```python
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


KEYFRAME_INTERVAL = 10
MIN_CONFIDENCE = 0.50
MAX_TRACKS = 1
TRACK_POINTS = 100

ALGORITHM_VERSION = "sfd-universal-template-klt-speaker-roi-v4-stabilized"

# Normalized 1280x720 coordinates: (y1, y2, x1, x2)
# Rohan = right/yellow character
# Tarun = left/blue character
SPEAKER_FACE_SEEDS = {
    "rohan": (90, 490, 650, 1010),
    "tarun": (60, 470, 80, 600),
}

SPEAKER_SEARCH_X = {
    "rohan": (500, 1280),
    "tarun": (0, 700),
}

TEMPLATE_SCALES = (
    0.70, 0.80, 0.90, 1.00, 1.10,
    1.20, 1.30, 1.40, 1.50,
)

TEMPLATE_MATCH_MIN = 0.48
TEMPLATE_UPDATE_MIN = 0.68


def _valid_box(box: Any, width: int, height: int) -> bool:
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        return False

    try:
        y1, y2, x1, x2 = (int(v) for v in box)
    except (TypeError, ValueError):
        return False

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

    union = area_a + area_b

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

    if not predictions or predictions[0] is None:
        return []

    height, width = frame.shape[:2]
    detections = []

    for item in predictions[0]:
        if len(item) < 5:
            continue

        try:
            x1, y1, x2, y2 = (
                float(v) for v in item[:4]
            )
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
        minDistance=4,
        blockSize=5,
    )

    if points is None or len(points) < 6:
        return None

    points[:, 0, 0] += x1
    points[:, 0, 1] += y1

    return points.astype(np.float32)


def _track_box(previous_gray, current_gray, box, points):
    """Track a face box while rejecting implausible frame-to-frame jumps."""

    if points is None or len(points) < 6:
        return box, None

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
            25,
            0.01,
        ),
    )

    if next_points is None or status is None:
        return box, None

    good_mask = status.reshape(-1) == 1
    good_old = points[good_mask].reshape(-1, 2)
    good_new = next_points[good_mask].reshape(-1, 2)

    if len(good_new) < 6:
        return box, None

    height, width = current_gray.shape[:2]
    y1, y2, x1, x2 = box
    old_w = max(1, x2 - x1)
    old_h = max(1, y2 - y1)
    max_dx = max(4.0, old_w * 0.08)
    max_dy = max(4.0, old_h * 0.08)

    matrix, inliers = cv2.estimateAffinePartial2D(
        good_old,
        good_new,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
    )

    updated = None

    if matrix is not None and np.all(np.isfinite(matrix)):
        inlier_ratio = (
            float(np.count_nonzero(inliers)) / len(inliers)
            if inliers is not None and len(inliers)
            else 0.0
        )

        if inlier_ratio >= 0.45:
            corners = np.array([
                [x1, y1, 1.0],
                [x2, y1, 1.0],
                [x2, y2, 1.0],
                [x1, y2, 1.0],
            ], dtype=np.float32)
            transformed = corners @ matrix.T

            nx1 = max(0, int(np.floor(transformed[:, 0].min())))
            nx2 = min(width, int(np.ceil(transformed[:, 0].max())))
            ny1 = max(0, int(np.floor(transformed[:, 1].min())))
            ny2 = min(height, int(np.ceil(transformed[:, 1].max())))
            candidate = (ny1, ny2, nx1, nx2)

            scale_x = (nx2 - nx1) / old_w
            scale_y = (ny2 - ny1) / old_h
            old_cx = (x1 + x2) / 2.0
            old_cy = (y1 + y2) / 2.0
            new_cx = (nx1 + nx2) / 2.0
            new_cy = (ny1 + ny2) / 2.0

            if (
                _valid_box(candidate, width, height)
                and 0.88 <= scale_x <= 1.12
                and 0.88 <= scale_y <= 1.12
                and abs(new_cx - old_cx) <= max_dx
                and abs(new_cy - old_cy) <= max_dy
            ):
                updated = candidate

    if updated is None:
        displacement = np.median(good_new - good_old, axis=0)
        dx = float(np.clip(displacement[0], -max_dx, max_dx))
        dy = float(np.clip(displacement[1], -max_dy, max_dy))
        nx1 = max(0, min(width - old_w, int(round(x1 + dx))))
        ny1 = max(0, min(height - old_h, int(round(y1 + dy))))
        candidate = (ny1, ny1 + old_h, nx1, nx1 + old_w)
        updated = candidate if _valid_box(candidate, width, height) else box

    return (
        updated,
        good_new.reshape(-1, 1, 2).astype(np.float32),
    )


def _template_match(gray, template, speaker):
    if template is None or template.size == 0:
        return None, 0.0

    height, width = gray.shape[:2]

    search_left, search_right = SPEAKER_SEARCH_X[speaker]

    search_left = max(
        0,
        min(width - 1, search_left),
    )

    search_right = max(
        search_left + 1,
        min(width, search_right),
    )

    search = gray[:, search_left:search_right]

    best_score = -1.0
    best_box = None

    for scale in TEMPLATE_SCALES:
        target_w = int(round(template.shape[1] * scale))
        target_h = int(round(template.shape[0] * scale))

        if target_w < 24 or target_h < 24:
            continue

        if (
            target_w >= search.shape[1]
            or target_h >= search.shape[0]
        ):
            continue

        resized = cv2.resize(
            template,
            (target_w, target_h),
            interpolation=(
                cv2.INTER_AREA
                if scale < 1
                else cv2.INTER_CUBIC
            ),
        )

        result = cv2.matchTemplate(
            search,
            resized,
            cv2.TM_CCOEFF_NORMED,
        )

        _, score, _, location = cv2.minMaxLoc(result)

        if score > best_score:
            x1 = search_left + location[0]
            y1 = location[1]

            best_score = float(score)

            best_box = (
                y1,
                y1 + target_h,
                x1,
                x1 + target_w,
            )

    if (
        best_box is None
        or best_score < TEMPLATE_MATCH_MIN
    ):
        return None, best_score

    return best_box, best_score


def _choose_sfd_detection(
    detections,
    current_box,
    speaker,
    width,
    height,
):
    if not detections:
        return None

    search_left, search_right = SPEAKER_SEARCH_X[speaker]

    cy = (current_box[0] + current_box[1]) / 2.0
    cx = (current_box[2] + current_box[3]) / 2.0

    max_distance = max(
        120.0,
        (current_box[3] - current_box[2]) * 0.55,
    )

    candidates = []

    for detection in detections:
        box = _to_box(detection)

        center_x = (box[2] + box[3]) / 2.0
        center_y = (box[0] + box[1]) / 2.0

        if not (
            search_left <= center_x <= search_right
        ):
            continue

        distance = float(
            np.hypot(
                center_x - cx,
                center_y - cy,
            )
        )

        if distance > max_distance:
            continue

        overlap = _iou(current_box, box)

        score = (
            overlap * 2.0
            + float(detection["confidence"])
            - distance / max_distance
        )

        candidates.append((score, box))

    return (
        max(candidates, key=lambda item: item[0])[1]
        if candidates
        else None
    )


def _blend_boxes(
    old_box,
    new_box,
    width,
    height,
    new_weight=0.35,
):
    """Smooth detector corrections and cap sudden face-box displacement."""

    old = np.asarray(old_box, dtype=np.float32)
    new = np.asarray(new_box, dtype=np.float32)

    old_y1, old_y2, old_x1, old_x2 = old
    new_y1, new_y2, new_x1, new_x2 = new

    old_w = max(1.0, old_x2 - old_x1)
    old_h = max(1.0, old_y2 - old_y1)
    new_w = max(1.0, new_x2 - new_x1)
    new_h = max(1.0, new_y2 - new_y1)

    old_cx = (old_x1 + old_x2) / 2.0
    old_cy = (old_y1 + old_y2) / 2.0
    new_cx = (new_x1 + new_x2) / 2.0
    new_cy = (new_y1 + new_y2) / 2.0

    # Detector reacquisition may move the box, but never in one abrupt jump.
    new_cx = float(np.clip(new_cx, old_cx - old_w * 0.20, old_cx + old_w * 0.20))
    new_cy = float(np.clip(new_cy, old_cy - old_h * 0.20, old_cy + old_h * 0.20))
    new_w = float(np.clip(new_w, old_w * 0.85, old_w * 1.15))
    new_h = float(np.clip(new_h, old_h * 0.85, old_h * 1.15))

    adjusted = np.asarray([
        new_cy - new_h / 2.0,
        new_cy + new_h / 2.0,
        new_cx - new_w / 2.0,
        new_cx + new_w / 2.0,
    ], dtype=np.float32)

    weight = float(np.clip(new_weight, 0.0, 1.0))
    blended = np.round(old * (1.0 - weight) + adjusted * weight).astype(int)
    y1, y2, x1, x2 = (int(value) for value in blended)

    # Shift the complete box inside the image without changing its size.
    box_w = x2 - x1
    box_h = y2 - y1
    if box_w <= 0 or box_h <= 0 or box_w > width or box_h > height:
        return tuple(int(value) for value in old_box)

    x1 = max(0, min(width - box_w, x1))
    y1 = max(0, min(height - box_h, y1))
    result = (y1, y1 + box_h, x1, x1 + box_w)

    return result if _valid_box(result, width, height) else tuple(int(v) for v in old_box)


def _speaker_from_path(video_path):
    stem = Path(video_path).stem.lower()

    if stem.startswith("rohan_") or stem == "rohan":
        return "rohan"

    if stem.startswith("tarun_") or stem == "tarun":
        return "tarun"

    raise ValueError(
        "Cannot identify speaker from normalized source filename. "
        "Expected a rohan_* or tarun_* video path."
    )


def detect_speaker_boxes(
    video_path,
    sfd_detector,
    universal_detector_factory,
    pads=(0, 0, 0, 0),
    speaker=None,
):
    """Build frame-aligned speaker boxes with bounded temporal corrections."""

    speaker = speaker or _speaker_from_path(video_path)

    if speaker not in SPEAKER_FACE_SEEDS:
        raise ValueError(f"Unsupported speaker: {speaker}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video for face detection: {video_path}")

    universal_detector = None
    previous_gray = None
    frame_count = 0
    current_box = None
    points = None
    template = None
    result = []
    pady1, pady2, padx1, padx2 = pads

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            height, width = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if frame_count == 0:
                seed = SPEAKER_FACE_SEEDS[speaker]
                sy1, sy2, sx1, sx2 = seed
                sx = width / 1280.0
                sy = height / 720.0
                current_box = (
                    max(0, min(height, int(round(sy1 * sy)))),
                    max(0, min(height, int(round(sy2 * sy)))),
                    max(0, min(width, int(round(sx1 * sx)))),
                    max(0, min(width, int(round(sx2 * sx)))),
                )

                if not _valid_box(current_box, width, height):
                    raise RuntimeError(f"Invalid initial face seed for {speaker}: {current_box}")

                y1, y2, x1, x2 = current_box
                template = gray[y1:y2, x1:x2].copy()
                points = _points_for_box(gray, current_box)

            else:
                tracked_box, tracked_points = _track_box(
                    previous_gray,
                    gray,
                    current_box,
                    points,
                )
                current_box = tracked_box
                points = tracked_points
                if points is None or len(points) < 6:
                    points = _points_for_box(gray, current_box)

            keyframe = frame_count % KEYFRAME_INTERVAL == 0
            if keyframe:
                detections = _sfd_detect(sfd_detector, frame)

                if len(detections) < 2:
                    if universal_detector is None:
                        universal_detector = universal_detector_factory()
                    fallback = universal_detector.detect(frame)
                    detections.extend(fallback)
                    print(
                        f"[face-detection] frame={frame_count} SFD insufficient; "
                        f"universal fallback returned {len(fallback)} candidates",
                        flush=True,
                    )

                detections = _nms(detections)
                detector_box = _choose_sfd_detection(
                    detections,
                    current_box,
                    speaker,
                    width,
                    height,
                )

                if detector_box is not None:
                    current_box = _blend_boxes(
                        current_box,
                        detector_box,
                        width,
                        height,
                        new_weight=0.35,
                    )
                    print(
                        f"[face-detection] frame={frame_count} speaker={speaker} "
                        "matched SFD/Universal box with bounded correction",
                        flush=True,
                    )
                else:
                    template_box, template_score = _template_match(
                        gray,
                        template,
                        speaker,
                    )
                    if template_box is not None:
                        current_box = _blend_boxes(
                            current_box,
                            template_box,
                            width,
                            height,
                            new_weight=0.30,
                        )

                        if template_score >= TEMPLATE_UPDATE_MIN:
                            y1, y2, x1, x2 = current_box
                            patch = gray[y1:y2, x1:x2]
                            if patch.size:
                                adapted = cv2.resize(
                                    patch,
                                    (template.shape[1], template.shape[0]),
                                    interpolation=cv2.INTER_AREA,
                                )
                                template = cv2.addWeighted(
                                    template,
                                    0.85,
                                    adapted,
                                    0.15,
                                    0,
                                )

                        print(
                            f"[face-template] frame={frame_count} speaker={speaker} "
                            f"score={template_score:.3f}; bounded reacquisition",
                            flush=True,
                        )
                    else:
                        print(
                            f"[face-template] frame={frame_count} speaker={speaker} "
                            f"no confident match (score={template_score:.3f}); "
                            "retaining tracked box",
                            flush=True,
                        )

                points = _points_for_box(gray, current_box)

            y1, y2, x1, x2 = current_box
            padded = (
                max(0, y1 - int(pady1)),
                min(height, y2 + int(pady2)),
                max(0, x1 - int(padx1)),
                min(width, x2 + int(padx2)),
            )
            result.append(
                padded if _valid_box(padded, width, height) else None
            )

            previous_gray = gray
            frame_count += 1

    finally:
        capture.release()

    if frame_count == 0:
        raise RuntimeError(f"No frames found in {video_path}")

    if len(result) != frame_count:
        raise RuntimeError(
            "Face-coordinate alignment error: "
            f"{len(result)} boxes for {frame_count} frames."
        )

    missing = sum(box is None for box in result)
    print(
        f"[speaker-selection] speaker={speaker} frames={frame_count} "
        f"missing={missing} keyframe_interval={KEYFRAME_INTERVAL}",
        flush=True,
    )
    return result
