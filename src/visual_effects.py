from __future__ import annotations

import math
import subprocess
from pathlib import Path

import cv2
import numpy as np


FPS = 25

BILLBOARD_DURATION = 1.35


def calculate_billboard_timestamps(
    total_duration: float,
) -> list[float]:
    if total_duration <= 0:
        return []

    return [
        0.0,
        total_duration * 0.50,
        total_duration * 0.90,
    ]


def apply_billboard_effect(
    frame: np.ndarray,
    progress: float,
) -> np.ndarray:
    """
    Perspective-based 3D billboard tilt with a blurred background
    and soft shadow. The original frame remains the billboard image.
    """

    height, width = frame.shape[:2]

    progress = max(
        0.0,
        min(1.0, progress),
    )

    angle = math.sin(progress * math.pi) * 0.16
    scale_x = 1.0 - abs(angle) * 0.30
    shear = angle * 0.65

    margin_x = width * (1.0 - scale_x) / 2.0

    source = np.float32([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1],
    ])

    destination = np.float32([
        [margin_x + shear * height, 0],
        [width - margin_x + shear * height, 0],
        [width - margin_x - shear * height, height - 1],
        [margin_x - shear * height, height - 1],
    ])

    matrix = cv2.getPerspectiveTransform(
        source,
        destination,
    )

    background = cv2.GaussianBlur(
        frame,
        (0, 0),
        18,
    )

    background = (
        background.astype(np.float32) * 0.42
    ).astype(np.uint8)

    warped = cv2.warpPerspective(
        frame,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )

    mask = cv2.warpPerspective(
        np.full(
            (height, width),
            255,
            dtype=np.uint8,
        ),
        matrix,
        (width, height),
    )

    shadow = cv2.GaussianBlur(
        mask,
        (0, 0),
        20,
    )

    shadow_alpha = (
        shadow.astype(np.float32) / 255.0 * 0.25
    )[:, :, None]

    result = (
        background.astype(np.float32)
        * (1.0 - shadow_alpha)
    )

    alpha = (
        mask.astype(np.float32) / 255.0
    )[:, :, None]

    result = (
        result * (1.0 - alpha)
        + warped.astype(np.float32) * alpha
    )

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def apply_cinematic_filter(
    frame: np.ndarray,
) -> np.ndarray:
    """
    Apply one restrained cinematic grade consistently to all frames.
    """

    image = frame.astype(np.float32) / 255.0

    # Slightly cooler shadows and warmer highlights.
    image[:, :, 0] *= 0.97
    image[:, :, 1] *= 1.00
    image[:, :, 2] *= 1.045

    image = (
        (image - 0.5) * 1.045 + 0.5
    )

    image = np.clip(
        image,
        0.0,
        1.0,
    )

    graded = (
        image * 255.0
    ).astype(np.uint8)

    hsv = cv2.cvtColor(
        graded,
        cv2.COLOR_BGR2HSV,
    )

    hsv[:, :, 1] = np.clip(
        hsv[:, :, 1].astype(np.float32) * 1.08,
        0,
        255,
    ).astype(np.uint8)

    return cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR,
    )


def render_visual_effects(
    video_path: Path,
    output_path: Path,
) -> None:
    """
    Apply the retained billboard moments and cinematic grade.
    Original assembled audio is copied without re-encoding.
    """

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(
            f"Cannot open video for visual effects: {video_path}"
        )

    fps = capture.get(cv2.CAP_PROP_FPS) or FPS
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0 or frame_count <= 0:
        capture.release()
        raise RuntimeError(
            "Invalid input video dimensions or frame count."
        )

    total_duration = frame_count / fps

    billboard_times = calculate_billboard_timestamps(
        total_duration
    )

    temporary_video = output_path.with_name(
        "visual_effects_video_only.mp4"
    )

    muxed_output = output_path.with_name(
        "visual_effects_final.mp4"
    )

    temporary_video.unlink(missing_ok=True)
    muxed_output.unlink(missing_ok=True)

    writer = cv2.VideoWriter(
        str(temporary_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        capture.release()
        raise RuntimeError(
            "Cannot initialize visual-effects video writer."
        )

    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()

            if not ok:
                break

            timestamp = frame_index / fps

            # Apply billboard during its three scheduled moments.
            for billboard_start in billboard_times:
                elapsed = timestamp - billboard_start

                if 0 <= elapsed <= BILLBOARD_DURATION:
                    progress = (
                        elapsed / BILLBOARD_DURATION
                    )

                    frame = apply_billboard_effect(
                        frame,
                        progress,
                    )
                    break

            # Apply the same cinematic grade to every frame.
            frame = apply_cinematic_filter(frame)

            writer.write(frame)
            frame_index += 1

    finally:
        capture.release()
        writer.release()

    if frame_index == 0:
        temporary_video.unlink(missing_ok=True)
        raise RuntimeError(
            "Visual effects rendered zero frames."
        )

    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-i", str(temporary_video),
                "-i", str(video_path),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "19",
                "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                "-movflags", "+faststart",
                str(muxed_output),
            ],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Could not mux original podcast audio: "
                f"{result.stderr[-4000:]}"
            )

        if (
            not muxed_output.is_file()
            or muxed_output.stat().st_size < 128
        ):
            raise RuntimeError(
                "Final visual-effects video was not created."
            )

        muxed_output.replace(output_path)

    finally:
        temporary_video.unlink(missing_ok=True)
        muxed_output.unlink(missing_ok=True)

    print(
        f"[visual-effects] Complete: {frame_index} frames; "
        f"{len(billboard_times)} billboard moments; cinematic grade applied.",
        flush=True,
    )
