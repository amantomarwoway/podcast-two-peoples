from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FPS = 25

STICKER_DURATION = 1.8
STICKER_GAP = 0.15

BILLBOARD_DURATION = 1.35

FONT_CACHE: dict[str, ImageFont.FreeTypeFont] = {}

ENGLISH_OBJECTS = {
    "phone", "mobile", "laptop", "computer", "camera",
    "microphone", "mic", "book", "pen", "paper",
    "car", "bike", "bicycle", "bus", "train", "plane",
    "chair", "table", "door", "window", "house", "home",
    "bottle", "cup", "glass", "key", "bag", "watch",
    "clock", "shoes", "shirt", "clothes", "guitar",
    "television", "tv", "screen", "bulb", "light",
    "tree", "flower", "river", "mountain", "road",
    "bridge", "boat", "ship", "wallet", "money",
    "coin", "helmet", "mirror", "bed", "sofa",
    "fan", "notebook", "bottle", "camera", "car",
}

HINDI_OBJECTS = {
    "फोन", "मोबाइल", "लैपटॉप", "कंप्यूटर", "कैमरा",
    "माइक", "माइक्रोफोन", "किताब", "पुस्तक", "कलम",
    "पेन", "कागज", "गाड़ी", "कार", "बाइक",
    "साइकिल", "बस", "ट्रेन", "हवाईजहाज", "कुर्सी",
    "मेज", "दरवाजा", "खिड़की", "घर", "बोतल",
    "गिलास", "चाबी", "बैग", "घड़ी", "जूते",
    "कपड़े", "गिटार", "टीवी", "स्क्रीन", "बल्ब",
    "पेड़", "फूल", "नदी", "पहाड़", "सड़क",
    "पुल", "नाव", "जहाज", "बटुआ", "पैसा",
    "सिक्का", "हेलमेट", "आईना", "बिस्तर",
    "पंखा", "मकान", "दरवाज़ा",
}


def _font_path(language: str) -> str:
    if language == "hindi":
        queries = (
            "Noto Sans Devanagari:style=Bold",
            "Noto Sans Devanagari",
        )
        required_name = "Devanagari"
    else:
        queries = (
            "Montserrat:style=ExtraBold",
            "Montserrat:style=Black",
        )
        required_name = "Montserrat"

    for query in queries:
        result = subprocess.run(
            ["fc-match", "-f", "%{file}", query],
            capture_output=True,
            text=True,
            check=False,
        )

        candidate = result.stdout.strip()

        if (
            candidate
            and Path(candidate).is_file()
            and required_name.lower() in candidate.lower()
        ):
            return candidate

    raise RuntimeError(
        f"Required sticker font is not installed: {required_name}"
    )


def _get_font(language: str, size: int) -> ImageFont.FreeTypeFont:
    key = f"{language}:{size}"

    if key not in FONT_CACHE:
        FONT_CACHE[key] = ImageFont.truetype(
            _font_path(language),
            size,
        )

    return FONT_CACHE[key]


def filter_object_candidates(
    text: str,
) -> list[tuple[str, str, int]]:
    """
    Return known concrete object words with their character positions.
    """

    results = []

    tokens = re.finditer(
        r"[A-Za-z]+|[\u0900-\u097F]+",
        text,
    )

    for match in tokens:
        word = match.group(0)
        lower = word.lower()

        if lower in ENGLISH_OBJECTS:
            results.append((
                word,
                "english",
                match.start(),
            ))

        elif word in HINDI_OBJECTS:
            results.append((
                word,
                "hindi",
                match.start(),
            ))

    return results


def extract_object_words(
    turns: list[dict[str, str]],
    audio_files: list[Path],
    audio_duration,
    transition_duration: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Estimate sticker timestamps from word position in each dialogue.
    Account for the same crossfade overlap used by video assembly.
    """

    if len(turns) != len(audio_files):
        raise RuntimeError(
            "Sticker scheduling: turn/audio count mismatch."
        )

    events: list[dict[str, Any]] = []
    timeline = 0.0
    last_end = -STICKER_GAP

    for turn_index, (turn, audio_path) in enumerate(
        zip(turns, audio_files)
    ):
        text = turn["text"]
        length = float(audio_duration(audio_path))

        if length <= 0:
            raise RuntimeError(
                f"Invalid dialogue audio duration: {audio_path}"
            )

        candidates = filter_object_candidates(text)

        for word, language, char_position in candidates:
            fraction = char_position / max(1, len(text))

            proposed_start = (
                timeline + fraction * length
            )

            start = max(
                proposed_start,
                last_end + STICKER_GAP,
            )

            dialogue_end = timeline + length

            if start >= dialogue_end:
                continue

            end = min(
                start + STICKER_DURATION,
                dialogue_end,
            )

            if end <= start:
                continue

            events.append({
                "word": word,
                "language": language,
                "start": start,
                "end": end,
                "turn_index": turn_index,
            })

            last_end = end

        # The next dialogue begins before the current one fully ends
        # by exactly the assembly crossfade duration.
        timeline += length

        if turn_index < len(turns) - 1:
            timeline -= max(
                0.0,
                transition_duration,
            )

    return events


def create_text_sticker(
    frame: np.ndarray,
    word: str,
    language: str,
    progress: float,
) -> np.ndarray:
    """
    Draw a slide-in / hold / slide-out text sticker.
    """

    height, width = frame.shape[:2]

    progress = max(
        0.0,
        min(1.0, progress),
    )

    font = _get_font(language, 64)

    text_image = Image.new(
        "RGBA",
        (width, height),
        (0, 0, 0, 0),
    )

    draw = ImageDraw.Draw(text_image)

    bounds = draw.textbbox(
        (0, 0),
        word,
        font=font,
        stroke_width=1,
    )

    text_width = bounds[2] - bounds[0]
    text_height = bounds[3] - bounds[1]

    padding_x = 34
    padding_y = 22

    sticker_width = text_width + padding_x * 2
    sticker_height = text_height + padding_y * 2

    final_x = (width - sticker_width) // 2

    if progress < 0.22:
        slide = 1.0 - progress / 0.22
        x = int(width + slide * sticker_width)

    elif progress > 0.82:
        slide = (progress - 0.82) / 0.18
        x = int(final_x + slide * sticker_width)

    else:
        x = final_x

    y = height - sticker_height - 75

    draw.rounded_rectangle(
        (
            x,
            y,
            x + sticker_width,
            y + sticker_height,
        ),
        radius=22,
        fill=(12, 17, 27, 225),
        outline=(255, 255, 255, 235),
        width=3,
    )

    draw.text(
        (
            x + padding_x,
            y + padding_y - bounds[1],
        ),
        word,
        font=font,
        fill=(255, 255, 255, 255),
        stroke_width=1,
        stroke_fill=(0, 0, 0, 255),
    )

    overlay = np.asarray(text_image)

    alpha = (
        overlay[:, :, 3:4].astype(np.float32) / 255.0
    )

    base = frame.astype(np.float32)

    # PIL stores RGB; OpenCV frame is BGR.
    sticker = (
        overlay[:, :, :3][:, :, ::-1]
        .astype(np.float32)
    )

    result = (
        base * (1.0 - alpha)
        + sticker * alpha
    )

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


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


def animate_text_stickers(
    frame: np.ndarray,
    timestamp: float,
    events: list[dict[str, Any]],
) -> np.ndarray:
    for event in events:
        if event["start"] <= timestamp <= event["end"]:
            progress = (
                timestamp - event["start"]
            ) / max(
                0.001,
                event["end"] - event["start"],
            )

            return create_text_sticker(
                frame,
                event["word"],
                event["language"],
                progress,
            )

    return frame


def render_visual_effects(
    video_path: Path,
    output_path: Path,
    turns: list[dict[str, str]],
    audio_files: list[Path],
    audio_duration,
    transition_duration: float = 0.0,
) -> None:
    """
    Render the complete video once:
    three billboard moments, sequential stickers and one grade.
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

    sticker_events = extract_object_words(
        turns,
        audio_files,
        audio_duration,
        transition_duration,
    )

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

            # Only one sticker is displayed at a time.
            frame = animate_text_stickers(
                frame,
                timestamp,
                sticker_events,
            )

            # Grade the complete frame, including sticker overlays.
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
        f"{len(sticker_events)} object stickers; "
        f"{len(billboard_times)} billboard moments.",
        flush=True,
    )
