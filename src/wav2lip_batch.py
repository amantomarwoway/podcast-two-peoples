
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMP = ROOT / "temp"
CACHE = TEMP / "cache" / "wav2lip"
NORMALIZED_DIR = CACHE / "normalized_sources"
FACE_CACHE_DIR = CACHE / "face_coordinates"
WAV2LIP_DIR = ROOT / "Wav2Lip"

WIDTH = 1280
HEIGHT = 720
FPS = 25
PADS = (0, 20, 0, 0)


def log(message: str) -> None:
    print(message, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def frame_key(frame: np.ndarray) -> str:
    # Compact fingerprint avoids hashing several MB per frame per turn.
    fingerprint = cv2.resize(
        frame,
        (160, 90),
        interpolation=cv2.INTER_AREA,
    )

    digest = hashlib.blake2b(digest_size=20)
    digest.update(str(frame.shape).encode("ascii"))
    digest.update(
        np.ascontiguousarray(fingerprint).tobytes()
    )

    return digest.hexdigest()


def run_ffmpeg(
    command: list[str],
    label: str,
) -> None:
    result = subprocess.run(
        command,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )

    if result.returncode:
        raise RuntimeError(
            f"{label} failed (exit {result.returncode}):\n"
            f"STDOUT:\n{result.stdout[-3000:]}\n"
            f"STDERR:\n{result.stderr[-5000:]}"
        )


def normalize_source_video(
    source: Path,
    speaker: str,
) -> Path:
    """Create one canonical 720p/25fps copy per speaker source clip."""

    if not source.is_file():
        raise FileNotFoundError(source)

    source_hash = sha256_file(source)

    target = (
        NORMALIZED_DIR
        / f"{speaker}_{source_hash[:20]}_720p25.mp4"
    )

    if target.is_file() and target.stat().st_size > 0:
        log(
            f"[source-cache] HIT speaker={speaker} "
            "normalized clip reused"
        )
        return target

    NORMALIZED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = target.with_suffix(".building.mp4")
    temporary.unlink(missing_ok=True)

    log(
        f"[source-cache] MISS speaker={speaker}; "
        "normalizing source once"
    )

    run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-an",
            "-vf",
            (
                f"scale={WIDTH}:{HEIGHT}:"
                "force_original_aspect_ratio=decrease,"
                f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,"
                f"fps={FPS},setsar=1"
            ),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(temporary),
        ],
        f"Normalize {speaker} source clip",
    )

    if (
        not temporary.is_file()
        or temporary.stat().st_size == 0
    ):
        raise RuntimeError(
            f"Normalized source video is empty: {temporary}"
        )

    temporary.replace(target)

    return target


def load_inference(checkpoint: Path):
    inference_file = WAV2LIP_DIR / "inference.py"

    if not inference_file.is_file():
        raise FileNotFoundError(inference_file)

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    sys.path.insert(0, str(WAV2LIP_DIR))

    sys.argv = [
        str(inference_file),
        "--checkpoint_path",
        str(checkpoint),
        "--face",
        str(TEMP / "placeholder.mp4"),
        "--audio",
        str(TEMP / "placeholder.wav"),
        "--outfile",
        str(TEMP / "placeholder_output.mp4"),
    ]

    import inference

    return inference


def install_model_cache(inference) -> None:
    original_loader = inference.load_model
    models: dict[str, Any] = {}

    def cached_loader(checkpoint_path):
        key = str(Path(checkpoint_path).resolve())

        if key not in models:
            log(
                "[Wav2Lip] Loading neural model once..."
            )

            models[key] = original_loader(
                checkpoint_path
            )

        return models[key]

    inference.load_model = cached_loader


def load_face_coordinate_cache(
    inference,
    normalized_sources: dict[str, Path],
) -> dict[
    str,
    dict[str, tuple[int, int, int, int]],
]:
    """
    Detect each unique normalized source frame once.
    Persist its face coordinates for future workflow runs.
    """

    detector = inference.face_detection.FaceAlignment(
        inference.face_detection.LandmarksType._2D,
        flip_input=False,
        device=inference.device,
    )

    cache_by_speaker = {}

    pady1, pady2, padx1, padx2 = PADS

    FACE_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for speaker, video_path in normalized_sources.items():

        video_hash = sha256_file(video_path)

        detector_hash = sha256_file(
            WAV2LIP_DIR
            / "face_detection"
            / "detection"
            / "sfd"
            / "s3fd.pth"
        )

        cache_key = hashlib.sha256(
            (
                f"{video_hash}|{detector_hash}|"
                f"{WIDTH}x{HEIGHT}|{FPS}|{PADS}"
            ).encode()
        ).hexdigest()

        cache_path = (
            FACE_CACHE_DIR
            / f"{speaker}_{cache_key}.json"
        )

        # Reuse previously calculated face coordinates.
        if cache_path.is_file():
            try:
                payload = json.loads(
                    cache_path.read_text(
                        encoding="utf-8"
                    )
                )

                if payload.get("cache_key") == cache_key:
                    mapping = {
                        key: tuple(int(v) for v in box)
                        for key, box
                        in payload["boxes"].items()
                    }

                    if mapping:
                        cache_by_speaker[speaker] = mapping

                        log(
                            f"[face-cache] HIT speaker={speaker}; "
                            f"{len(mapping)} frame boxes reused"
                        )

                        continue

            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
            ):
                log(
                    f"[face-cache] Invalid cache for {speaker}; "
                    "rebuilding"
                )

        log(
            f"[face-cache] MISS speaker={speaker}; "
            "scanning source frames once"
        )

        capture = cv2.VideoCapture(
            str(video_path)
        )

        if not capture.isOpened():
            raise RuntimeError(
                f"Could not open normalized source: {video_path}"
            )

        mapping = {}

        batch_frames: list[np.ndarray] = []
        batch_keys: list[str] = []

        batch_size = 16

        def detect_pending_batch() -> None:
            nonlocal batch_size

            if not batch_frames:
                return

            current_size = min(
                batch_size,
                len(batch_frames),
            )

            offset = 0

            while offset < len(batch_frames):

                size = min(
                    current_size,
                    len(batch_frames) - offset,
                )

                try:
                    predictions = (
                        detector.get_detections_for_batch(
                            np.asarray(
                                batch_frames[
                                    offset:offset + size
                                ]
                            )
                        )
                    )

                except RuntimeError:

                    if size <= 1:
                        raise

                    current_size = max(
                        1,
                        size // 2,
                    )

                    batch_size = min(
                        batch_size,
                        current_size,
                    )

                    log(
                        "[face-cache] Detection batch "
                        f"reduced to {current_size} "
                        "after memory pressure"
                    )

                    continue

                for key, rect, frame in zip(
                    batch_keys[offset:offset + size],
                    predictions,
                    batch_frames[offset:offset + size],
                ):

                    if rect is None:
                        raise ValueError(
                            f"Face not detected in {speaker} "
                            "source frame. Check that the "
                            "source clip continuously contains "
                            "the speaker's face."
                        )

                    y1 = max(
                        0,
                        int(rect[1]) - pady1,
                    )

                    y2 = min(
                        frame.shape[0],
                        int(rect[3]) + pady2,
                    )

                    x1 = max(
                        0,
                        int(rect[0]) - padx1,
                    )

                    x2 = min(
                        frame.shape[1],
                        int(rect[2]) + padx2,
                    )

                    if x2 <= x1 or y2 <= y1:
                        raise ValueError(
                            f"Invalid face box detected for "
                            f"{speaker}: {(x1, y1, x2, y2)}"
                        )

                    mapping[key] = (
                        y1,
                        y2,
                        x1,
                        x2,
                    )

                offset += size

            batch_frames.clear()
            batch_keys.clear()

        frame_count = 0

        try:
            while True:

                ok, frame = capture.read()

                if not ok:
                    break

                frame_count += 1

                key = frame_key(frame)

                if (
                    key in mapping
                    or key in batch_keys
                ):
                    continue

                batch_keys.append(key)
                batch_frames.append(frame)

                if len(batch_frames) >= batch_size:
                    detect_pending_batch()

            detect_pending_batch()

        finally:
            capture.release()

        if frame_count == 0 or not mapping:
            raise RuntimeError(
                "No detectable frames found in normalized "
                f"source: {video_path}"
            )

        # Save face coordinates for future workflow runs.
        cache_path.write_text(
            json.dumps(
                {
                    "cache_key": cache_key,
                    "speaker": speaker,
                    "frame_count": frame_count,
                    "unique_frame_count": len(mapping),
                    "boxes": {
                        key: list(box)
                        for key, box in mapping.items()
                    },
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

        cache_by_speaker[speaker] = mapping

        log(
            f"[face-cache] SAVED speaker={speaker}; "
            f"{len(mapping)} unique frames detected once"
        )

    # Keep detector alive for the complete batch.
    inference._podcast_face_detector = detector

    return cache_by_speaker


def install_cached_face_detect(
    inference,
    boxes_by_speaker,
) -> None:

    current_speaker = {
        "value": None,
    }

    def cached_face_detect(images):

        speaker = current_speaker["value"]

        if speaker not in boxes_by_speaker:
            raise RuntimeError(
                "No precomputed face coordinates for "
                f"speaker={speaker}"
            )

        mapping = boxes_by_speaker[speaker]

        results = []
        resolved_boxes = []

        for frame in images:

            key = frame_key(frame)

            box = mapping.get(key)

            if box is None:

                # Defensive fallback for an unseen frame.
                # Normal runs should use the precomputed cache.
                detector = (
                    inference._podcast_face_detector
                )

                prediction = (
                    detector.get_detections_for_batch(
                        np.asarray([frame])
                    )[0]
                )

                if prediction is None:
                    raise ValueError(
                        "Face not detected in an uncached "
                        f"{speaker} frame"
                    )

                pady1, pady2, padx1, padx2 = PADS

                box = (
                    max(
                        0,
                        int(prediction[1]) - pady1,
                    ),
                    min(
                        frame.shape[0],
                        int(prediction[3]) + pady2,
                    ),
                    max(
                        0,
                        int(prediction[0]) - padx1,
                    ),
                    min(
                        frame.shape[1],
                        int(prediction[2]) + padx2,
                    ),
                )

                mapping[key] = box

            resolved_boxes.append(box)

        boxes = np.asarray(
            resolved_boxes,
            dtype=np.int32,
        )

        if not inference.args.nosmooth:
            boxes = inference.get_smoothened_boxes(
                boxes,
                T=5,
            )

        for frame, (y1, y2, x1, x2) in zip(
            images,
            boxes,
        ):

            results.append(
                [
                    frame[y1:y2, x1:x2],
                    (
                        int(y1),
                        int(y2),
                        int(x1),
                        int(x2),
                    ),
                ]
            )

        return results

    inference.face_detect = cached_face_detect

    inference._podcast_current_speaker = (
        current_speaker
    )


def process_task(
    inference,
    task: dict[str, Any],
    checkpoint: Path,
    normalized_video: Path,
    index: int,
    total: int,
) -> None:

    speaker = str(task["speaker"])

    audio_path = Path(task["audio"])

    output = Path(
        task["building_output"]
    )

    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    log(
        f"\n[LIP-SYNC {index}/{total}] {speaker}"
    )

    inference._podcast_current_speaker["value"] = (
        speaker
    )

    inference.args = inference.parser.parse_args(
        [
            "--checkpoint_path",
            str(checkpoint),
            "--face",
            str(normalized_video),
            "--audio",
            str(audio_path),
            "--outfile",
            str(output),
            "--pads",
            "0",
            "20",
            "0",
            "0",
            "--nosmooth",
        ]
    )

    inference.args.img_size = 96

    result_video = TEMP / "result.avi"

    result_video.unlink(missing_ok=True)
    output.unlink(missing_ok=True)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:

        inference.main()

        if (
            not output.is_file()
            or output.stat().st_size == 0
        ):
            raise RuntimeError(
                "Wav2Lip did not create output: "
                f"{output}"
            )

        log(
            f"[LIP-SYNC COMPLETE] {index}/{total}"
        )

    finally:
        result_video.unlink(missing_ok=True)


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    args = parser.parse_args()

    manifest = Path(args.manifest)

    checkpoint = Path(args.checkpoint)

    tasks = json.loads(
        manifest.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(tasks, list):
        raise ValueError(
            "Manifest must contain a JSON list."
        )

    if not tasks:
        log("[Wav2Lip] No pending tasks.")
        return

    TEMP.mkdir(
        parents=True,
        exist_ok=True,
    )

    CACHE.mkdir(
        parents=True,
        exist_ok=True,
    )

    original_source_by_speaker: dict[
        str,
        Path,
    ] = {}

    normalized_source_by_speaker: dict[
        str,
        Path,
    ] = {}

    # Normalize each speaker source exactly once.
    for task in tasks:

        speaker = str(task["speaker"])

        source = Path(
            task["source_video"]
        )

        if speaker in original_source_by_speaker:

            if (
                original_source_by_speaker[
                    speaker
                ].resolve()
                != source.resolve()
            ):
                raise RuntimeError(
                    "Multiple source clips supplied "
                    f"for speaker={speaker}"
                )

            continue

        original_source_by_speaker[speaker] = (
            source
        )

        normalized_source_by_speaker[speaker] = (
            normalize_source_video(
                source,
                speaker,
            )
        )

    # Load Wav2Lip inference once.
    inference = load_inference(checkpoint)

    install_model_cache(inference)

    # Precompute or reuse face coordinates.
    boxes_by_speaker = load_face_coordinate_cache(
        inference,
        normalized_source_by_speaker,
    )

    install_cached_face_detect(
        inference,
        boxes_by_speaker,
    )

    log(
        f"[Wav2Lip] Persistent batch started: "
        f"{len(tasks)} tasks; "
        f"{len(normalized_source_by_speaker)} "
        "normalized speaker clips; "
        "face coordinates precomputed/reused "
        "per source frame."
    )

    # Process every dialogue in its original task order.
    for index, task in enumerate(
        tasks,
        start=1,
    ):

        speaker = str(task["speaker"])

        process_task(
            inference,
            task,
            checkpoint,
            normalized_source_by_speaker[speaker],
            index,
            len(tasks),
        )

    log(
        f"[Wav2Lip] All {len(tasks)} tasks completed."
    )


if __name__ == "__main__":
    main()
