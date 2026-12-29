from __future__ import annotations

import argparse
import hashlib
import json
import shutil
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

# Preserve the confirmed face-box padding.
PADS = (0, 0, 0, 0)

FACE_CACHE_VERSION = 4
FACE_CROP_SIZE = 96

_HASH_CACHE: dict[str, str] = {}


def log(message: str) -> None:
    print(message, flush=True)


def sha256_file(path: Path) -> str:
    key = str(path.resolve())

    if key not in _HASH_CACHE:
        digest = hashlib.sha256()

        with path.open("rb") as handle:
            for chunk in iter(
                lambda: handle.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        _HASH_CACHE[key] = digest.hexdigest()

    return _HASH_CACHE[key]


def run_ffmpeg(command: list[str], label: str) -> None:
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
    """Create/reuse one canonical 720p/25fps source per speaker."""

    if not source.is_file():
        raise FileNotFoundError(source)

    source_hash = sha256_file(source)

    target = (
        NORMALIZED_DIR
        / f"{speaker}_{source_hash[:20]}_720p25.mp4"
    )

    if target.is_file() and target.stat().st_size > 0:
        log(
            f"[source-cache] HIT speaker={speaker}; "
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
                "[Wav2Lip] Loading neural model once "
                "for this batch..."
            )

            models[key] = original_loader(checkpoint_path)

        return models[key]

    inference.load_model = cached_loader


def _face_cache_identity(
    video_path: Path,
    detector_path: Path,
) -> tuple[str, str, str]:

    video_hash = sha256_file(video_path)
    detector_hash = sha256_file(detector_path)

    identity = hashlib.sha256(
        (
            f"v={FACE_CACHE_VERSION}|video={video_hash}|"
            f"detector={detector_hash}|size={WIDTH}x{HEIGHT}|"
            f"fps={FPS}|pads={PADS}|"
            "selection=two-highest-confidence-horizontal-v1"
        ).encode("utf-8")
    ).hexdigest()

    return identity, video_hash, detector_hash


def _valid_box(
    box: Any,
    width: int,
    height: int,
) -> bool:

    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False

    try:
        y1, y2, x1, x2 = (
            int(value) for value in box
        )
    except (TypeError, ValueError):
        return False

    return (
        0 <= y1 < y2 <= height
        and 0 <= x1 < x2 <= width
    )


def _read_face_cache(
    cache_path: Path,
    identity: str,
) -> list[tuple[int, int, int, int]] | None:

    if not cache_path.is_file():
        return None

    try:
        payload = json.loads(
            cache_path.read_text(encoding="utf-8")
        )

        if payload.get("identity") != identity:
            return None

        width = int(payload["width"])
        height = int(payload["height"])
        raw_boxes = payload["boxes"]

        if (
            width != WIDTH
            or height != HEIGHT
            or not isinstance(raw_boxes, list)
        ):
            return None

        boxes = []

        for box in raw_boxes:
            if not _valid_box(box, width, height):
                return None

            boxes.append(
                tuple(int(value) for value in box)
            )

        if not boxes:
            return None

        return boxes

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        json.JSONDecodeError,
    ):
        return None


def _detect_source_boxes(
    detector,
    video_path: Path,
    speaker: str,
) -> list[tuple[int, int, int, int]]:
    """
    Detect all faces in every frame and select the correct speaker.

    Fixed layout:
        Tarun = left face.
        Rohan = right face.
    """

    if speaker not in ("rohan", "tarun"):
        raise ValueError(
            f"Unsupported speaker for face selection: {speaker}"
        )

    target_side = (
        "right"
        if speaker == "rohan"
        else "left"
    )

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open normalized source: {video_path}"
        )

    pady1, pady2, padx1, padx2 = PADS

    boxes: list[tuple[int, int, int, int]] = []
    batch: list[np.ndarray] = []

    batch_size = 16

    def detect_batch() -> None:
        nonlocal batch_size

        if not batch:
            return

        offset = 0
        current_size = min(
            batch_size,
            len(batch),
        )

        while offset < len(batch):
            size = min(
                current_size,
                len(batch) - offset,
            )

            frames = np.asarray(
                batch[offset:offset + size]
            )

            rgb_frames = frames[..., ::-1].copy()

            try:
                predictions = (
                    detector.face_detector.detect_from_batch(
                        rgb_frames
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
                    "[face-cache] SFD batch reduced "
                    f"to {current_size} after memory pressure"
                )

                continue

            if len(predictions) != size:
                raise RuntimeError(
                    f"SFD returned {len(predictions)} "
                    f"frame results for {size} frames."
                )

            batch_start_frame = len(boxes)

            for frame_index, (detections, frame) in enumerate(
                zip(predictions, frames)
            ):
                frame_number = (
                    batch_start_frame + frame_index + 1
                )

                if detections is None or len(detections) < 2:
                    raise ValueError(
                        f"Expected two visible faces in "
                        f"{speaker} source frame {frame_number}, "
                        f"but detected "
                        f"{0 if detections is None else len(detections)}. "
                        "Refusing to apply lipsync to an "
                        "unverified face."
                    )

                valid_detections = []

                for detection in detections:
                    if len(detection) < 5:
                        continue

                    try:
                        x1, y1, x2, y2 = (
                            float(value)
                            for value in detection[:4]
                        )

                        confidence = float(detection[4])

                    except (
                        TypeError,
                        ValueError,
                    ):
                        continue

                    x1 = max(
                        0,
                        min(frame.shape[1], int(round(x1))),
                    )

                    y1 = max(
                        0,
                        min(frame.shape[0], int(round(y1))),
                    )

                    x2 = max(
                        0,
                        min(frame.shape[1], int(round(x2))),
                    )

                    y2 = max(
                        0,
                        min(frame.shape[0], int(round(y2))),
                    )

                    if (
                        x2 <= x1
                        or y2 <= y1
                        or confidence <= 0.5
                    ):
                        continue

                    valid_detections.append({
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "confidence": confidence,
                        "center_x": (x1 + x2) / 2.0,
                    })

                if len(valid_detections) < 2:
                    raise ValueError(
                        f"Only {len(valid_detections)} valid faces "
                        f"found in {speaker} frame {frame_number}. "
                        "Refusing to select an unverified face."
                    )

                strongest_faces = sorted(
                    valid_detections,
                    key=lambda item: item["confidence"],
                    reverse=True,
                )[:2]

                strongest_faces.sort(
                    key=lambda item: item["center_x"]
                )

                selected = (
                    strongest_faces[1]
                    if target_side == "right"
                    else strongest_faces[0]
                )

                x1 = max(
                    0,
                    selected["x1"] - padx1,
                )

                x2 = min(
                    frame.shape[1],
                    selected["x2"] + padx2,
                )

                y1 = max(
                    0,
                    selected["y1"] - pady1,
                )

                y2 = min(
                    frame.shape[0],
                    selected["y2"] + pady2,
                )

                box = (
                    y1,
                    y2,
                    x1,
                    x2,
                )

                if not _valid_box(
                    box,
                    frame.shape[1],
                    frame.shape[0],
                ):
                    raise ValueError(
                        f"Invalid selected {target_side} face "
                        f"for {speaker}, frame {frame_number}: "
                        f"{box}"
                    )

                boxes.append(box)

            offset += size

        batch.clear()

    frame_count = 0

    try:
        while True:
            ok, frame = capture.read()

            if not ok:
                break

            frame_count += 1
            batch.append(frame)

            if len(batch) >= batch_size:
                detect_batch()

        detect_batch()

    finally:
        capture.release()

    if frame_count == 0 or len(boxes) != frame_count:
        raise RuntimeError(
            f"Face detection count mismatch for {speaker}: "
            f"{len(boxes)} selected boxes / "
            f"{frame_count} source frames"
        )

    log(
        f"[face-cache] Selected {target_side} face "
        f"for {speaker}: {len(boxes)} frames"
    )

    return boxes


def load_face_coordinate_cache(
    inference,
    normalized_sources: dict[str, Path],
) -> dict[str, list[tuple[int, int, int, int]]]:

    FACE_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    detector_path = (
        WAV2LIP_DIR
        / "face_detection"
        / "detection"
        / "sfd"
        / "s3fd.pth"
    )

    if not detector_path.is_file():
        raise FileNotFoundError(detector_path)

    boxes_by_speaker = {}
    pending = []

    for speaker, video_path in normalized_sources.items():
        identity, video_hash, detector_hash = (
            _face_cache_identity(
                video_path,
                detector_path,
            )
        )

        cache_path = (
            FACE_CACHE_DIR
            / f"{speaker}_{identity}.json"
        )

        boxes = _read_face_cache(
            cache_path,
            identity,
        )

        if boxes is not None:
            boxes_by_speaker[speaker] = boxes

            log(
                f"[face-cache] HIT speaker={speaker}; "
                f"{len(boxes)} frame coordinates reused; "
                "SFD not loaded"
            )

        else:
            pending.append(
                (
                    speaker,
                    video_path,
                    identity,
                    video_hash,
                    detector_hash,
                    cache_path,
                )
            )

    detector = None

    if pending:
        log(
            "[face-cache] Loading SFD once "
            "for source-cache misses..."
        )

        detector = (
            inference.face_detection.FaceAlignment(
                inference.face_detection.LandmarksType._2D,
                flip_input=False,
                device=inference.device,
            )
        )

        inference._podcast_face_detector = detector

    for (
        speaker,
        video_path,
        identity,
        video_hash,
        detector_hash,
        cache_path,
    ) in pending:

        log(
            f"[face-cache] MISS speaker={speaker}; "
            "running one source-level face scan"
        )

        boxes = _detect_source_boxes(
            detector,
            video_path,
            speaker,
        )

        payload = {
            "version": FACE_CACHE_VERSION,
            "identity": identity,
            "video_sha256": video_hash,
            "detector_sha256": detector_hash,
            "speaker": speaker,
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "pads": list(PADS),
            "frame_count": len(boxes),
            "boxes": [
                list(box)
                for box in boxes
            ],
        }

        temporary = cache_path.with_suffix(
            ".json.tmp"
        )

        temporary.write_text(
            json.dumps(
                payload,
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

        temporary.replace(cache_path)

        boxes_by_speaker[speaker] = boxes

        log(
            f"[face-cache] SAVED speaker={speaker}; "
            f"{len(boxes)} source frames detected exactly once"
        )

    return boxes_by_speaker


def install_cached_face_detect(
    inference,
    boxes_by_speaker,
) -> None:
    """Reuse source face coordinates with per-task frame offsets."""

    current_speaker = {
        "value": None,
        "offset_frame": 0,
    }

    crop_cache: dict[str, dict[int, np.ndarray]] = {
        speaker: {}
        for speaker in boxes_by_speaker
    }

    def cached_face_detect(images):
        speaker = current_speaker["value"]

        if speaker not in boxes_by_speaker:
            raise RuntimeError(
                "No precomputed face coordinates for "
                f"speaker={speaker}"
            )

        boxes = boxes_by_speaker[speaker]
        crops = crop_cache[speaker]

        if not boxes:
            raise RuntimeError(
                f"Empty face-coordinate cache for {speaker}"
            )

        offset = (
            int(current_speaker["offset_frame"])
            % len(boxes)
        )

        results = []

        for frame_index, frame in enumerate(images):
            source_frame_index = (
                offset + frame_index
            ) % len(boxes)

            y1, y2, x1, x2 = boxes[source_frame_index]

            face = crops.get(source_frame_index)

            if face is None:
                face = frame[y1:y2, x1:x2]

                if face.size == 0:
                    raise RuntimeError(
                        f"Empty face crop for {speaker}, "
                        f"source frame {source_frame_index}"
                    )

                face = cv2.resize(
                    face,
                    (FACE_CROP_SIZE, FACE_CROP_SIZE),
                    interpolation=cv2.INTER_LINEAR,
                )

                crops[source_frame_index] = face

            results.append([
                face,
                (
                    int(y1),
                    int(y2),
                    int(x1),
                    int(x2),
                ),
            ])

        return results

    inference.face_detect = cached_face_detect

    inference._podcast_current_speaker = current_speaker
    inference._podcast_face_crop_cache = crop_cache


def prepare_offset_source(
    normalized_video: Path,
    output: Path,
    offset_frames: int,
    expected_duration: float,
    speaker: str,
) -> None:
    """
    Rotate the normalized source so frame zero is the requested
    offset, then loop it to the current dialogue duration.
    """

    capture = cv2.VideoCapture(str(normalized_video))

    if not capture.isOpened():
        raise RuntimeError(
            f"Cannot open normalized source: {normalized_video}"
        )

    frame_count = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    capture.release()

    if frame_count <= 0:
        raise RuntimeError(
            f"Invalid source frame count for {speaker}"
        )

    offset_frames %= frame_count

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rotated = output.with_name(
        output.stem + "_rotated.mp4"
    )

    rotated.unlink(missing_ok=True)
    output.unlink(missing_ok=True)

    if offset_frames == 0:
        shutil.copy2(
            normalized_video,
            rotated,
        )

    else:
        filter_graph = (
            "[0:v]split=2[tail_input][head_input];"
            f"[tail_input]trim=start_frame={offset_frames},"
            "setpts=PTS-STARTPTS[tail];"
            f"[head_input]trim=end_frame={offset_frames},"
            "setpts=PTS-STARTPTS[head];"
            "[tail][head]concat=n=2:v=1:a=0[out]"
        )

        run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-i", str(normalized_video),
                "-filter_complex", filter_graph,
                "-map", "[out]",
                "-an",
                "-r", str(FPS),
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                str(rotated),
            ],
            f"Rotate {speaker} source clip",
        )

    try:
        run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-stream_loop", "-1",
                "-i", str(rotated),
                "-t", f"{expected_duration:.4f}",
                "-an",
                "-vf", f"fps={FPS},setsar=1",
                "-r", str(FPS),
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                str(output),
            ],
            f"Loop offset source for {speaker}",
        )

    finally:
        rotated.unlink(missing_ok=True)

    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(
            f"Offset source preparation failed for {speaker}"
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
    output = Path(task["building_output"])
    looped = Path(task["looped"])

    expected_duration = float(
        task["expected_duration"]
    )

    offset_frames = int(
        task.get("source_offset_frames", 0)
    )

    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    log(
        f"\n[LIP-SYNC {index}/{total}] {speaker} "
        f"source-offset={offset_frames / FPS:.2f}s"
    )

    result_video = TEMP / "result.avi"
    result_video.unlink(missing_ok=True)
    output.unlink(missing_ok=True)
    looped.unlink(missing_ok=True)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        prepare_offset_source(
            normalized_video,
            looped,
            offset_frames,
            expected_duration,
            speaker,
        )

        capture = cv2.VideoCapture(str(normalized_video))

        if not capture.isOpened():
            raise RuntimeError(
                f"Cannot inspect source frame count: {normalized_video}"
            )

        source_frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        capture.release()

        if source_frame_count <= 0:
            raise RuntimeError(
                f"Invalid source frame count for {speaker}"
            )

        inference._podcast_current_speaker["value"] = speaker
        inference._podcast_current_speaker["offset_frame"] = (
            offset_frames % source_frame_count
        )

        inference.args = inference.parser.parse_args(
            [
                "--checkpoint_path",
                str(checkpoint),
                "--face",
                str(looped),
                "--audio",
                str(audio_path),
                "--outfile",
                str(output),
                "--pads",
                "0",
                "0",
                "0",
                "0",
                "--nosmooth",
            ]
        )

        inference.args.img_size = FACE_CROP_SIZE

        inference.main()

        if (
            not output.is_file()
            or output.stat().st_size == 0
        ):
            raise RuntimeError(
                f"Wav2Lip did not create output: {output}"
            )

        log(
            f"[LIP-SYNC COMPLETE] {index}/{total}"
        )

    finally:
        result_video.unlink(missing_ok=True)
        looped.unlink(missing_ok=True)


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
        manifest.read_text(encoding="utf-8")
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

    original_sources = {}
    normalized_sources = {}

    # Normalize every unique speaker source only once.
    for task in tasks:
        speaker = str(task["speaker"])
        source = Path(task["source_video"])

        if speaker not in ("rohan", "tarun"):
            raise ValueError(
                f"Unsupported speaker in manifest: {speaker}"
            )

        if speaker in original_sources:
            if (
                original_sources[speaker].resolve()
                != source.resolve()
            ):
                raise RuntimeError(
                    f"Multiple source clips supplied "
                    f"for speaker={speaker}"
                )

            continue

        original_sources[speaker] = source

        normalized_sources[speaker] = (
            normalize_source_video(
                source,
                speaker,
            )
        )

    inference = load_inference(checkpoint)

    install_model_cache(inference)

    boxes_by_speaker = load_face_coordinate_cache(
        inference,
        normalized_sources,
    )

    install_cached_face_detect(
        inference,
        boxes_by_speaker,
    )

    log(
        f"[Wav2Lip] Persistent batch started: "
        f"{len(tasks)} tasks; "
        f"{len(normalized_sources)} normalized speaker clips; "
        "source-frame face coordinates and "
        "96x96 crops cached."
    )

    # Preserve exact dialogue/script order.
    for index, task in enumerate(
        tasks,
        start=1,
    ):
        speaker = str(task["speaker"])

        process_task(
            inference,
            task,
            checkpoint,
            normalized_sources[speaker],
            index,
            len(tasks),
        )

    log(
        f"[Wav2Lip] All {len(tasks)} tasks completed."
    )


if __name__ == "__main__":
    main()
