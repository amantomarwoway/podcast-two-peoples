```python
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from universal_detection import UniversalFaceDetector
from speaker_face_detection import (
       detect_speaker_boxes,
    ALGORITHM_VERSION,
)


ROOT = Path(__file__).resolve().parents[1]
TEMP = ROOT / "temp"
CACHE = TEMP / "cache" / "wav2lip"
NORMALIZED_DIR = CACHE / "normalized_sources"
FACE_CACHE_DIR = CACHE / "face_coordinates"
WAV2LIP_DIR = ROOT / "Wav2Lip"

WIDTH = 1280
HEIGHT = 720
FPS = 25

PADS = (0, 0, 0, 0)

FACE_CACHE_VERSION = 6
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


def _patch_wav2lip_missing_face_passthrough(
    inference_file: Path,
) -> None:
    """Patch Wav2Lip output to preserve the original face outside the mouth."""

    source = inference_file.read_text(encoding="utf-8")

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise RuntimeError(
            "Cannot parse upstream Wav2Lip inference.py; refusing an unsafe patch."
        ) from exc

    target_loop = None

    for node in ast.walk(tree):
        if not isinstance(node, ast.For):
            continue

        if not isinstance(node.target, (ast.Tuple, ast.List)):
            continue

        target_names = [
            item.id if isinstance(item, ast.Name) else None
            for item in node.target.elts
        ]
        if target_names != ["p", "f", "c"]:
            continue

        call = node.iter
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            continue
        if call.func.id != "zip":
            continue

        argument_names = [
            item.id if isinstance(item, ast.Name) else None
            for item in call.args
        ]
        if argument_names == ["pred", "frames", "coords"]:
            target_loop = node
            break

    if target_loop is None:
        raise RuntimeError(
            "Could not safely locate Wav2Lip output loop "
            "for (p, f, c) in zip(pred, frames, coords)."
        )

    if any(
        isinstance(item, ast.Name)
        and item.id == "__podcast_mouth_mask_patch__"
        for statement in target_loop.body
        for item in ast.walk(statement)
    ):
        log("[Wav2Lip] Feathered mouth-region compositing patch already present.")
        return

    lines = source.splitlines(keepends=True)
    loop_line_index = target_loop.lineno - 1

    if loop_line_index < 0 or loop_line_index >= len(lines):
        raise RuntimeError("Invalid Wav2Lip output-loop line number.")

    line = lines[loop_line_index]
    match = re.match(r"^[ \t]*", line)
    indent = match.group(0) if match else ""
    indent_unit = "\t" if "\t" in indent else "    "
    inner = indent + indent_unit
    body = inner + indent_unit

    statements = [
        "__podcast_mouth_mask_patch__ = True",
        "if c is None:",
        "    out.write(f)",
        "    continue",
        "y1, y2, x1, x2 = (int(v) for v in c)",
        "frame_h, frame_w = f.shape[:2]",
        "y1 = max(0, min(frame_h, y1))",
        "y2 = max(0, min(frame_h, y2))",
        "x1 = max(0, min(frame_w, x1))",
        "x2 = max(0, min(frame_w, x2))",
        "if y2 <= y1 or x2 <= x1:",
        "    out.write(f)",
        "    continue",
        "generated_face = cv2.resize(",
        "    p, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC",
        ")",
        "original_face = f[y1:y2, x1:x2]",
        "face_h, face_w = original_face.shape[:2]",
        "if original_face.size == 0 or generated_face.shape[:2] != (face_h, face_w):",
        "    out.write(f)",
        "    continue",
        "mouth_mask = np.zeros((face_h, face_w), dtype=np.float32)",
        "mouth_center = (face_w // 2, int(face_h * 0.73))",
        "mouth_axes = (max(1, int(face_w * 0.34)), max(1, int(face_h * 0.19)))",
        "cv2.ellipse(mouth_mask, mouth_center, mouth_axes, 0, 0, 360, 1.0, -1)",
        "blur_sigma = max(1.0, min(face_w, face_h) * 0.035)",
        "mouth_mask = cv2.GaussianBlur(mouth_mask, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)",
        "alpha = mouth_mask[:, :, None]",
        "blended_face = (",
        "    original_face.astype(np.float32) * (1.0 - alpha)",
        "    + generated_face.astype(np.float32) * alpha",
        ")",
        "f[y1:y2, x1:x2] = np.clip(blended_face, 0, 255).astype(np.uint8)",
        "out.write(f)",
        "continue",
    ]

    patch = "".join(
        f"{inner}{statement}\n"
        for statement in statements
    )
    # The injected block is indented one level inside the for-loop;
    # nested statements carry their own four-space indentation.
    lines.insert(target_loop.lineno, patch)
    patched_source = "".join(lines)

    try:
        ast.parse(patched_source)
    except SyntaxError as exc:
        raise RuntimeError(
            "Mouth-region compositing patch produced invalid Python; "
            "the original inference.py was not overwritten."
        ) from exc

    inference_file.write_text(patched_source, encoding="utf-8")
    log("[Wav2Lip] Feathered mouth-region compositing patch installed.")


def load_inference(checkpoint: Path):
    inference_file = WAV2LIP_DIR / "inference.py"

    if not inference_file.is_file():
        raise FileNotFoundError(inference_file)

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    # Patch source before Python compiles/imports inference.py.
    _patch_wav2lip_missing_face_passthrough(
        inference_file
    )

    sys.path.insert(
        0,
        str(WAV2LIP_DIR),
    )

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

    universal_identity = UniversalFaceDetector.cache_identity()

    universal_encoded = json.dumps(
        universal_identity,
        sort_keys=True,
        separators=(",", ":"),
    )

    universal_hash = hashlib.sha256(
        universal_encoded.encode("utf-8")
    ).hexdigest()

    identity = hashlib.sha256(
        (
            f"v={FACE_CACHE_VERSION}|video={video_hash}|"
            f"detector={detector_hash}|size={WIDTH}x{HEIGHT}|"
            f"fps={FPS}|pads={PADS}|"
            f"algorithm={ALGORITHM_VERSION}|"
            f"keyframe_interval=10|"
            f"universal={universal_hash}"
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
) -> list[tuple[int, int, int, int] | None] | None:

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
            if box is None:
                boxes.append(None)
                continue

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
) -> list[tuple[int, int, int, int] | None]:
    """
    Detect speaker face coordinates using:
      1. SFD on every tenth frame.
      2. Universal detector only if SFD returns fewer than two faces.
      3. KLT optical-flow tracking between keyframes.
      4. Temporal lower-face motion for active-speaker selection.

    No fixed left/right speaker assumption is used.
    """

    if speaker not in ("rohan", "tarun"):
        raise ValueError(
            f"Unsupported speaker for face selection: {speaker}"
        )

    def create_universal_detector():
        log(
            "[face-detection] Initializing Universal detector "
            "because SFD did not find enough faces."
        )

        return UniversalFaceDetector(
            device=str(detector.device)
        )

    boxes = detect_speaker_boxes(
        video_path=video_path,
        sfd_detector=detector,
        universal_detector_factory=create_universal_detector,
        pads=PADS,
    )

    log(
        f"[face-cache] Speaker={speaker}; "
        f"{len(boxes)} frame-aligned coordinates generated; "
        f"missing={sum(box is None for box in boxes)}"
    )

    return boxes


def load_face_coordinate_cache(
    inference,
    normalized_sources: dict[str, Path],
) -> dict[str, list[tuple[int, int, int, int] | None]]:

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
                "SFD and Universal detection skipped"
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
            "running keyframe detection and tracking"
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
            "universal_detector": (
                UniversalFaceDetector.cache_identity()
            ),
            "algorithm": ALGORITHM_VERSION,
            "speaker": speaker,
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "pads": list(PADS),
            "keyframe_interval": 10,
            "frame_count": len(boxes),
            "boxes": [
                list(box) if box is not None else None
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
            f"{len(boxes)} frame-aligned entries; "
            f"missing={sum(box is None for box in boxes)}"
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

            box = boxes[source_frame_index]

            if box is None:
                results.append([
                    np.zeros(
                        (
                            FACE_CROP_SIZE,
                            FACE_CROP_SIZE,
                            3,
                        ),
                        dtype=np.uint8,
                    ),
                    None,
                ])
                continue

            y1, y2, x1, x2 = box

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
        "keyframe face coordinates and "
        "96x96 crops cached."
    )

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
