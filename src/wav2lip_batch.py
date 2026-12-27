
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TEMP = ROOT / "temp"
WAV2LIP_DIR = ROOT / "Wav2Lip"


def prepare_video(task: dict[str, Any]) -> None:
    source = Path(task["source_video"])
    destination = Path(task["looped"])
    duration = float(task["expected_duration"])

    if not source.is_file():
        raise FileNotFoundError(source)

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)

    import subprocess

    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-stream_loop", "-1", "-i", str(source),
        "-t", f"{duration:.4f}",
        "-an",
        "-vf",
        (
            "scale=1280:720:force_original_aspect_ratio=decrease,"
            "pad=1280:720:(ow-iw)/2:(oh-ih)/2,"
            "fps=25,setsar=1"
        ),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        str(destination),
    ]

    result = subprocess.run(
        command,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )

    if result.returncode:
        raise RuntimeError(
            f"FFmpeg preparation failed:\n{result.stderr[-5000:]}"
        )


def load_inference(checkpoint: Path):
    inference_file = WAV2LIP_DIR / "inference.py"

    if not inference_file.is_file():
        raise FileNotFoundError(inference_file)

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    sys.path.insert(0, str(WAV2LIP_DIR))

    sys.argv = [
        str(inference_file),
        "--checkpoint_path", str(checkpoint),
        "--face", str(TEMP / "placeholder.mp4"),
        "--audio", str(TEMP / "placeholder.wav"),
        "--outfile", str(TEMP / "placeholder_output.mp4"),
    ]

    import inference

    return inference


def install_model_cache(inference) -> None:
    original_loader = inference.load_model
    models = {}

    def cached_loader(checkpoint_path):
        key = str(Path(checkpoint_path).resolve())

        if key not in models:
            print("[Wav2Lip] Loading model once...", flush=True)
            models[key] = original_loader(checkpoint_path)

        return models[key]

    inference.load_model = cached_loader


def install_face_detector_cache(inference) -> None:
    import numpy as np

    detector = inference.face_detection.FaceAlignment(
        inference.face_detection.LandmarksType._2D,
        flip_input=False,
        device=inference.device,
    )

    def cached_face_detect(images):
        batch_size = inference.args.face_det_batch_size

        while True:
            predictions = []

            try:
                for start in range(0, len(images), batch_size):
                    batch = np.asarray(images[start:start + batch_size])
                    predictions.extend(
                        detector.get_detections_for_batch(batch)
                    )

            except RuntimeError:
                if batch_size <= 1:
                    raise

                batch_size = max(1, batch_size // 2)
                print(
                    f"[Wav2Lip] Face batch reduced to {batch_size}",
                    flush=True,
                )
                continue

            break

        results = []
        pady1, pady2, padx1, padx2 = inference.args.pads

        for rect, frame in zip(predictions, images):
            if rect is None:
                raise ValueError("Face not detected in a video frame.")

            y1 = max(0, rect[1] - pady1)
            y2 = min(frame.shape[0], rect[3] + pady2)
            x1 = max(0, rect[0] - padx1)
            x2 = min(frame.shape[1], rect[2] + padx2)

            results.append([x1, y1, x2, y2])

        boxes = np.asarray(results)

        if not inference.args.nosmooth:
            boxes = inference.get_smoothened_boxes(boxes, T=5)

        return [
            [
                frame[y1:y2, x1:x2],
                (y1, y2, x1, x2),
            ]
            for frame, (x1, y1, x2, y2) in zip(images, boxes)
        ]

    inference.face_detect = cached_face_detect


def process_task(
    inference,
    task: dict[str, Any],
    checkpoint: Path,
    index: int,
    total: int,
) -> None:
    import subprocess

    print(
        f"\n[LIP-SYNC {index}/{total}] {task['speaker']}",
        flush=True,
    )

    prepare_video(task)

    audio_path = Path(task["audio"])
    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    inference.args = inference.parser.parse_args([
        "--checkpoint_path", str(checkpoint),
        "--face", str(task["looped"]),
        "--audio", str(audio_path),
        "--outfile", str(task["building_output"]),
        "--pads", "0", "20", "0", "0",
        "--nosmooth",
    ])
    inference.args.img_size = 96

    result_video = TEMP / "result.avi"
    output = Path(task["building_output"])

    result_video.unlink(missing_ok=True)
    output.unlink(missing_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)

    try:
        inference.main()

        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(
                f"Wav2Lip did not create a valid output: {output}"
            )

        print(
            f"[LIP-SYNC COMPLETE] {index}/{total}",
            flush=True,
        )

    finally:
        result_video.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    manifest = Path(args.manifest)
    checkpoint = Path(args.checkpoint)

    tasks = json.loads(manifest.read_text(encoding="utf-8"))

    if not isinstance(tasks, list):
        raise ValueError("Manifest must contain a JSON list.")

    if not tasks:
        print("[Wav2Lip] No pending tasks.")
        return

    TEMP.mkdir(parents=True, exist_ok=True)

    inference = load_inference(checkpoint)

    install_model_cache(inference)
    install_face_detector_cache(inference)

    print(
        f"[Wav2Lip] Persistent batch started: {len(tasks)} tasks",
        flush=True,
    )

    for index, task in enumerate(tasks, start=1):
        process_task(
            inference,
            task,
            checkpoint,
            index,
            len(tasks),
        )

    print(
        f"[Wav2Lip] All {len(tasks)} tasks completed.",
        flush=True,
    )


if __name__ == "__main__":
    main()
