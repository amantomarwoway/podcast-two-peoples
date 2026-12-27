
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TEMP = ROOT / "temp"
WAV2LIP_DIR = ROOT / "Wav2Lip"

WIDTH = 1280
HEIGHT = 720
FPS = 25


def run_command(command: list[str], label: str) -> None:
    print(f"\n[{label}]")

    result = subprocess.run(
        command,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    if result.stdout:
        print(result.stdout, flush=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"{label} failed with exit code {result.returncode}"
        )


def prepare_video(task: dict[str, Any]) -> None:
    source = Path(task["source_video"])
    destination = Path(task["looped"])
    duration = float(task["expected_duration"])

    if not source.is_file():
        raise FileNotFoundError(
            f"Speaker source video not found: {source}"
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination.unlink(missing_ok=True)

    run_command(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-stream_loop",
            "-1",
            "-i",
            str(source),
            "-t",
            f"{duration:.4f}",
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
            str(destination),
        ],
        f"Preparing {task['speaker']} video",
    )


def load_wav2lip_module(
    checkpoint: Path,
):
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Wav2Lip checkpoint not found: {checkpoint}"
        )

    inference_file = WAV2LIP_DIR / "inference.py"

    if not inference_file.is_file():
        raise FileNotFoundError(
            f"Wav2Lip inference.py not found: {inference_file}"
        )

    sys.path.insert(0, str(WAV2LIP_DIR))

    # inference.py parses arguments during import.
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


def install_model_cache(inference):
    original_load_model = inference.load_model
    cached_models: dict[str, Any] = {}

    def cached_load_model(checkpoint_path):
        key = str(Path(checkpoint_path).resolve())

        if key not in cached_models:
            print(
                "[Wav2Lip] Loading model for the batch...",
                flush=True,
            )

            cached_models[key] = original_load_model(
                checkpoint_path
            )

        return cached_models[key]

    inference.load_model = cached_load_model


def install_face_detector_cache(inference):
    detector = inference.face_detection.FaceAlignment(
        inference.face_detection.LandmarksType._2D,
        flip_input=False,
        device=inference.device,
    )

    def cached_face_detect(images):
        import numpy as np

        batch_size = inference.args.face_det_batch_size

        while True:
            predictions = []

            try:
                for start in range(
                    0,
                    len(images),
                    batch_size,
                ):
                    batch = np.array(
                        images[start:start + batch_size]
                    )

                    predictions.extend(
                        detector.get_detections_for_batch(
                            batch
                        )
                    )

            except RuntimeError:
                if batch_size == 1:
                    raise RuntimeError(
                        "Face detection failed even with batch size 1."
                    )

                batch_size = max(1, batch_size // 2)

                print(
                    "[Wav2Lip] Reducing face detection batch size "
                    f"to {batch_size}",
                    flush=True,
                )

                continue

            break

        results = []

        pady1, pady2, padx1, padx2 = inference.args.pads

        for rect, frame in zip(predictions, images):
            if rect is None:
                raise ValueError(
                    "Face not detected in one or more video frames."
                )

            y1 = max(0, rect[1] - pady1)
            y2 = min(frame.shape[0], rect[3] + pady2)
            x1 = max(0, rect[0] - padx1)
            x2 = min(frame.shape[1], rect[2] + padx2)

            results.append(
                [
                    frame[y1:y2, x1:x2],
                    (y1, y2, x1, x2),
                ]
            )

        boxes = np.array(
            [
                [x1, y1, x2, y2]
                for _, (y1, y2, x1, x2) in results
            ]
        )

        if not inference.args.nosmooth:
            boxes = inference.get_smoothened_boxes(
                boxes,
                T=5,
            )

        return [
            [
                frame[y1:y2, x1:x2],
                (y1, y2, x1, x2),
            ]
            for frame, (x1, y1, x2, y2) in zip(
                images,
                boxes,
            )
        ]

    inference.face_detect = cached_face_detect


def configure_task(inference, task: dict[str, Any], checkpoint: Path):
    inference.args = inference.parser.parse_args(
        [
            "--checkpoint_path",
            str(checkpoint),
            "--face",
            str(task["looped"]),
            "--audio",
            str(task["audio"]),
            "--outfile",
            str(task["building_output"]),
            "--pads",
            "0",
            "20",
            "0",
            "0",
            "--nosmooth",
        ]
    )

    inference.args.img_size = 96


def process_task(
    inference,
    task: dict[str, Any],
    checkpoint: Path,
    task_number: int,
    total_tasks: int,
) -> None:
    print(
        f"\n{'=' * 60}\n"
        f"LIP-SYNC TASK {task_number}/{total_tasks}\n"
        f"Speaker: {task['speaker']}\n"
        f"{'=' * 60}",
        flush=True,
    )

    prepare_video(task)

    audio_path = Path(task["audio"])

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    configure_task(
        inference,
        task,
        checkpoint,
    )

    result_video = TEMP / "result.avi"
    result_video.unlink(missing_ok=True)

    output = Path(task["building_output"])
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    output.unlink(missing_ok=True)

    try:
        inference.main()

        if not result_video.is_file():
            raise RuntimeError(
                "Wav2Lip did not generate temp/result.avi"
            )

        if result_video.stat().st_size == 0:
            raise RuntimeError(
                "Wav2Lip generated an empty result.avi"
            )

        print(
            f"[Wav2Lip] Muxing audio for task "
            f"{task_number}/{total_tasks}",
            flush=True,
        )

        run_command(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(result_video),
                "-i",
                str(audio_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output),
            ],
            f"Finalizing task {task_number}",
        )

        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(
                f"Final lip-sync output is missing or empty: {output}"
            )

        print(
            f"[COMPLETE] {task_number}/{total_tasks}",
            flush=True,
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

    if not manifest.is_file():
        raise FileNotFoundError(
            f"Batch manifest not found: {manifest}"
        )

    tasks = json.loads(
        manifest.read_text(encoding="utf-8")
    )

    if not isinstance(tasks, list):
        raise ValueError(
            "Batch manifest must contain a JSON list."
        )

    if not tasks:
        print("[Wav2Lip] No pending tasks.")
        return

    TEMP.mkdir(
        parents=True,
        exist_ok=True,
    )

    inference = load_wav2lip_module(checkpoint)

    # Reuse one model and one face detector for all pending turns.
    install_model_cache(inference)
    install_face_detector_cache(inference)

    total = len(tasks)

    print(
        f"\n[Wav2Lip] Starting persistent batch: {total} tasks",
        flush=True,
    )

    for index, task in enumerate(tasks, start=1):
        process_task(
            inference,
            task,
            checkpoint,
            index,
            total,
        )

    print(
        f"\n[Wav2Lip] ALL {total} TASKS COMPLETED",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"\n[FATAL Wav2Lip batch error] {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
