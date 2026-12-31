from __future__ import annotations

import sys
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

RUNNER_VERSION = "wav2lip-fixed-seat-smooth-v1"

FPS = 25
MEL_STEP_SIZE = 16
BATCH_SIZE = 32
IMAGE_SIZE = 96

# Face crop profiles for the supplied illustrated clips.
# Coordinates are scaled automatically to the actual source resolution.
FACE_PROFILES = {
    "rohan": {
        "side": "right",
        "reference_size": (1920, 1080),
        "box": (970, 205, 1480, 715),
    },
    "tarun": {
        "side": "left",
        "reference_size": (1280, 720),
        "box": (270, 130, 650, 510),
    },
}


class Wav2LipRunner:
    def __init__(
        self,
        repo_dir: Path,
        checkpoint: Path,
        temp_dir: Path,
    ):
        self.repo_dir = Path(repo_dir)
        self.checkpoint = Path(checkpoint)
        self.temp_dir = Path(temp_dir)

        if not self.checkpoint.is_file():
            raise FileNotFoundError(self.checkpoint)

        if not (self.repo_dir / "audio.py").is_file():
            raise FileNotFoundError(
                f"Wav2Lip source missing: {self.repo_dir}"
            )

        sys.path.insert(0, str(self.repo_dir))

        import audio
        from models import Wav2Lip

        self.audio = audio
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        checkpoint_data = torch.load(
            str(self.checkpoint),
            map_location=self.device,
        )

        state = checkpoint_data["state_dict"]
        state = {
            key.replace("module.", ""): value
            for key, value in state.items()
        }

        self.model = Wav2Lip()
        self.model.load_state_dict(state)
        self.model = self.model.to(self.device).eval()

        print(
            f"[wav2lip] Model loaded once on {self.device}",
            flush=True,
        )

    @staticmethod
    def _scaled_box(speaker: str, width: int, height: int):
        profile = FACE_PROFILES[speaker]

        ref_w, ref_h = profile["reference_size"]
        x1, y1, x2, y2 = profile["box"]

        sx = width / ref_w
        sy = height / ref_h

        x1 = int(x1 * sx)
        x2 = int(x2 * sx)
        y1 = int(y1 * sy)
        y2 = int(y2 * sy)

        side = min(x2 - x1, y2 - y1)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)

        x2 = min(width, x1 + side)
        y2 = min(height, y1 + side)

        x1 = max(0, x2 - side)
        y1 = max(0, y2 - side)

        return x1, y1, x2, y2

    @staticmethod
    def _smooth_box(box, previous, alpha=0.78):
        if previous is None:
            return box

        return tuple(
            int(alpha * old + (1.0 - alpha) * new)
            for old, new in zip(previous, box)
        )

    @staticmethod
    def _make_mask(size: int):
        mask = np.zeros((size, size), dtype=np.float32)

        # Restrict blending to the lower face.
        cv2.ellipse(
            mask,
            (size // 2, int(size * 0.69)),
            (int(size * 0.43), int(size * 0.28)),
            0,
            0,
            360,
            1.0,
            -1,
        )

        mask = cv2.GaussianBlur(mask, (21, 21), 0)
        mask[: int(size * 0.48), :] = 0

        return np.clip(mask, 0.0, 1.0)[..., None]

    def _make_mel_chunks(self, audio_path: Path, frame_count: int):
        wav = self.audio.load_wav(str(audio_path), 16000)
        mel = self.audio.melspectrogram(wav)

        if not np.isfinite(mel).all():
            raise ValueError("Wav2Lip mel contains NaN or infinity.")

        chunks = []
        multiplier = 80.0 / FPS

        for index in range(frame_count):
            start = int(index * multiplier)
            end = start + MEL_STEP_SIZE

            if end > mel.shape[1]:
                start = max(0, mel.shape[1] - MEL_STEP_SIZE)
                end = start + MEL_STEP_SIZE

            chunk = mel[:, start:end]

            if chunk.shape[1] != MEL_STEP_SIZE:
                break

            chunks.append(chunk)

        return chunks

    def _infer_batch(self, face_crops, mel_chunks):
        faces = np.asarray(face_crops, dtype=np.uint8)
        mels = np.asarray(mel_chunks, dtype=np.float32)

        masked = faces.copy()
        masked[:, IMAGE_SIZE // 2 :, :, :] = 0

        image_input = np.concatenate(
            [masked, faces],
            axis=3,
        ).astype(np.float32) / 255.0

        mel_input = mels.reshape(
            len(mels),
            mels.shape[1],
            mels.shape[2],
            1,
        )

        image_tensor = torch.from_numpy(
            image_input.transpose(0, 3, 1, 2)
        ).float().to(self.device)

        mel_tensor = torch.from_numpy(
            mel_input.transpose(0, 3, 1, 2)
        ).float().to(self.device)

        with torch.inference_mode():
            prediction = self.model(mel_tensor, image_tensor)

        return (
            prediction
            .cpu()
            .numpy()
            .transpose(0, 2, 3, 1)
            .clip(0, 1)
        )

    def render(
        self,
        speaker: str,
        source_video: Path,
        audio_path: Path,
        output_path: Path,
        source_offset_frames: int = 0,
        dialog_text: str = "",
        cache_key: str = "",
    ):
        if speaker not in FACE_PROFILES:
            raise ValueError(f"Unsupported speaker: {speaker}")

        source_video = Path(source_video)
        audio_path = Path(audio_path)
        output_path = Path(output_path)

        cap = cv2.VideoCapture(str(source_video))

        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open source video: {source_video}"
            )

        source_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        source_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if source_count <= 0 or width <= 0 or height <= 0:
            cap.release()
            raise RuntimeError("Invalid source video properties.")

        x1, y1, x2, y2 = self._scaled_box(
            speaker,
            width,
            height,
        )

        crop_size = min(x2 - x1, y2 - y1)

        if crop_size < 96:
            cap.release()
            raise RuntimeError(
                f"Face crop too small for {speaker}: {crop_size}"
            )

        source_frames = []

        start_frame = int(source_offset_frames * source_fps / FPS)
        start_frame %= source_count

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        while len(source_frames) < source_count:
            ok, frame = cap.read()

            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()

                if not ok:
                    break

            source_frames.append(frame)

        cap.release()

        if not source_frames:
            raise RuntimeError("No frames read from source video.")

        audio_duration = len(
            self.audio.load_wav(str(audio_path), 16000)
        ) / 16000.0

        target_frames = max(1, int(round(audio_duration * FPS)))

        mel_chunks = self._make_mel_chunks(
            audio_path,
            target_frames,
        )

        target_frames = min(
            target_frames,
            len(mel_chunks),
        )

        if target_frames <= 0:
            raise RuntimeError("No Wav2Lip mel chunks generated.")

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_video = output_path.with_name(
            output_path.stem + ".silent.mp4"
        )

        writer = cv2.VideoWriter(
            str(temporary_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            FPS,
            (width, height),
        )

        if not writer.isOpened():
            raise RuntimeError("Could not create temporary video.")

        mask = self._make_mask(IMAGE_SIZE)
        previous_box = None

        try:
            for batch_start in range(0, target_frames, BATCH_SIZE):
                batch_end = min(
                    batch_start + BATCH_SIZE,
                    target_frames,
                )

                crops = []
                frames = []
                boxes = []

                for index in range(batch_start, batch_end):
                    frame_index = int(
                        index * source_fps / FPS
                    ) % len(source_frames)

                    frame = source_frames[frame_index].copy()

                    box = self._smooth_box(
                        (x1, y1, x2, y2),
                        previous_box,
                    )
                    previous_box = box

                    bx1, by1, bx2, by2 = box

                    face = frame[by1:by2, bx1:bx2]

                    if face.size == 0:
                        raise RuntimeError(
                            f"Empty face crop for {speaker}"
                        )

                    face = cv2.resize(
                        face,
                        (IMAGE_SIZE, IMAGE_SIZE),
                        interpolation=cv2.INTER_AREA,
                    )

                    crops.append(face)
                    frames.append(frame)
                    boxes.append(box)

                predictions = self._infer_batch(
                    crops,
                    mel_chunks[batch_start:batch_end],
                )

                for prediction, frame, box in zip(
                    predictions,
                    frames,
                    boxes,
                ):
                    bx1, by1, bx2, by2 = box

                    generated = (
                        prediction * 255.0
                    ).astype(np.uint8)

                    generated = cv2.resize(
                        generated,
                        (bx2 - bx1, by2 - by1),
                        interpolation=cv2.INTER_CUBIC,
                    )

                    resized_mask = cv2.resize(
                        mask,
                        (bx2 - bx1, by2 - by1),
                        interpolation=cv2.INTER_LINEAR,
                    )

                    original = frame[by1:by2, bx1:bx2].astype(
                        np.float32
                    )

                    generated = generated.astype(np.float32)

                    blended = (
                        original * (1.0 - resized_mask)
                        + generated * resized_mask
                    )

                    frame[by1:by2, bx1:bx2] = np.clip(
                        blended,
                        0,
                        255,
                    ).astype(np.uint8)

                    writer.write(frame)

            writer.release()

            command = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(temporary_video),
                "-i",
                str(audio_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-r",
                str(FPS),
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
                str(output_path),
            ]

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
            )

            if result.returncode != 0:
                raise RuntimeError(
                    "FFmpeg mux failed:\n"
                    + result.stderr[-4000:]
                )

        finally:
            writer.release()
            temporary_video.unlink(missing_ok=True)

        if not output_path.is_file() or output_path.stat().st_size < 128:
            raise RuntimeError("Wav2Lip output was not created.")

        print(
            f"[wav2lip] Rendered {speaker}: "
            f"{target_frames} frames",
            flush=True,
        )

        return output_path
