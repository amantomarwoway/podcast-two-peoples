
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import cv2
import librosa
import numpy as np
import torch


RUNNER_VERSION = "wav2lip-mouth-region-v7"

FPS = 25
MEL_STEP_SIZE = 16
IMG_SIZE = 96
BATCH_SIZE = 8
PROGRESS_INTERVAL = 25
MAX_DECODE_RECOVERY_ATTEMPTS = 2

OUTPUT_WIDTH = 1280
OUTPUT_HEIGHT = 720

# Tarun = LEFT (blue hoodie)
# Rohan = RIGHT (yellow hoodie)
#
# Mouth coordinates are normalized to the 1280x720 output frame.
# Target is directly below the nose, at the characters' actual mouths.

FACE_PROFILES = {
    "tarun": {
        "center_x": 0.285,
        "center_y": 0.41,
        "side_h": 0.52,
        "mouth_box": (0.316, 0.542, 0.362, 0.567),
    },
    "rohan": {
        "center_x": 0.685,
        "center_y": 0.41,
        "side_h": 0.52,
        "mouth_box": (0.588, 0.542, 0.630, 0.567),
    },
}

# Mouth extraction inside Wav2Lip's 96x96 generated face.
# This is an initial extraction window; validate against the
# actual source faces before treating it as pixel-perfect.
PREDICTED_MOUTH_BOX = (0.20, 0.60, 0.80, 0.96)

MOUTH_FEATHER_FRACTION = 0.055


class Wav2LipRunner:
    def __init__(
        self,
        wav2lip_repo: Path,
        checkpoint: Path,
        temp_dir: Path,
    ):
        self.repo = Path(wav2lip_repo).resolve()
        self.checkpoint = Path(checkpoint).resolve()
        self.temp_dir = Path(temp_dir).resolve()

        if not self.repo.is_dir():
            raise FileNotFoundError(
                f"Wav2Lip source directory missing: {self.repo}"
            )

        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"Wav2Lip checkpoint missing: {self.checkpoint}"
            )

        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))

        from models import Wav2Lip

        torch.set_num_threads(2)
        self.device = torch.device("cpu")

        print("[wav2lip] Loading model on CPU...", flush=True)

        checkpoint_data = None
        standard_load_error = None

        try:
            checkpoint_data = torch.load(
                str(self.checkpoint),
                map_location=self.device,
            )
        except Exception as exc:
            standard_load_error = exc
            print(
                "[wav2lip] Standard checkpoint loading failed; "
                "trying TorchScript loader.",
                flush=True,
            )

        if isinstance(checkpoint_data, torch.nn.Module):
            self.model = checkpoint_data

        elif isinstance(checkpoint_data, dict):
            state = checkpoint_data.get(
                "state_dict",
                checkpoint_data,
            )

            if not isinstance(state, dict):
                raise RuntimeError(
                    "Checkpoint contains an invalid state_dict."
                )

            cleaned_state = {
                key.replace("module.", ""): value
                for key, value in state.items()
            }

            if not cleaned_state:
                raise RuntimeError(
                    "Wav2Lip checkpoint state_dict is empty."
                )

            self.model = Wav2Lip()

            self.model.load_state_dict(
                cleaned_state,
                strict=True,
            )

            print(
                "[wav2lip] Loaded standard state-dict checkpoint.",
                flush=True,
            )

        else:
            try:
                self.model = torch.jit.load(
                    str(self.checkpoint),
                    map_location=self.device,
                )
            except Exception as script_error:
                raise RuntimeError(
                    "Unsupported Wav2Lip checkpoint format. "
                    f"torch.load error: {standard_load_error}; "
                    f"torch.jit.load error: {script_error}"
                ) from script_error

        if not isinstance(self.model, torch.nn.Module):
            raise RuntimeError(
                "Loaded checkpoint is not a valid PyTorch model."
            )

        self.model = self.model.to(self.device)
        self.model.eval()

        self.temp_dir.mkdir(parents=True, exist_ok=True)

        print("[wav2lip] Model loaded successfully.", flush=True)

    @staticmethod
    def _make_mel_chunks(
        audio_path: Path,
    ) -> list[np.ndarray]:
        from audio import melspectrogram

        wav, _ = librosa.load(
            str(audio_path),
            sr=16000,
            mono=True,
        )

        if wav.size == 0:
            raise RuntimeError(
                f"Empty audio file: {audio_path}"
            )

        mel = melspectrogram(wav)

        if mel.ndim != 2 or mel.shape[0] != 80:
            raise RuntimeError(
                f"Unexpected Wav2Lip mel shape: {mel.shape}"
            )

        if not np.isfinite(mel).all():
            raise RuntimeError(
                "Wav2Lip mel contains invalid values."
            )

        chunks = []
        multiplier = 80.0 / FPS
        index = 0

        while True:
            start = int(index * multiplier)
            end = start + MEL_STEP_SIZE

            if end > mel.shape[1]:
                start = max(
                    0,
                    mel.shape[1] - MEL_STEP_SIZE,
                )

                chunk = mel[:, start:start + MEL_STEP_SIZE]

                if chunk.shape[1] < MEL_STEP_SIZE:
                    padded = np.zeros(
                        (80, MEL_STEP_SIZE),
                        dtype=np.float32,
                    )
                    padded[:, :chunk.shape[1]] = chunk
                    chunk = padded

                chunks.append(chunk)
                break

            chunks.append(mel[:, start:end])
            index += 1

        if not chunks:
            raise RuntimeError(
                "No mel chunks generated for audio."
            )

        return chunks

    @staticmethod
    def _crop_box(
        frame: np.ndarray,
        speaker: str,
    ) -> tuple[int, int, int, int]:
        height, width = frame.shape[:2]
        profile = FACE_PROFILES[speaker]

        side = int(height * profile["side_h"])
        side = min(side, width, height)

        center_x = int(width * profile["center_x"])
        center_y = int(height * profile["center_y"])

        x1 = max(
            0,
            min(width - side, center_x - side // 2),
        )

        y1 = max(
            0,
            min(height - side, center_y - side // 2),
        )

        return x1, y1, x1 + side, y1 + side

    @staticmethod
    def _prepare_face(
        frame: np.ndarray,
        box: tuple[int, int, int, int],
    ) -> np.ndarray:
        x1, y1, x2, y2 = box
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            raise RuntimeError(
                "Wav2Lip received an empty face crop."
            )

        return cv2.resize(
            crop,
            (IMG_SIZE, IMG_SIZE),
            interpolation=cv2.INTER_AREA,
        )

    @staticmethod
    def _extract_mouth_patch(
        prediction: np.ndarray,
    ) -> np.ndarray:
        if (
            prediction.ndim != 3
            or prediction.shape[0] != IMG_SIZE
            or prediction.shape[1] != IMG_SIZE
        ):
            raise RuntimeError(
                "Unexpected Wav2Lip prediction shape: "
                f"{prediction.shape}"
            )

        height, width = prediction.shape[:2]
        left, top, right, bottom = PREDICTED_MOUTH_BOX

        x1 = int(width * left)
        y1 = int(height * top)
        x2 = int(width * right)
        y2 = int(height * bottom)

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(x1 + 1, min(width, x2))
        y2 = max(y1 + 1, min(height, y2))

        patch = prediction[y1:y2, x1:x2]

        if patch.size == 0:
            raise RuntimeError(
                "Wav2Lip generated an empty mouth patch."
            )

        return patch

    @staticmethod
    def _mouth_target_box(
        frame: np.ndarray,
        speaker: str,
    ) -> tuple[int, int, int, int]:
        height, width = frame.shape[:2]

        left, top, right, bottom = (
            FACE_PROFILES[speaker]["mouth_box"]
        )

        x1 = int(round(left * width))
        y1 = int(round(top * height))
        x2 = int(round(right * width))
        y2 = int(round(bottom * height))

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(x1 + 1, min(width, x2))
        y2 = max(y1 + 1, min(height, y2))

        return x1, y1, x2, y2

    @staticmethod
    def _blend_mouth(
        frame: np.ndarray,
        prediction: np.ndarray,
        speaker: str,
    ) -> np.ndarray:
        """
        Place the generated mouth below the nose.

        Preserve the extracted patch's aspect ratio. Do not stretch
        it to fill the target rectangle. Composite only the mouth
        patch and its small feathered boundary.
        """
        patch = Wav2LipRunner._extract_mouth_patch(
            prediction
        )

        x1, y1, x2, y2 = (
            Wav2LipRunner._mouth_target_box(
                frame,
                speaker,
            )
        )

        target_width = x2 - x1
        target_height = y2 - y1

        patch_height, patch_width = patch.shape[:2]

        # Fit the patch inside the target box without distortion.
        scale = min(
            target_width / float(patch_width),
            target_height / float(patch_height),
        )

        resized_width = max(
            1,
            int(round(patch_width * scale)),
        )

        resized_height = max(
            1,
            int(round(patch_height * scale)),
        )

        resized = cv2.resize(
            patch,
            (resized_width, resized_height),
            interpolation=cv2.INTER_CUBIC,
        ).astype(np.float32)

        # Centre the proportionally resized mouth inside the target.
        offset_x = (target_width - resized_width) // 2
        offset_y = (target_height - resized_height) // 2

        px1 = x1 + offset_x
        py1 = y1 + offset_y
        px2 = px1 + resized_width
        py2 = py1 + resized_height

        original = frame[
            py1:py2,
            px1:px2,
        ].astype(np.float32)

        # Compact ellipse: feather only the immediate mouth edge.
        mask = np.zeros(
            (resized_height, resized_width),
            dtype=np.float32,
        )

        cv2.ellipse(
            mask,
            (
                resized_width // 2,
                resized_height // 2,
            ),
            (
                max(1, int(resized_width * 0.47)),
                max(1, int(resized_height * 0.43)),
            ),
            0,
            0,
            360,
            1.0,
            -1,
        )

        feather_x = max(
            3,
            int(resized_width * MOUTH_FEATHER_FRACTION) | 1,
        )
        feather_y = max(
            3,
            int(resized_height * MOUTH_FEATHER_FRACTION) | 1,
        )

        mask = cv2.GaussianBlur(
            mask,
            (feather_x, feather_y),
            0,
        )

        mask = np.clip(
            mask,
            0.0,
            1.0,
        )[..., None]

        blended = (
            resized * mask
            + original * (1.0 - mask)
        )

        frame[py1:py2, px1:px2] = np.clip(
            blended,
            0,
            255,
        ).astype(np.uint8)

        return frame

    @staticmethod
    def _resize_output(
        frame: np.ndarray,
    ) -> np.ndarray:
        return cv2.resize(
            frame,
            (OUTPUT_WIDTH, OUTPUT_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

    def _predict_batch(
        self,
        face_batch: list[np.ndarray],
        mel_batch: list[np.ndarray],
    ) -> np.ndarray:
        faces = np.asarray(
            face_batch,
            dtype=np.uint8,
        )

        mels = np.asarray(
            mel_batch,
            dtype=np.float32,
        )

        masked = faces.copy()
        masked[:, IMG_SIZE // 2:, :, :] = 0

        image_input = np.concatenate(
            [masked, faces],
            axis=3,
        ).astype(np.float32) / 255.0

        mel_input = mels.reshape(
            len(mels),
            1,
            80,
            MEL_STEP_SIZE,
        )

        image_tensor = torch.from_numpy(
            image_input.transpose(0, 3, 1, 2)
        ).float().to(self.device)

        mel_tensor = torch.from_numpy(
            mel_input
        ).float().to(self.device)

        with torch.inference_mode():
            prediction = self.model(
                mel_tensor,
                image_tensor,
            )

        if isinstance(prediction, (tuple, list)):
            prediction = prediction[0]

        if not isinstance(prediction, torch.Tensor):
            raise RuntimeError(
                "Wav2Lip model returned unsupported prediction "
                f"type: {type(prediction).__name__}"
            )

        if prediction.ndim != 4:
            raise RuntimeError(
                "Unexpected Wav2Lip prediction shape: "
                f"{tuple(prediction.shape)}"
            )

        result = (
            prediction
            .cpu()
            .numpy()
            .transpose(0, 2, 3, 1)
            * 255.0
        )

        return np.clip(
            result,
            0,
            255,
        ).astype(np.uint8)

    def render(
        self,
        *,
        speaker: str,
        source_video: Path,
        audio_path: Path,
        output_path: Path,
        source_offset_frames: int = 0,
        dialog_text: str = "",
        cache_key: str = "",
    ) -> None:
        if speaker not in FACE_PROFILES:
            raise ValueError(
                f"Unknown Wav2Lip speaker: {speaker}"
            )

        source_video = Path(source_video)
        audio_path = Path(audio_path)
        output_path = Path(output_path)

        if not source_video.is_file():
            raise FileNotFoundError(source_video)

        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)

        print(
            f"[wav2lip] Starting render: {speaker} | "
            f"{source_video.name} | version={RUNNER_VERSION}",
            flush=True,
        )

        mel_chunks = self._make_mel_chunks(audio_path)
        total_frames = len(mel_chunks)

        print(
            f"[wav2lip] Prepared {total_frames} mel frames "
            f"for speaker={speaker}.",
            flush=True,
        )

        capture = cv2.VideoCapture(str(source_video))

        if not capture.isOpened():
            raise RuntimeError(
                f"Cannot open source video: {source_video}"
            )

        source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        source_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if source_count < 2 or source_fps <= 0:
            capture.release()
            raise RuntimeError(
                f"Invalid source video metadata: {source_video}"
            )

        source_duration = source_count / source_fps

        offset_seconds = (
            max(0, int(source_offset_frames)) / FPS
        ) % source_duration

        first_source_index = int(
            round(offset_seconds * source_fps)
        ) % source_count

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            first_source_index,
        )

        current_source_index = first_source_index - 1
        last_frame = None

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        silent_path = output_path.with_name(
            output_path.stem + ".silent.mp4"
        )

        silent_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)

        writer = cv2.VideoWriter(
            str(silent_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            FPS,
            (OUTPUT_WIDTH, OUTPUT_HEIGHT),
        )

        if not writer.isOpened():
            capture.release()
            raise RuntimeError(
                "Could not create Wav2Lip video writer."
            )

        batch_faces = []
        batch_mels = []
        batch_frames = []

        render_started = time.monotonic()
        last_progress_time = render_started
        completed_frames = 0
        batch_number = 0

        def flush_batch() -> None:
            nonlocal completed_frames
            nonlocal batch_number
            nonlocal last_progress_time

            if not batch_faces:
                return

            batch_started = time.monotonic()
            batch_number += 1
            batch_size = len(batch_faces)

            predictions = self._predict_batch(
                batch_faces,
                batch_mels,
            )

            if len(predictions) != batch_size:
                raise RuntimeError(
                    "Wav2Lip prediction count mismatch: "
                    f"expected={batch_size}, "
                    f"received={len(predictions)}"
                )

            for original_frame, prediction in zip(
                batch_frames,
                predictions,
            ):
                rendered = self._blend_mouth(
                    original_frame,
                    prediction,
                    speaker,
                )

                writer.write(
                    self._resize_output(rendered)
                )

            completed_frames += batch_size

            elapsed = time.monotonic() - batch_started

            print(
                f"[wav2lip] Batch {batch_number} complete | "
                f"frames={completed_frames}/{total_frames} | "
                f"inference+write={elapsed:.2f}s",
                flush=True,
            )

            batch_faces.clear()
            batch_mels.clear()
            batch_frames.clear()

            last_progress_time = time.monotonic()

        try:
            for frame_index, mel_chunk in enumerate(mel_chunks):
                target_source_index = (
                    first_source_index
                    + int(
                        round(
                            frame_index * source_fps / FPS
                        )
                    )
                ) % source_count

                if target_source_index < current_source_index:
                    capture.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        target_source_index,
                    )

                    current_source_index = target_source_index - 1
                    last_frame = None

                if (
                    target_source_index == current_source_index
                    and last_frame is not None
                ):
                    frame = last_frame.copy()

                else:
                    frame = None
                    decode_attempts = 0

                    while current_source_index < target_source_index:
                        ok, decoded = capture.read()

                        if not ok or decoded is None:
                            decode_attempts += 1

                            if (
                                decode_attempts
                                > MAX_DECODE_RECOVERY_ATTEMPTS
                            ):
                                raise RuntimeError(
                                    "Source video decode failed after "
                                    f"{MAX_DECODE_RECOVERY_ATTEMPTS} "
                                    "recovery attempts. "
                                    f"speaker={speaker}, "
                                    f"target_frame={target_source_index}, "
                                    f"output_frame={frame_index}"
                                )

                            print(
                                "[wav2lip] Decode recovery "
                                f"{decode_attempts}/"
                                f"{MAX_DECODE_RECOVERY_ATTEMPTS}",
                                flush=True,
                            )

                            capture.set(
                                cv2.CAP_PROP_POS_FRAMES,
                                target_source_index,
                            )

                            current_source_index = (
                                target_source_index - 1
                            )
                            last_frame = None
                            continue

                        current_source_index += 1
                        last_frame = decoded

                        if current_source_index == target_source_index:
                            frame = decoded.copy()

                if frame is None:
                    raise RuntimeError(
                        "Could not decode source frame "
                        f"{target_source_index} for {speaker}."
                    )

                face_box = self._crop_box(
                    frame,
                    speaker,
                )

                face = self._prepare_face(
                    frame,
                    face_box,
                )

                batch_faces.append(face)
                batch_mels.append(mel_chunk)
                batch_frames.append(frame)

                if len(batch_faces) >= BATCH_SIZE:
                    flush_batch()

                if (
                    (frame_index + 1) % PROGRESS_INTERVAL == 0
                    or frame_index + 1 == total_frames
                ):
                    elapsed = time.monotonic() - render_started
                    percent = (
                        (frame_index + 1) / total_frames
                    ) * 100.0

                    print(
                        f"[wav2lip] Progress {speaker}: "
                        f"{frame_index + 1}/{total_frames} "
                        f"({percent:.1f}%) | "
                        f"elapsed={elapsed:.1f}s",
                        flush=True,
                    )

                now = time.monotonic()

                if now - last_progress_time >= 60:
                    print(
                        f"[wav2lip] Still rendering {speaker}: "
                        f"prepared={frame_index + 1}/{total_frames}, "
                        f"completed={completed_frames}/{total_frames}",
                        flush=True,
                    )
                    last_progress_time = now

            flush_batch()

        finally:
            capture.release()
            writer.release()

        if (
            not silent_path.is_file()
            or silent_path.stat().st_size < 1024
        ):
            raise RuntimeError(
                "Wav2Lip generated an empty video."
            )

        print(
            f"[wav2lip] Frame rendering finished: "
            f"{completed_frames}/{total_frames}. "
            "Starting audio mux.",
            flush=True,
        )

        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(silent_path),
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
            str(output_path),
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
            )
        finally:
            silent_path.unlink(missing_ok=True)

        if result.returncode != 0:
            raise RuntimeError(
                "Wav2Lip audio mux failed:\n"
                + result.stderr[-4000:]
            )

        if (
            not output_path.is_file()
            or output_path.stat().st_size < 1024
        ):
            raise RuntimeError(
                "Wav2Lip output validation failed."
            )

        total_elapsed = time.monotonic() - render_started

        print(
            f"[wav2lip] Complete: {speaker} | "
            f"{completed_frames} frames | "
            f"{total_elapsed:.1f}s | "
            f"{cache_key[:12]}",
            flush=True,
        )
