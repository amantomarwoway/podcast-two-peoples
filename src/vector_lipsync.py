
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np


FPS = 25
WIDTH = 1280
HEIGHT = 720

SHAPES = tuple("ABCDEFGHX")

SPRITE_VERSION = "shared-mouth-pack-v2"
TRACKER_VERSION = "speaker-locked-smoothed-mouth-v2"


class RhubarbLipSync:
    """Audio cue generation plus tracked PNG mouth compositing."""

    def __init__(
        self,
        root: Path,
        input_dir: Path,
        temp_dir: Path,
    ) -> None:

        self.root = root
        self.input_dir = input_dir
        self.temp_dir = temp_dir

        self.rhubarb = Path(
            os.environ.get(
                "RHUBARB_BIN",
                root / "bin" / "rhubarb",
            )
        )

        self.sprites = self._load_sprites()
        self._normalized_cache: dict[str, Path] = {}
        self._geometry_state: dict[
            str, tuple[float, float, float, float]
        ] = {}

    def _find_sprite(self, shape: str) -> Path:
        candidates = (
            f"{shape.lower()}_png.png",
            f"{shape.lower()}_png",
            f"{shape.lower()}.png",
            f"{shape.lower()}",
        )

        for name in candidates:
            path = self.input_dir / name

            if path.is_file() and path.stat().st_size:
                return path

        raise FileNotFoundError(
            f"Missing mouth PNG for shape {shape}. "
            f"Expected input/{shape.lower()}_png.png "
            f"(also accepts {shape.lower()}_png or {shape.lower()}.png)."
        )

    def _load_sprites(self) -> dict[str, np.ndarray]:
        sprites: dict[str, np.ndarray] = {}

        for shape in SHAPES:
            path = self._find_sprite(shape)

            image = cv2.imread(
                str(path),
                cv2.IMREAD_UNCHANGED,
            )

            if image is None:
                raise RuntimeError(
                    f"Cannot read mouth PNG: {path}"
                )

            if image.ndim != 3 or image.shape[2] not in (3, 4):
                raise ValueError(
                    f"Mouth sprite must be RGB/RGBA PNG: {path}"
                )

            if image.shape[2] == 3:
                alpha = np.full(
                    image.shape[:2] + (1,),
                    255,
                    dtype=np.uint8,
                )

                image = np.concatenate(
                    (image, alpha),
                    axis=2,
                )

            alpha = image[:, :, 3]
            ys, xs = np.where(alpha > 8)

            if len(xs):
                x1 = max(0, int(xs.min()) - 2)
                x2 = min(image.shape[1], int(xs.max()) + 3)
                y1 = max(0, int(ys.min()) - 2)
                y2 = min(image.shape[0], int(ys.max()) + 3)

                image = image[y1:y2, x1:x2]

            sprites[shape] = image

        return sprites

    @staticmethod
    def _run(command: list[str], label: str) -> None:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
        )

        if result.returncode:
            raise RuntimeError(
                f"{label} failed ({result.returncode}).\n"
                f"STDOUT: {result.stdout[-3000:]}\n"
                f"STDERR: {result.stderr[-5000:]}"
            )

    def _make_cues(
        self,
        audio: Path,
        dialog_text: str,
        cache_key: str,
    ) -> list[dict[str, Any]]:

        if not self.rhubarb.is_file():
            raise FileNotFoundError(
                f"Rhubarb executable not found: {self.rhubarb}"
            )

        cue_dir = (
            self.temp_dir
            / "cache"
            / "rhubarb_cues"
        )

        cue_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        digest = hashlib.sha256()

        with audio.open("rb") as handle:
            for chunk in iter(
                lambda: handle.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        cue_key = digest.hexdigest()

        json_path = cue_dir / f"{cue_key}.json"
        dialog_path = cue_dir / f"{cue_key}.txt"

        dialog_path.write_text(
            dialog_text.strip() + "\n",
            encoding="utf-8",
        )

        if (
            not json_path.is_file()
            or json_path.stat().st_mtime < audio.stat().st_mtime
        ):
            self._run(
                [
                    str(self.rhubarb),
                    "--recognizer", "phonetic",
                    "--extendedShapes", "GHX",
                    "--exportFormat", "json",
                    "--dialogFile", str(dialog_path),
                    "--output", str(json_path),
                    str(audio),
                ],
                "Rhubarb mouth-cue analysis",
            )

        payload = json.loads(
            json_path.read_text(encoding="utf-8")
        )

        cues = payload.get("mouthCues")

        if not isinstance(cues, list) or not cues:
            raise RuntimeError(
                f"Rhubarb returned no mouth cues for {audio}"
            )

        normalized = []

        for cue in cues:
            try:
                start = max(0.0, float(cue["start"]))
                end = max(start, float(cue["end"]))

                shape = str(
                    cue.get("value", cue.get("mouth", "X"))
                ).upper().strip()

            except (KeyError, TypeError, ValueError):
                continue

            if shape not in self.sprites or end <= start:
                continue

            normalized.append({
                "start": start,
                "end": end,
                "mouth": shape,
            })

        if not normalized:
            sample = cues[:3]

            raise RuntimeError(
                f"Rhubarb cues contain no usable mouth shapes: {audio}. "
                f"Available sprite shapes: {sorted(self.sprites.keys())}. "
                f"Sample returned cues: {sample}"
            )

        return normalized

    def _normalized_source(self, source_video: Path) -> Path:
        digest_builder = hashlib.sha256()

        with source_video.open("rb") as handle:
            for chunk in iter(
                lambda: handle.read(1024 * 1024),
                b"",
            ):
                digest_builder.update(chunk)

        digest = digest_builder.hexdigest()

        if (
            digest in self._normalized_cache
            and self._normalized_cache[digest].is_file()
        ):
            return self._normalized_cache[digest]

        normalized_dir = (
            self.temp_dir
            / "cache"
            / "normalized_sources"
        )

        normalized_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        normalized = (
            normalized_dir
            / f"source_{digest[:20]}_25fps.mp4"
        )

        if normalized.is_file() and normalized.stat().st_size > 128:
            self._normalized_cache[digest] = normalized
            return normalized

        temporary = normalized.with_name(
            normalized.stem + ".building.mp4"
        )

        temporary.unlink(missing_ok=True)

        self._run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-i", str(source_video),
                "-an",
                "-vf",
                "scale=1280:720:force_original_aspect_ratio=decrease,"
                "pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=25,setsar=1",
                "-r", "25",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                str(temporary),
            ],
            "Normalize source clip for tracked mouth animation",
        )

        if not temporary.is_file() or temporary.stat().st_size < 128:
            raise RuntimeError(
                f"Could not normalize source clip: {source_video}"
            )

        temporary.replace(normalized)

        self._normalized_cache[digest] = normalized

        return normalized

    @staticmethod
    def _letterbox(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]

        scale = min(
            WIDTH / w,
            HEIGHT / h,
        )

        nw = max(1, round(w * scale))
        nh = max(1, round(h * scale))

        resized = cv2.resize(
            frame,
            (nw, nh),
            interpolation=(
                cv2.INTER_AREA
                if scale < 1
                else cv2.INTER_LINEAR
            ),
        )

        canvas = np.zeros(
            (HEIGHT, WIDTH, 3),
            dtype=np.uint8,
        )

        x = (WIDTH - nw) // 2
        y = (HEIGHT - nh) // 2

        canvas[y:y + nh, x:x + nw] = resized

        return canvas

    @staticmethod
    def _face_for_speaker(
        faces: list[Any],
        speaker: str,
        previous_center: tuple[float, float] | None,
    ) -> tuple[Any | None, tuple[float, float] | None]:
        """
        Keep each speaker attached to their known half of the two-person frame.
        Rohan is on the right; Tarun is on the left.
        """
        if not faces:
            return None, previous_center

        normalized_speaker = speaker.strip().lower()

        if normalized_speaker not in {"rohan", "tarun"}:
            raise ValueError(
                f"Unsupported speaker '{speaker}'. "
                "Expected 'rohan' or 'tarun'."
            )

        midpoint = WIDTH * 0.50
        side_candidates = []

        for face in faces:
            center = (
                float(face.landmark[1].x) * WIDTH,
                float(face.landmark[1].y) * HEIGHT,
            )

            x, y = center

            if normalized_speaker == "rohan" and x >= midpoint:
                side_candidates.append((x, y, face))

            elif normalized_speaker == "tarun" and x <= midpoint:
                side_candidates.append((x, y, face))

        if not side_candidates:
            return None, previous_center

        if previous_center is None:
            selected = (
                max(side_candidates, key=lambda item: item[0])
                if normalized_speaker == "rohan"
                else min(side_candidates, key=lambda item: item[0])
            )

            return selected[2], (selected[0], selected[1])

        selected = min(
            side_candidates,
            key=lambda item: math.dist(
                previous_center,
                (item[0], item[1]),
            ),
        )

        distance = math.dist(
            previous_center,
            (selected[0], selected[1]),
        )

        if distance > WIDTH * 0.12:
            return None, previous_center

        return selected[2], (selected[0], selected[1])

    @staticmethod
    def _landmark_xy(
        face: Any,
        index: int,
    ) -> tuple[float, float]:

        point = face.landmark[index]

        return (
            point.x * WIDTH,
            point.y * HEIGHT,
        )

    def _mouth_geometry(
        self,
        face: Any,
    ) -> tuple[float, float, float, float] | None:

        left = self._landmark_xy(face, 61)
        right = self._landmark_xy(face, 291)

        upper = self._landmark_xy(face, 13)
        lower = self._landmark_xy(face, 14)

        eye_left = self._landmark_xy(face, 33)
        eye_right = self._landmark_xy(face, 263)

        mouth_width = math.dist(left, right)

        if mouth_width < 5:
            return None

        cx = (left[0] + right[0]) / 2.0
        cy = (upper[1] + lower[1]) / 2.0

        angle = math.degrees(
            math.atan2(
                eye_right[1] - eye_left[1],
                eye_right[0] - eye_left[0],
            )
        )

        face_width = math.dist(
            self._landmark_xy(face, 234),
            self._landmark_xy(face, 454),
        )

        return (
            cx,
            cy,
            max(mouth_width, face_width * 0.20),
            angle,
        )

    @staticmethod
    def _hand_occlusion_mask(
        frame_shape: tuple[int, ...],
        hand_results: Any,
    ) -> np.ndarray | None:

        if (
            not hand_results
            or not hand_results.multi_hand_landmarks
        ):
            return None

        h, w = frame_shape[:2]

        mask = np.zeros(
            (h, w),
            dtype=np.uint8,
        )

        for hand in hand_results.multi_hand_landmarks:
            points = np.array(
                [
                    [int(p.x * w), int(p.y * h)]
                    for p in hand.landmark
                ],
                dtype=np.int32,
            )

            hull = cv2.convexHull(points)

            cv2.fillConvexPoly(
                mask,
                hull,
                255,
            )

        return cv2.dilate(
            mask,
            np.ones((11, 11), dtype=np.uint8),
            iterations=1,
        )

    def _composite_mouth(
        self,
        frame: np.ndarray,
        face: Any | None,
        shape: str,
        hand_mask: np.ndarray | None,
        speaker: str = "rohan",
    ) -> np.ndarray:

        if face is None:
            return frame

        geometry = self._mouth_geometry(face)

        if geometry is None:
            return frame

        cx, cy, mouth_width, angle = geometry

        previous = self._geometry_state.get(speaker)
        smoothing = 0.28

        if previous is not None:
            cx = previous[0] + smoothing * (cx - previous[0])
            cy = previous[1] + smoothing * (cy - previous[1])

            mouth_width = (
                previous[2]
                + smoothing * (mouth_width - previous[2])
            )

            angle_delta = (
                (angle - previous[3] + 180.0) % 360.0
            ) - 180.0

            angle = previous[3] + smoothing * angle_delta

        self._geometry_state[speaker] = (
            cx,
            cy,
            mouth_width,
            angle,
        )

        sprite = self.sprites[shape]

        sh, sw = sprite.shape[:2]

        target_w = max(
            12,
            int(round(mouth_width * 1.10)),
        )

        target_h = max(
            8,
            int(round(target_w * sh / max(1, sw))),
        )

        resized = cv2.resize(
            sprite,
            (target_w, target_h),
            interpolation=(
                cv2.INTER_AREA
                if target_w < sw
                else cv2.INTER_LINEAR
            ),
        )

        rgb = resized[:, :, :3]
        alpha = resized[:, :, 3]

        matrix = cv2.getRotationMatrix2D(
            (target_w / 2.0, target_h / 2.0),
            angle,
            1.0,
        )

        rotated_rgb = cv2.warpAffine(
            rgb,
            matrix,
            (target_w, target_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        rotated_alpha = cv2.warpAffine(
            alpha,
            matrix,
            (target_w, target_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        rotated_alpha = cv2.GaussianBlur(
            rotated_alpha,
            (3, 3),
            0.65,
        )

        x1 = int(round(cx - target_w / 2))
        y1 = int(round(cy - target_h / 2))

        x2 = x1 + target_w
        y2 = y1 + target_h

        fx1 = max(0, x1)
        fy1 = max(0, y1)
        fx2 = min(WIDTH, x2)
        fy2 = min(HEIGHT, y2)

        if fx2 <= fx1 or fy2 <= fy1:
            return frame

        sx1 = fx1 - x1
        sy1 = fy1 - y1

        sx2 = sx1 + (fx2 - fx1)
        sy2 = sy1 + (fy2 - fy1)

        original_roi = frame[fy1:fy2, fx1:fx2].copy()

        overlay = rotated_rgb[
            sy1:sy2,
            sx1:sx2,
        ]

        alpha_roi = (
            rotated_alpha[sy1:sy2, sx1:sx2]
            .astype(np.float32)
            / 255.0
        )[:, :, None]

        # Remove the original mouth before compositing the replacement.
        cleanup_mask = np.zeros(
            (fy2 - fy1, fx2 - fx1),
            dtype=np.uint8,
        )

        ellipse_center = (
            int(round(cx)) - fx1,
            int(round(cy)) - fy1,
        )

        ellipse_axes = (
            max(3, int(round(target_w * 0.58))),
            max(3, int(round(target_h * 0.72))),
        )

        cv2.ellipse(
            cleanup_mask,
            ellipse_center,
            ellipse_axes,
            angle,
            0,
            360,
            255,
            -1,
            lineType=cv2.LINE_AA,
        )

        cleaned_roi = cv2.inpaint(
            original_roi,
            cleanup_mask,
            3,
            cv2.INPAINT_TELEA,
        )

        blended = (
            overlay.astype(np.float32) * alpha_roi
            + cleaned_roi.astype(np.float32) * (1.0 - alpha_roi)
        ).clip(0, 255).astype(np.uint8)

        # Restore hands in front of the mouth sprite.
        if hand_mask is not None:
            hand = hand_mask[fy1:fy2, fx1:fx2] > 0
            blended[hand] = original_roi[hand]

        result = frame.copy()

        result[fy1:fy2, fx1:fx2] = blended

        return result

    @staticmethod
    def _cue_at(
        cues: list[dict[str, Any]],
        timestamp: float,
        cue_index: int,
    ) -> tuple[str, int]:

        while (
            cue_index + 1 < len(cues)
            and timestamp >= cues[cue_index]["end"]
        ):
            cue_index += 1

        cue = cues[cue_index]

        if cue["start"] <= timestamp < cue["end"]:
            return cue["mouth"], cue_index

        return "X", cue_index

    def render(
        self,
        *,
        speaker: str,
        source_video: Path,
        audio_path: Path,
        output_path: Path,
        source_offset_frames: int,
        dialog_text: str,
        cache_key: str,
    ) -> None:

        cues = self._make_cues(
            audio_path,
            dialog_text,
            cache_key,
        )

        normalized_source = self._normalized_source(
            source_video
        )

        capture = cv2.VideoCapture(
            str(normalized_source)
        )

        if not capture.isOpened():
            raise RuntimeError(
                f"Cannot open normalized source video: {normalized_source}"
            )

        source_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if source_count <= 0:
            capture.release()

            raise RuntimeError(
                f"Source video has no frames: {source_video}"
            )

        offset = int(source_offset_frames) % source_count

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            offset,
        )

        audio_probe = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=nw=1:nk=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        audio_duration = float(
            audio_probe.stdout.strip()
        )

        frame_total = max(
            1,
            int(math.ceil(audio_duration * FPS)),
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        silent_video = (
            self.temp_dir
            / f"{cache_key}.mouths.mp4"
        )

        silent_video.unlink(missing_ok=True)

        writer = cv2.VideoWriter(
            str(silent_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            FPS,
            (WIDTH, HEIGHT),
        )

        if not writer.isOpened():
            capture.release()

            raise RuntimeError(
                "Could not initialize mouth-composite video writer"
            )

        face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=2,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=4,
            model_complexity=0,
            min_detection_confidence=0.45,
            min_tracking_confidence=0.45,
        )

        last_hand_mask = None
        cue_index = 0

        self._geometry_state.pop(speaker, None)

        previous_face_center = None
        frames_written = 0

        try:
            for frame_index in range(frame_total):
                ok, raw = capture.read()

                if not ok:
                    capture.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        0,
                    )

                    ok, raw = capture.read()

                if not ok:
                    raise RuntimeError(
                        f"Could not decode source frame "
                        f"{frame_index} from {source_video}"
                    )

                frame = self._letterbox(raw)

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                # Run landmark models at half resolution.
                tracking_rgb = cv2.resize(
                    rgb,
                    (640, 360),
                    interpolation=cv2.INTER_AREA,
                )

                tracking_rgb.flags.writeable = False

                face_result = face_mesh.process(
                    tracking_rgb
                )

                if frame_index % 3 == 0 or last_hand_mask is None:
                    hand_result = hands.process(
                        tracking_rgb
                    )

                    last_hand_mask = self._hand_occlusion_mask(
                        frame.shape,
                        hand_result,
                    )

                timestamp = frame_index / FPS

                shape, cue_index = self._cue_at(
                    cues,
                    timestamp,
                    cue_index,
                )

                face, previous_face_center = self._face_for_speaker(
                    face_result.multi_face_landmarks or [],
                    speaker,
                    previous_face_center,
                )

                rendered = self._composite_mouth(
                    frame,
                    face,
                    shape,
                    last_hand_mask,
                    speaker=speaker,
                )

                writer.write(rendered)
                frames_written += 1

        finally:
            capture.release()
            writer.release()
            face_mesh.close()
            hands.close()

        if (
            frames_written != frame_total
            or not silent_video.is_file()
            or silent_video.stat().st_size < 128
        ):
            silent_video.unlink(missing_ok=True)

            raise RuntimeError(
                "Mouth-composite video was not rendered completely"
            )

        temporary_output = output_path.with_name(
            output_path.stem + ".building.mp4"
        )

        temporary_output.unlink(missing_ok=True)

        try:
            self._run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel", "error",
                    "-i", str(silent_video),
                    "-i", str(audio_path),
                    "-map", "0:v:0",
                    "-map", "1:a:0",
                    "-c:v", "libx264",
                    "-preset", "veryfast",
                    "-crf", "19",
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac",
                    "-b:a", "192k",
                    "-ar", "44100",
                    "-ac", "2",
                    "-shortest",
                    "-movflags", "+faststart",
                    str(temporary_output),
                ],
                f"Mux {speaker} mouth animation",
            )

            if (
                not temporary_output.is_file()
                or temporary_output.stat().st_size < 128
            ):
                raise RuntimeError(
                    "FFmpeg did not create the final lip-sync segment"
                )

            temporary_output.replace(output_path)

        finally:
            silent_video.unlink(missing_ok=True)
            temporary_output.unlink(missing_ok=True)
