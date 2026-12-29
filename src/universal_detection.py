
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_CACHE = ROOT / "temp" / "cache" / "ultralytics"

MODEL_NAME = "yolov8s-worldv2.pt"
IMAGE_SIZE = 640
CONFIDENCE = 0.20

# Open-vocabulary prompts. These are fallback classes, not
# assumptions about the character's position or identity.
CHARACTER_PROMPTS = [
    "human face",
    "person head",
    "cartoon face",
    "animated character face",
    "3D animated character face",
    "video game character face",
    "robot face",
    "android face",
    "puppet face",
    "mascot face",
    "animal face",
    "animal head",
    "dog face",
    "cat face",
    "goat face",
    "sheep face",
    "pig face",
    "horse head",
    "cow head",
    "bird head",
    "fish head",
    "reptile head",
    "monster face",
    "creature face",
    "character head",
    "muzzle",
]


class UniversalCharacterDetector:
    """
    Lazy-loaded YOLO-World fallback detector.

    SFD remains the primary detector. This class is intended to
    be called only when SFD cannot provide a usable detection.

    Returns boxes in pixel coordinates:
        {
            "x1": int,
            "y1": int,
            "x2": int,
            "y2": int,
            "confidence": float,
            "label": str,
        }
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        confidence: float = CONFIDENCE,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        self.model_name = model_name
        self.confidence = float(confidence)
        self.image_size = int(image_size)
        self._model: Any = None

    def _load_model(self) -> None:
        if self._model is not None:
            return

        MODEL_CACHE.mkdir(
            parents=True,
            exist_ok=True,
        )

        os.environ.setdefault(
            "YOLO_CONFIG_DIR",
            str(MODEL_CACHE),
        )

        try:
            from ultralytics import YOLOWorld
        except ImportError as exc:
            raise RuntimeError(
                "Universal detector dependency is missing. "
                "Install the configured Ultralytics package."
            ) from exc

        print(
            "[universal-detection] Loading YOLO-World "
            "fallback model on CPU...",
            flush=True,
        )

        self._model = YOLOWorld(
            self.model_name,
            verbose=False,
        )

        self._model.set_classes(
            CHARACTER_PROMPTS
        )

        print(
            "[universal-detection] Model ready.",
            flush=True,
        )

    def detect(
        self,
        frame: np.ndarray,
    ) -> list[dict[str, Any]]:
        """
        Detect possible character/face regions in one BGR frame.

        An empty list means no sufficiently confident candidate
        was found. Model-loading or inference errors are raised
        so the caller can log and handle fallback failure.
        """

        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.size == 0
        ):
            return []

        self._load_model()

        height, width = frame.shape[:2]

        results = self._model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence,
            device="cpu",
            verbose=False,
        )

        if not results:
            return []

        result = results[0]
        detections = getattr(result, "boxes", None)

        if detections is None:
            return []

        candidates: list[dict[str, Any]] = []

        for detection in detections:
            try:
                coordinates = (
                    detection.xyxy[0]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(float)
                )

                confidence = float(
                    detection.conf[0]
                    .detach()
                    .cpu()
                    .item()
                )

                class_id = int(
                    detection.cls[0]
                    .detach()
                    .cpu()
                    .item()
                )

            except (
                AttributeError,
                IndexError,
                TypeError,
                ValueError,
            ):
                continue

            if len(coordinates) != 4:
                continue

            x1, y1, x2, y2 = coordinates

            x1 = max(0, min(width, int(round(x1))))
            y1 = max(0, min(height, int(round(y1))))
            x2 = max(0, min(width, int(round(x2))))
            y2 = max(0, min(height, int(round(y2))))

            if (
                x2 <= x1
                or y2 <= y1
                or confidence < self.confidence
            ):
                continue

            names = getattr(
                result,
                "names",
                {},
            )

            if isinstance(names, dict):
                label = str(
                    names.get(class_id, "character")
                )
            else:
                label = "character"

            candidates.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "confidence": confidence,
                "label": label,
            })

        candidates.sort(
            key=lambda item: (
                item["confidence"],
                (item["x2"] - item["x1"])
                * (item["y2"] - item["y1"]),
            ),
            reverse=True,
        )

        return candidates
