
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODEL_CACHE = ROOT / "temp" / "cache" / "ultralytics"

MODEL_NAME = "yolov8s-worldv2.pt"
CONFIDENCE = 0.15
IMAGE_SIZE = 640

PROMPTS = [
    "human face",
    "person head",
    "cartoon face",
    "animated character face",
    "3D character face",
    "robot face",
    "puppet face",
    "animal face",
]


class UniversalFaceDetector:
    """Lazy-loaded CPU fallback detector for missed SFD faces."""

    def __init__(self) -> None:
        MODEL_CACHE.mkdir(parents=True, exist_ok=True)

        os.environ.setdefault(
            "YOLO_CONFIG_DIR",
            str(MODEL_CACHE / "config"),
        )

        self.model = None

    def _load(self) -> None:
        if self.model is not None:
            return

        try:
            from ultralytics import YOLOWorld
        except ImportError as exc:
            raise RuntimeError(
                "Universal detector requires ultralytics. "
                "Install the project requirements."
            ) from exc

        model_path = MODEL_CACHE / MODEL_NAME

        # Ultralytics downloads the model automatically if it
        # is not already available in its configured cache.
        self.model = YOLOWorld(
            str(model_path) if model_path.is_file() else MODEL_NAME
        )

        self.model.set_classes(PROMPTS)

    def detect(self, frame: Any) -> list[dict[str, Any]]:
        if frame is None or frame.size == 0:
            return []

        self._load()

        results = self.model.predict(
            source=frame,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=0.50,
            device="cpu",
            max_det=20,
            verbose=False,
        )

        detections: list[dict[str, Any]] = []

        if not results:
            return detections

        result = results[0]

        if result.boxes is None:
            return detections

        names = result.names

        for item in result.boxes:
            try:
                x1, y1, x2, y2 = (
                    float(value)
                    for value in item.xyxy[0].tolist()
                )

                confidence = float(item.conf[0].item())
                class_id = int(item.cls[0].item())

            except (TypeError, ValueError, IndexError):
                continue

            if confidence < CONFIDENCE:
                continue

            label = str(names.get(class_id, "unknown"))

            detections.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "confidence": confidence,
                "label": label,
            })

        return detections
