from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class UniversalFaceDetector:
    """
    Lazy-loaded YOLO-World fallback.

    SFD is always the primary detector. This class is instantiated
    only when the primary detector fails to provide enough faces.
    """

    MODEL_NAME = "yolov8s-worldv2.pt"
    CONFIDENCE = 0.20

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model = None

    def _load(self) -> None:
        if self.model is not None:
            return

        try:
            from ultralytics import YOLOWorld
        except ImportError as exc:
            raise RuntimeError(
                "Universal detector requires ultralytics."
            ) from exc

        self.model = YOLOWorld(self.MODEL_NAME)

        # These are open-vocabulary object prompts, not a
        # dedicated face-classification model.
        self.model.set_classes([
            "human face",
            "person's face",
            "cartoon face",
            "animated character face",
        ])

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        if frame is None or frame.size == 0:
            return []

        self._load()

        result = self.model.predict(
            source=frame,
            conf=self.CONFIDENCE,
            device=self.device,
            verbose=False,
        )[0]

        detections = []

        if result.boxes is None:
            return detections

        height, width = frame.shape[:2]

        for item in result.boxes:
            coords = item.xyxy[0].cpu().numpy()

            x1, y1, x2, y2 = [
                int(round(float(value)))
                for value in coords
            ]

            x1 = max(0, min(width, x1))
            x2 = max(0, min(width, x2))
            y1 = max(0, min(height, y1))
            y2 = max(0, min(height, y2))

            confidence = float(item.conf[0].cpu().item())

            if x2 <= x1 or y2 <= y1:
                continue

            # Reject extremely small or implausibly large boxes.
            box_width = x2 - x1
            box_height = y2 - y1

            if box_width < 24 or box_height < 24:
                continue

            if box_width > width * 0.75:
                continue

            if box_height > height * 0.75:
                continue

            detections.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "confidence": confidence,
                "source": "universal",
            })

        return detections
