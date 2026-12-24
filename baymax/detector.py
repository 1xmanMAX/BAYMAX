"""Detecta personas con YOLOX-tiny (licencia Apache 2.0), sin tarjeta gráfica."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SIZE = 416
PERSON = 0  # primera clase de COCO


@dataclass(frozen=True)
class Person:
    x: int
    y: int
    w: int
    h: int
    score: float

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


class PersonDetector:
    def __init__(self, model: Path, confidence: float):
        self.net = cv2.dnn.readNetFromONNX(str(model))
        self.confidence = confidence
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = SIZE // stride
            ys, xs = np.mgrid[:n, :n]
            grids.append(np.stack((xs, ys), axis=-1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), stride))
        self.grid = np.concatenate(grids)
        self.stride = np.concatenate(strides)

    def detect(self, frame: np.ndarray) -> list[Person]:
        height, width = frame.shape[:2]
        scale = min(SIZE / width, SIZE / height)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
        canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        self.net.setInput(cv2.dnn.blobFromImage(canvas))
        out = self.net.forward().reshape(-1, 85)

        scores = out[:, 4] * out[:, 5 + PERSON]
        keep = scores >= self.confidence
        scores = scores[keep]
        center = (out[keep, :2] + self.grid[keep]) * self.stride[keep] / scale
        size = np.exp(out[keep, 2:4]) * self.stride[keep] / scale
        boxes = np.hstack((center - size / 2, size))
        chosen = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.confidence, 0.45)
        return [
            Person(*(int(v) for v in boxes[i]), float(scores[i]))
            for i in np.array(chosen, dtype=int).flatten()
        ]
