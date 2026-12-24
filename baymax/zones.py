"""Zonas dibujadas en el panel, en coordenadas 0-1 (sirven a cualquier resolución)."""

import json
from pathlib import Path

import cv2
import numpy as np

WHOLE_IMAGE = [[0, 0], [1, 0], [1, 1], [0, 1]]
Point = tuple[float, float]


class Zones:
    """`watch`: donde se cuentan los segundos. `door`: el hueco de la puerta."""

    def __init__(self, path: Path):
        self.path = path
        data = json.loads(path.read_text()) if path.exists() else {}
        self._set(data.get("zona", WHOLE_IMAGE), data.get("puerta", []))

    def save(self, watch, door) -> None:
        self._set(watch, door)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"zona": self.watch, "puerta": self.door}))

    def _set(self, watch, door) -> None:
        watch, door = _polygon(watch), _polygon(door)
        if not watch:
            raise ValueError("La zona vigilada no puede estar vacía.")
        self.watch, self.door = watch, door

    def in_watch(self, point: Point) -> bool:
        return _inside(self.watch, point)

    def in_door(self, point: Point) -> bool:
        return bool(self.door) and _inside(self.door, point)


def _polygon(points) -> list[list[float]]:
    polygon = [[float(x), float(y)] for x, y in points]
    if polygon and len(polygon) < 3:
        raise ValueError("Una zona necesita 3 puntos o más.")
    if any(not 0 <= v <= 1 for point in polygon for v in point):
        raise ValueError("Los puntos deben estar entre 0 y 1.")
    return polygon


def _inside(polygon, point: Point) -> bool:
    return cv2.pointPolygonTest(np.array(polygon, np.float32), point, False) >= 0
