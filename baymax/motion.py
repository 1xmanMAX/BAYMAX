"""Primer filtro: solo se buscan personas si algo se mueve en la imagen."""

import cv2
import numpy as np


class MotionDetector:
    def __init__(self, min_fraction: float):
        self.min_fraction = min_fraction
        self.background: np.ndarray | None = None

    def moved(self, frame: np.ndarray) -> bool:
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0)
        gray = gray.astype(np.float32)
        if self.background is None:
            self.background = gray
            return True
        changed = float(np.mean(cv2.absdiff(gray, self.background) > 18))
        # El fondo se adapta despacio a sombras y cambios de luz.
        cv2.accumulateWeighted(gray, self.background, 0.1)
        return changed >= self.min_fraction
