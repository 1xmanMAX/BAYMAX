"""Lee la cámara en segundo plano y se reconecta sola si se corta."""

import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

# TCP evita imágenes rotas con Wi-Fi flojo. Hay que fijarlo antes de abrir la cámara.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

TIMEOUT_MS = 10_000


def open_capture(url: str) -> cv2.VideoCapture:
    if url.isdigit():  # webcam
        return cv2.VideoCapture(int(url))
    return cv2.VideoCapture(
        url,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_MS],
    )


class LiveCamera:
    """Guarda solo la última imagen: analizar despacio nunca acumula retraso."""

    def __init__(self, url: str, retry_seconds: float = 5):
        self.url = url
        self.retry_seconds = retry_seconds
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._last_frame_at = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="camara")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=TIMEOUT_MS / 1000 + 2)

    def take(self) -> np.ndarray | None:
        """Devuelve la última imagen, o None si no hay ninguna nueva."""
        with self._lock:
            frame, self._frame = self._frame, None
            return frame

    @property
    def seconds_without_signal(self) -> float:
        with self._lock:
            return time.monotonic() - self._last_frame_at

    def _run(self) -> None:
        is_file = Path(self.url).is_file()
        while not self._stop.is_set():
            capture = open_capture(self.url)
            # Un vídeo se lee a su velocidad real; una cámara ya marca su ritmo.
            pause = 1 / (capture.get(cv2.CAP_PROP_FPS) or 25) if is_file else 0
            while not self._stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                with self._lock:
                    self._frame = frame
                    self._last_frame_at = time.monotonic()
                if pause:
                    self._stop.wait(pause)
            capture.release()
            self._stop.wait(self.retry_seconds)
