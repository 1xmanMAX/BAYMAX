"""Une las piezas: movimiento -> persona -> zona -> rostro -> aviso -> historial."""

import threading
import time
from datetime import datetime, timedelta

import cv2
import numpy as np

from .alerts import Alerts
from .camera import LiveCamera
from .config import Config
from .motion import MotionDetector
from .storage import NAME_FORMAT, UNKNOWN, ClipRecorder, History, purge
from .tracker import Track, Tracker
from .zones import Zones

# Aunque nada se mueva, se mira cada tanto por si alguien está muy quieto.
CHECK_EVERY = 5
VIEW_WIDTH = 960
GRAY, ORANGE, RED, GREEN = (170, 170, 170), (0, 165, 255), (50, 50, 230), (80, 190, 60)


class Guard:
    def __init__(self, config: Config, detector, faces, alerts: Alerts):
        self.config = config
        self.detector = detector
        self.faces = faces
        self.alerts = alerts
        self.zones = Zones(config.data_dir / "zonas.json")
        self.motion = MotionDetector(config.motion)
        self.tracker = Tracker(self.zones, config.rules, config.grace_seconds)
        self.captures = config.data_dir / "capturas"
        self.captures.mkdir(parents=True, exist_ok=True)
        self.history = History(config.data_dir / "historial.db")
        self.clips = ClipRecorder(self.captures, config.fps)
        self.last_check = float("-inf")
        self.online = False
        # Lo que enseña el panel, que corre en otros hilos.
        self._view = threading.Condition()
        self._view_number, self._view_jpeg, self._view_people = 0, b"", []

    def process(self, frame: np.ndarray, t: float, now: datetime) -> None:
        moved = self.motion.moved(frame)
        visible: list[Track] = []
        if moved or self.tracker.tracks or t - self.last_check >= CHECK_EVERY:
            self.last_check = t
            people = self.detector.detect(frame)
            for track in self.tracker.update(t, now, people, frame.shape):
                self._record(track)
            visible = self.tracker.visible(t)
            for track in visible:
                if track.name is None and (name := self.faces.identify(frame, track.box)):
                    track.votes[name] += 1
        if not any(track.fired for track in self.tracker.tracks):
            self.clips.stop()
        self.clips.add(frame)
        alarms = self.tracker.alarms(t, now)
        drawn = self._draw(frame, visible)
        if alarms:
            self._alarm(alarms, frame, drawn, now)
        self._publish(drawn, visible)

    def _alarm(self, alarms, frame, drawn, now: datetime) -> None:
        jpeg = _jpeg(drawn)
        (self.captures / f"{now:{NAME_FORMAT}-%f}.jpg").write_bytes(jpeg)
        self.clips.start(now, frame)
        for track, rule in alarms:
            seconds = round(track.zone_seconds)
            self.alerts.notify(
                f"{rule.name}\n{self.config.camera_name}, {now:%H:%M:%S}. "
                f"{track.name or UNKNOWN} lleva {seconds // 60} min {seconds % 60} s.",
                jpeg,
            )
        if any(rule.speaker for _, rule in alarms):
            self.alerts.speak()

    def _record(self, track: Track) -> None:
        kind = track.direction(self.zones)
        self.history.add(track, kind)
        print(
            f"{track.started:%H:%M:%S} {kind}: {track.name or UNKNOWN}, "
            f"{track.zone_total:.0f} s en la zona",
            flush=True,
        )

    def _draw(self, frame: np.ndarray, visible: list[Track]) -> np.ndarray:
        image = frame.copy()
        height, width = image.shape[:2]
        k = max(1, round(width / 800))  # grosor según la resolución
        for polygon, color in ((self.zones.watch, ORANGE), (self.zones.door, GREEN)):
            if polygon:
                points = (np.array(polygon) * (width, height)).astype(np.int32)
                cv2.polylines(image, [points], True, color, 2 * k)
        for track in visible:
            box, in_zone = track.box, track.zone_since is not None
            color = RED if track.fired else ORANGE if in_zone else GRAY
            cv2.rectangle(image, (box.x, box.y), (box.x + box.w, box.y + box.h), color, 2 * k)
            cv2.circle(image, tuple(int(v) for v in box.center), 4 * k, color, -1)
            # Las letras de OpenCV no tienen tildes; el nombre completo sale en la lista.
            label = f"{track.id}" + (f" {track.zone_seconds:.0f}s" if in_zone else "")
            origin = (max(box.x, 0), max(box.y - 6 * k, 16 * k))
            for ink, thick in (((0, 0, 0), 4 * k), ((255, 255, 255), k)):
                cv2.putText(
                    image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, ink, thick, cv2.LINE_AA
                )
        return image

    def _publish(self, image: np.ndarray, visible: list[Track]) -> None:
        if image.shape[1] > VIEW_WIDTH:
            scale = VIEW_WIDTH / image.shape[1]
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        people = [
            {
                "id": k.id,
                "nombre": k.name or UNKNOWN,
                "en_zona": k.zone_since is not None,
                "segundos": round(k.zone_seconds),
                "avisos": list(k.fired),
            }
            for k in visible
        ]
        with self._view:
            self._view_number += 1
            self._view_jpeg, self._view_people = _jpeg(image), people
            self._view.notify_all()

    def next_view(self, after: int, timeout: float = 10) -> tuple[int, bytes]:
        """Espera una imagen más nueva que `after`."""
        with self._view:
            self._view.wait_for(lambda: self._view_number > after, timeout)
            return self._view_number, self._view_jpeg

    def state(self) -> dict:
        with self._view:
            people = self._view_people if self.online else []
        return {
            "camara": self.config.camera_name,
            "en_linea": self.online,
            "personas": people,
            "zona": self.zones.watch,
            "puerta": self.zones.door,
        }

    def close(self) -> None:
        for track in self.tracker.close():
            self._record(track)
        self.clips.stop()
        self.history.close()


def _jpeg(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def watch_live(guard: Guard, camera: LiveCamera) -> None:
    """Bucle principal. Termina con Ctrl+C."""
    config, alerts = guard.config, guard.alerts
    interval = 1 / config.fps
    warned = False
    next_purge = 0.0
    camera.start()
    print("Vigilando. Ctrl+C para parar.", flush=True)
    while True:
        began = time.monotonic()
        if began >= next_purge:
            purge(guard.captures, config.keep_days)
            next_purge = began + 86400
        frame = camera.take()
        if frame is not None:
            guard.online = True
            if warned:
                warned = False
                alerts.notify(f"{config.camera_name}: la cámara vuelve a funcionar.")
            guard.process(frame, began, datetime.now())
        elif camera.seconds_without_signal > 5:
            guard.online = False
            if not warned and camera.seconds_without_signal > config.offline_seconds:
                warned = True
                alerts.notify(f"{config.camera_name}: la cámara no da imagen. Revísala.")
        time.sleep(max(0, interval - (time.monotonic() - began)))


def watch_file(guard: Guard, path: str, start: datetime) -> None:
    """Analiza un vídeo grabado como si empezara a la hora `start`."""
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise RuntimeError(f"No se pudo abrir el vídeo {path}")
    video_fps = capture.get(cv2.CAP_PROP_FPS) or 25
    index, next_t = 0, 0.0
    while capture.grab():
        t = index / video_fps
        if t >= next_t:
            ok, frame = capture.retrieve()
            if ok:
                guard.process(frame, t, start + timedelta(seconds=t))
            next_t += 1 / guard.config.fps
        index += 1
    capture.release()
