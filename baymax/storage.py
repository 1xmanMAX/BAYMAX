"""Guarda fotos, vídeos y el historial de visitas."""

import sqlite3
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .tracker import Track


class History:
    """Una fila por persona vista. Es la base de las estadísticas."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS visitas (
                id INTEGER PRIMARY KEY,
                inicio TEXT NOT NULL,        -- hora local
                fin TEXT NOT NULL,
                persona TEXT,                -- vacío = desconocido
                tipo TEXT NOT NULL,          -- entrada, salida o paso
                segundos_en_zona REAL NOT NULL,
                reglas TEXT NOT NULL         -- avisos que hizo saltar
            )"""
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS por_inicio ON visitas (inicio)")
        self.db.commit()

    def add(self, track: Track, kind: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO visitas (inicio, fin, persona, tipo, segundos_en_zona, reglas)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    track.started.isoformat(timespec="seconds"),
                    track.ended.isoformat(timespec="seconds"),
                    track.name,
                    kind,
                    round(track.zone_total, 1),
                    ", ".join(track.fired),
                ),
            )

    def close(self) -> None:
        self.db.close()


UNKNOWN = "Desconocido"


def statistics(path: Path, since: datetime, person: str = "") -> dict:
    """Resumen para el panel. `person` vacío = todos."""
    db = sqlite3.connect(path)
    try:
        where = "WHERE inicio >= ?"
        params: list = [since.isoformat(timespec="seconds")]
        everyone = [
            row[0]
            for row in db.execute(
                f"SELECT DISTINCT COALESCE(persona, '{UNKNOWN}') FROM visitas {where} ORDER BY 1",
                params,
            )
        ]
        if person:
            where += f" AND COALESCE(persona, '{UNKNOWN}') = ?"
            params.append(person)
        hours = [{"hora": h, "entrada": 0, "salida": 0, "paso": 0} for h in range(24)]
        for hour, kind, count in db.execute(
            # Se entra al final del recorrido y se sale al principio.
            f"""SELECT CAST(substr(CASE tipo WHEN 'entrada' THEN fin ELSE inicio END, 12, 2)
                       AS INTEGER), tipo, COUNT(*)
                FROM visitas {where} GROUP BY 1, 2""",
            params,
        ):
            hours[hour][kind] = count
        people = db.execute(
            f"""SELECT COALESCE(persona, '{UNKNOWN}'), SUM(tipo = 'entrada'),
                       SUM(tipo = 'salida'), SUM(tipo = 'paso'), MAX(fin)
                FROM visitas {where} GROUP BY 1 ORDER BY COUNT(*) DESC""",
            params,
        ).fetchall()
        latest = db.execute(
            f"""SELECT inicio, COALESCE(persona, '{UNKNOWN}'), tipo, segundos_en_zona, reglas
                FROM visitas {where} ORDER BY inicio DESC LIMIT 30""",
            params,
        ).fetchall()
        alerts = db.execute(
            f"SELECT COUNT(*) FROM visitas {where} AND reglas != ''", params
        ).fetchone()[0]
    finally:
        db.close()
    return {
        "nombres": everyone,
        "horas": hours,
        "personas": [
            dict(zip(("nombre", "entrada", "salida", "paso", "ultima"), row)) for row in people
        ],
        "ultimas": [
            dict(zip(("inicio", "nombre", "tipo", "segundos", "reglas"), row)) for row in latest
        ],
        "avisos": alerts,
    }


class ClipRecorder:
    """Graba desde unos segundos ANTES de la alerta hasta que acaba la visita."""

    def __init__(self, folder: Path, fps: float, before: float = 10, limit: float = 120):
        self.folder = folder
        self.fps = fps
        self.recent: deque[bytes] = deque(maxlen=max(1, round(before * fps)))
        self.max_frames = round(limit * fps)
        self.writer: cv2.VideoWriter | None = None
        self.written = 0

    def add(self, frame: np.ndarray) -> None:
        if self.writer is not None:
            self._write(frame)
        else:
            # En JPEG: diez segundos sin comprimir ocuparían cientos de MB.
            self.recent.append(cv2.imencode(".jpg", frame)[1].tobytes())

    def start(self, moment: datetime, frame: np.ndarray) -> None:
        if self.writer is not None:
            return
        path = self.folder / f"{moment:%Y-%m-%d_%H-%M-%S}.mp4"
        self.size = (frame.shape[1], frame.shape[0])
        self.writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size
        )
        self.written = 0
        for data in self.recent:
            self._write(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR))
        self.recent.clear()

    def _write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self.writer.write(frame)
        self.written += 1
        if self.written >= self.max_frames:
            self.stop()

    def stop(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None


def purge(folder: Path, keep_days: int) -> None:
    limit = time.time() - keep_days * 86400
    for path in folder.glob("*"):
        if path.suffix in (".jpg", ".mp4") and path.stat().st_mtime < limit:
            path.unlink()
