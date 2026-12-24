"""Lee config.toml y las claves de .env, y rechaza valores sin sentido."""

import os
import tomllib
from dataclasses import dataclass
from datetime import time
from pathlib import Path


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Rule:
    name: str
    start: time
    end: time
    seconds: float
    speaker: bool = False
    only_unknown: bool = False

    def active_at(self, moment: time) -> bool:
        if self.start == self.end:  # todo el día
            return True
        if self.start < self.end:
            return self.start <= moment < self.end
        return moment >= self.start or moment < self.end  # cruza la medianoche


@dataclass(frozen=True)
class Config:
    camera_url: str
    camera_name: str
    fps: float
    offline_seconds: float
    confidence: float
    motion: float
    face_similarity: float
    grace_seconds: float
    rules: tuple[Rule, ...]
    speaker_command: tuple[str, ...]
    panel_host: str
    panel_port: int
    panel_password: str
    data_dir: Path
    keep_days: int
    telegram_token: str
    telegram_chat: str


def load_env(path: Path) -> None:
    """Carga CLAVE=valor sin pisar variables que ya existan."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def load(path: Path) -> Config:
    if not path.exists():
        raise ConfigError(f"No existe {path}. Copia config.ejemplo.toml a config.toml.")
    load_env(path.parent / ".env")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        camera, detection = raw["camara"], raw["deteccion"]
        config = Config(
            camera_url=os.environ.get("BAYMAX_CAMARA", ""),
            camera_name=camera["nombre"],
            fps=float(camera["fps"]),
            offline_seconds=float(camera["segundos_sin_senal"]),
            confidence=float(detection["confianza"]),
            motion=float(detection["movimiento"]),
            face_similarity=float(raw["rostros"]["parecido"]),
            grace_seconds=float(detection["segundos_de_gracia"]),
            rules=tuple(
                Rule(
                    r["nombre"],
                    time.fromisoformat(r["desde"]),
                    time.fromisoformat(r["hasta"]),
                    float(r["segundos"]),
                    bool(r.get("altavoz", False)),
                    bool(r.get("solo_desconocidos", False)),
                )
                for r in raw.get("reglas", [])
            ),
            speaker_command=tuple(raw.get("altavoz", {}).get("comando", [])),
            panel_host=raw["panel"]["direccion"],
            panel_port=int(raw["panel"]["puerto"]),
            panel_password=os.environ.get("BAYMAX_CLAVE_PANEL", ""),
            data_dir=path.parent / raw["datos"]["carpeta"],
            keep_days=int(raw["datos"]["dias_guardados"]),
            telegram_token=os.environ.get("BAYMAX_TELEGRAM_TOKEN", ""),
            telegram_chat=os.environ.get("BAYMAX_TELEGRAM_CHAT", ""),
        )
    except KeyError as e:
        raise ConfigError(f"Falta {e} en {path}") from e
    except (ValueError, TypeError) as e:  # incluye TOML mal escrito
        raise ConfigError(f"Valor incorrecto en {path}: {e}") from e

    if not config.rules:
        raise ConfigError("No hay ninguna [[reglas]]: nunca avisaría de nada.")
    if len({r.name for r in config.rules}) != len(config.rules):
        raise ConfigError("Cada regla necesita un nombre distinto.")
    if config.fps <= 0:
        raise ConfigError("fps debe ser mayor que 0.")
    if not 0 < config.confidence < 1:
        raise ConfigError("confianza debe estar entre 0 y 1.")
    if config.keep_days < 1:
        raise ConfigError("dias_guardados debe ser 1 o más.")
    if not 0.36 <= config.face_similarity < 1:
        raise ConfigError("parecido debe estar entre 0.36 y 1.")
    return config
