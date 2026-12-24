"""Conector MCP: deja que un asistente (Hermes, u otro) consulte BAYMAX.

Todo es de solo lectura. El asistente no puede apagar la vigilancia, tocar las
reglas ni borrar nada, y los avisos urgentes no pasan por él.
"""

import base64
import functools
import json
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from .config import Config
from .panel import USER
from .storage import NAME_FORMAT, statistics, visits

READ_ONLY = ToolAnnotations(read_only_hint=True)
MAX_PHOTOS = 4
PHOTO_WIDTH = 1280

INSTRUCTIONS = """BAYMAX vigila con una cámara la puerta de la casa del usuario.
- Las horas son locales, en formato 2026-01-31T03:00:00. "Anoche" va de la noche de ayer a esta mañana.
- "entrada" y "salida" se deducen de dónde aparece y desaparece la persona; "paso" es alguien que no entró ni salió.
- "Desconocido" significa que no se reconoció el rostro. Puede ser alguien de casa mal visto: no afirmes que es un intruso.
- Si no hay datos, dilo. No inventes visitas ni nombres."""


def explained(tool):
    """Sin esto la librería oculta la causa y el asistente solo vería "error"."""

    @functools.wraps(tool)
    def wrapper(*args, **kwargs):
        try:
            return tool(*args, **kwargs)
        except (RuntimeError, ValueError) as e:
            raise ToolError(str(e)) from e

    return wrapper


def period(desde: str, hasta: str) -> tuple[datetime, datetime]:
    """Vacío = las últimas 24 horas."""
    try:
        end = datetime.fromisoformat(hasta) if hasta else datetime.now()
        start = datetime.fromisoformat(desde) if desde else end - timedelta(days=1)
    except ValueError as e:
        raise ValueError("Usa fechas como 2026-01-31T03:00:00") from e
    # Con zona horaria se convierte a la hora local, que es la del historial.
    start, end = (d.astimezone().replace(tzinfo=None) if d.tzinfo else d for d in (start, end))
    if start >= end:
        raise ValueError("'desde' debe ser anterior a 'hasta'.")
    return start, end


def photos_between(folder: Path, start: datetime, end: datetime) -> list[tuple[datetime, Path]]:
    found = []
    for path in folder.glob("*.jpg"):
        try:
            moment = datetime.strptime(path.stem, NAME_FORMAT + "-%f")
        except ValueError:
            continue
        if start <= moment <= end:
            found.append((moment, path))
    return sorted(found)


def build_server(config: Config) -> MCPServer:
    server = MCPServer("baymax", instructions=INSTRUCTIONS)
    history = config.data_dir / "historial.db"
    captures = config.data_dir / "capturas"

    def ask_panel(path: str) -> bytes:
        token = base64.b64encode(f"{USER}:{config.panel_password}".encode()).decode()
        host = "127.0.0.1" if config.panel_host == "0.0.0.0" else config.panel_host
        request = urllib.request.Request(
            f"http://{host}:{config.panel_port}{path}", headers={"Authorization": f"Basic {token}"}
        )
        # Sin proxy: el panel está en este mismo ordenador.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=5) as response:
                return response.read()
        except urllib.error.HTTPError as e:
            if e.code == 503:
                raise RuntimeError("La cámara no da imagen ahora mismo.") from e
            raise RuntimeError(f"El panel de BAYMAX respondió {e.code}.") from e
        except OSError as e:
            raise RuntimeError("BAYMAX no está vigilando ahora mismo (programa parado).") from e

    @server.tool(annotations=READ_ONLY)
    @explained
    def estado_actual() -> dict:
        """Qué pasa ahora: si la cámara funciona y quién está en la imagen."""
        state = json.loads(ask_panel("/api/estado"))
        return {
            "hora": datetime.now().isoformat(timespec="seconds"),
            "camara_funciona": state["en_linea"],
            "personas": state["personas"],
        }

    @server.tool(annotations=READ_ONLY)
    @explained
    def foto_actual() -> Image:
        """Foto de la puerta en este momento."""
        return Image(data=ask_panel("/api/foto"), format="jpeg")

    @server.tool(annotations=READ_ONLY)
    @explained
    def resumen(desde: str = "", hasta: str = "", persona: str = "") -> dict:
        """Totales de entradas y salidas por hora y por persona.

        Para costumbres o comparaciones usa periodos largos (30 días).
        Sin fechas, las últimas 24 horas. `persona` puede ser "Desconocido".
        """
        start, end = period(desde, hasta)
        stats = statistics(history, start, persona, until=end)
        return {
            "desde": start.isoformat(timespec="seconds"),
            "hasta": end.isoformat(timespec="seconds"),
            "por_hora": [h for h in stats["horas"] if h["entrada"] + h["salida"] + h["paso"]],
            "por_persona": stats["personas"],
            "visitas_con_aviso": stats["avisos"],
        }

    @server.tool(annotations=READ_ONLY)
    @explained
    def visitas(
        desde: str = "", hasta: str = "", persona: str = "", solo_avisos: bool = False
    ) -> dict:
        """Lista de visitas, la más reciente primero: quién, cuándo y cuánto se quedó.

        Sin fechas, las últimas 24 horas. `solo_avisos` deja solo las que hicieron
        saltar una alarma.
        """
        start, end = period(desde, hasta)
        rows = visits(history, start, end, persona, solo_avisos, limit=101)
        return {
            "desde": start.isoformat(timespec="seconds"),
            "hasta": end.isoformat(timespec="seconds"),
            "visitas": rows[:100],
            "hay_mas": len(rows) > 100,
        }

    @server.tool(annotations=READ_ONLY, structured_output=False)
    @explained
    def fotos_de_avisos(desde: str = "", hasta: str = "") -> list:
        """Fotos guardadas cuando saltó un aviso (las 4 más recientes del periodo)."""
        start, end = period(desde, hasta)
        found = photos_between(captures, start, end)
        if not found:
            return ["No hay fotos en ese periodo."]
        result: list = [f"{len(found)} fotos en el periodo; se muestran {min(len(found), MAX_PHOTOS)}."]
        for moment, path in found[-MAX_PHOTOS:]:
            result += [f"{moment:%Y-%m-%d %H:%M:%S}", Image(data=_shrink(path), format="jpeg")]
        return result

    return server


def _shrink(path: Path) -> bytes:
    data = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[1] <= PHOTO_WIDTH:
        return data
    scale = PHOTO_WIDTH / image.shape[1]
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
