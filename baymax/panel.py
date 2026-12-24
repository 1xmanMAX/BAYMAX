"""Panel web: cámara en directo, zonas y estadísticas."""

import base64
import hmac
import json
import threading
from datetime import datetime, time, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .guard import Guard
from .storage import statistics

PAGE = Path(__file__).with_name("panel.html")
USER = "baymax"


def start_panel(guard: Guard, host: str, port: int, password: str) -> ThreadingHTTPServer:
    expected = "Basic " + base64.b64encode(f"{USER}:{password}".encode()).decode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if not self._allowed():
                return
            url = urlsplit(self.path)
            if url.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/video":
                self._video()
            elif url.path == "/api/foto":
                self._photo()
            elif url.path == "/api/estado":
                self._json(guard.state())
            elif url.path == "/api/estadisticas":
                self._statistics(parse_qs(url.query))
            else:
                self._json({"error": "No existe"}, 404)

        def do_POST(self):
            if not self._allowed():
                return
            # Exigir JSON impide que otra web envíe este formulario por ti.
            if self.path != "/api/zonas" or self.headers.get_content_type() != "application/json":
                self._json({"error": "No existe"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length < 20_000:
                    raise ValueError("Datos vacíos o demasiado grandes.")
                data = json.loads(self.rfile.read(length))
                guard.zones.save(data["zona"], data["puerta"])
            except (ValueError, KeyError, TypeError) as e:
                self._json({"error": f"Zona no válida: {e}"}, 400)
                return
            self._json({"ok": True})

        def _allowed(self) -> bool:
            given = self.headers.get("Authorization", "")
            if hmac.compare_digest(given.encode(), expected.encode()):
                return True
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="BAYMAX"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False

        def _statistics(self, query) -> None:
            try:
                days = min(max(int(query.get("dias", ["7"])[0]), 1), 3650)
            except ValueError:
                self._json({"error": "dias debe ser un número"}, 400)
                return
            # "1 día" es hoy desde las 00:00.
            today = datetime.combine(datetime.now().date(), time())
            since = today - timedelta(days=days - 1)
            path = guard.config.data_dir / "historial.db"
            self._json(statistics(path, since, query.get("persona", [""])[0]))

        def _photo(self) -> None:
            _, jpeg = guard.next_view(0, timeout=0)
            if guard.online and jpeg:
                self._send(200, jpeg, "image/jpeg")
            else:
                self._json({"error": "La cámara no da imagen"}, 503)

        def _video(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=imagen")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            number = 0
            try:
                while True:
                    latest, jpeg = guard.next_view(number)
                    if latest == number:
                        continue
                    number = latest
                    self.wfile.write(
                        b"--imagen\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
                    )
            except OSError:  # el navegador se cerró
                pass

        def _json(self, data, status: int = 200) -> None:
            self._send(status, json.dumps(data).encode(), "application/json")

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True, name="panel").start()
    return server
