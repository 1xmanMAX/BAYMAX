"""Envía avisos en segundo plano para que la vigilancia no se detenga."""

import json
import queue
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid

RETRY_WAITS = (2, 10, 30, 60)


def telegram_request(token: str, chat: str, text: str, photo: bytes | None):
    base = f"https://api.telegram.org/bot{token}"
    if photo is None:
        body = json.dumps({"chat_id": chat, "text": text}).encode()
        return urllib.request.Request(
            f"{base}/sendMessage", body, {"Content-Type": "application/json"}
        )
    boundary = uuid.uuid4().hex
    parts = b""
    for name, value in (("chat_id", chat), ("caption", text)):
        parts += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        ).encode()
    parts += (
        f'--{boundary}\r\nContent-Disposition: form-data; name="photo"; filename="foto.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode()
    parts += photo + f"\r\n--{boundary}--\r\n".encode()
    return urllib.request.Request(
        f"{base}/sendPhoto", parts, {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )


class Alerts:
    def __init__(self, token: str, chat: str, speaker_command=(), waits=RETRY_WAITS):
        self.token, self.chat = token, chat
        self.speaker_command = list(speaker_command)
        self.waits = waits
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True, name="avisos")
        self._thread.start()

    def notify(self, text: str, photo: bytes | None = None) -> None:
        print(f"[AVISO] {text}", flush=True)
        if self.token and self.chat:
            self._queue.put((text, photo))

    def speak(self) -> None:
        if not self.speaker_command:
            return
        # Hilo aparte: la voz no debe esperar a que Telegram responda.
        threading.Thread(target=self._play, daemon=True, name="altavoz").start()

    def close(self, timeout: float = 15) -> None:
        """Espera un poco a que salgan los avisos pendientes."""
        self._queue.put(None)
        self._thread.join(timeout)

    def send(self, text: str, photo: bytes | None = None) -> bool:
        for wait in (*self.waits, None):
            try:
                request = telegram_request(self.token, self.chat, text, photo)
                with urllib.request.urlopen(request, timeout=20):
                    return True
            except urllib.error.HTTPError as e:
                error = f"Telegram respondió {e.code}"
                if e.code in (400, 401, 403, 404):  # clave o chat mal: repetir no ayuda
                    wait = None
            except OSError as e:
                error = f"sin conexión con Telegram ({type(e).__name__})"
            except ValueError:  # p. ej. un token con espacios; no se imprime, es secreto
                error, wait = "el token de Telegram no es válido", None
            print(f"[ERROR] No se envió el aviso: {error}", flush=True)
            if wait is None:
                return False
            time.sleep(wait)
        return False

    def _run(self) -> None:
        while (item := self._queue.get()) is not None:
            self.send(*item)

    def _play(self) -> None:
        try:
            subprocess.run(self.speaker_command, check=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            print(f"[ERROR] Falló el altavoz: {e}", flush=True)
