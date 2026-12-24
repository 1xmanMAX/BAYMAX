import argparse
import shlex
import signal
import sys
from dataclasses import replace
from datetime import datetime, time
from pathlib import Path

from . import config as cfg
from .alerts import Alerts
from .camera import LiveCamera
from .detector import PersonDetector
from .faces import FaceRecognizer
from .guard import Guard, watch_file, watch_live
from .models import ensure_models
from .panel import USER, start_panel


def main() -> int:
    parser = argparse.ArgumentParser(prog="baymax", description="Vigilancia de la puerta")
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("vigilar", help="vigila la cámara y abre el panel web")
    commands.add_parser("probar-aviso", help="envía un mensaje de prueba a Telegram")
    video = commands.add_parser("video", help="prueba las reglas con un vídeo grabado")
    video.add_argument("archivo")
    video.add_argument("--hora", type=time.fromisoformat, default=time(3), help="ej. 03:00")
    commands.add_parser("hermes", help="muestra cómo conectar el asistente Hermes")
    commands.add_parser("mcp", help="conector para asistentes (lo arranca Hermes, no tú)")
    args = parser.parse_args()
    try:
        return COMMANDS[args.command](cfg.load(args.config), args)
    except (cfg.ConfigError, RuntimeError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def make_guard(config: cfg.Config, people_dir: Path) -> Guard:
    models = ensure_models(Path("modelos"))
    detector = PersonDetector(models / "yolox_tiny.onnx", config.confidence)
    faces = FaceRecognizer(models, people_dir, config.face_similarity)
    print(f"Personas conocidas: {', '.join(faces.names) or 'ninguna'}")
    alerts = Alerts(config.telegram_token, config.telegram_chat, config.speaker_command)
    return Guard(config, detector, faces, alerts)


def cmd_watch(config: cfg.Config, args) -> int:
    if not config.camera_url:
        raise cfg.ConfigError("Falta BAYMAX_CAMARA en .env")
    if not config.panel_password:
        raise cfg.ConfigError("Falta BAYMAX_CLAVE_PANEL en .env")
    if not (config.telegram_token and config.telegram_chat):
        print("OJO: Telegram no está configurado; los avisos solo saldrán en esta pantalla.")
    guard = make_guard(config, config.data_dir / "personas")
    panel = start_panel(guard, config.panel_host, config.panel_port, config.panel_password)
    print(f"Panel: http://localhost:{config.panel_port} (usuario: {USER})")
    camera = LiveCamera(config.camera_url)
    # Al apagar el servicio (SIGTERM) se cierra igual que con Ctrl+C.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        watch_live(guard, camera)
    except KeyboardInterrupt:
        print("\nParando...")
    finally:
        panel.shutdown()
        camera.stop()
        guard.close()
        guard.alerts.close()
    return 0


def cmd_video(config: cfg.Config, args) -> int:
    people_dir = config.data_dir / "personas"
    # Una prueba no debe avisar al móvil, sonar ni ensuciar el historial real.
    config = replace(
        config, telegram_token="", speaker_command=(), data_dir=config.data_dir / "pruebas"
    )
    guard = make_guard(config, people_dir)
    try:
        watch_file(guard, args.archivo, datetime.combine(datetime.now().date(), args.hora))
    finally:
        guard.close()
        guard.alerts.close()
    print(f"Fotos y vídeos en {guard.captures}")
    return 0


def cmd_test_alert(config: cfg.Config, args) -> int:
    if not (config.telegram_token and config.telegram_chat):
        raise cfg.ConfigError("Faltan BAYMAX_TELEGRAM_TOKEN o BAYMAX_TELEGRAM_CHAT en .env")
    alerts = Alerts(config.telegram_token, config.telegram_chat, waits=())
    ok = alerts.send("BAYMAX: prueba correcta, los avisos llegan a este chat.")
    print("Enviado. Mira tu teléfono." if ok else "No se pudo enviar.")
    return 0 if ok else 1


def cmd_mcp(config: cfg.Config, args) -> int:
    try:
        from .connector import build_server
    except ImportError as e:
        raise RuntimeError(f"Falta instalar requirements.txt: {e}") from e
    build_server(config).run()
    return 0


def cmd_hermes(config: cfg.Config, args) -> int:
    root = Path(__file__).resolve().parent.parent
    # sys.executable sin resolver: resolverlo saldría del entorno virtual.
    parts = ["hermes", "mcp", "add", "baymax", "--env", f"PYTHONPATH={root}",
             "--command", sys.executable, "--args", "-m", "baymax",
             "--config", str(args.config.resolve()), "mcp"]
    print("Con Hermes ya instalado, ejecuta esto una sola vez:\n")
    if sys.platform == "win32":
        print("& " + " ".join(f"'{p}'" if " " in p or "=" in p else p for p in parts))
    else:
        print(shlex.join(parts))
    print("\nLuego pregúntale: ¿quién estuvo anoche en la puerta?")
    return 0


COMMANDS = {
    "vigilar": cmd_watch,
    "video": cmd_video,
    "probar-aviso": cmd_test_alert,
    "hermes": cmd_hermes,
    "mcp": cmd_mcp,
}

if __name__ == "__main__":
    sys.exit(main())
