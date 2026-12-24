import asyncio
import base64
import io
import json
import shutil
import sqlite3
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import datetime, time, timedelta
from pathlib import Path

import numpy as np
import pytest
from mcp.client import Client

from baymax import alerts as alerts_module
from baymax import config as cfg
from baymax import storage
from baymax.alerts import Alerts, telegram_request
from baymax.config import Rule
from baymax.connector import build_server
from baymax.detector import Person
from baymax.faces import FaceRecognizer
from baymax.guard import Guard
from baymax.motion import MotionDetector
from baymax.panel import start_panel
from baymax.storage import statistics
from baymax.tracker import Tracker
from baymax.zones import Zones

ROOT = Path(__file__).parent.parent
NIGHT = Rule("noche", time(1), time(5), 60)
THREE_AM = datetime(2026, 1, 1, 3)
SHAPE = (100, 200, 3)


def at(x, y=50):
    """Persona de 20x40 con el centro en (x, y)."""
    return Person(x - 10, y - 20, 20, 40, 0.9)


def run(tracker, seen, start=THREE_AM):
    """seen: pares (segundo, personas). Devuelve [(segundo, id, regla)], [cerrados]."""
    fired, closed = [], []
    for t, people in seen:
        now = start + timedelta(seconds=t)
        closed += tracker.update(t, now, people, SHAPE)
        fired += [(t, track.id, rule.name) for track, rule in tracker.alarms(t, now)]
    return fired, closed


@pytest.fixture
def zones(tmp_path):
    zones = Zones(tmp_path / "zonas.json")
    # Mitad izquierda vigilada; la puerta, en el borde izquierdo.
    zones.save([(0, 0), (0.5, 0), (0.5, 1), (0, 1)], [(0, 0), (0.2, 0), (0.2, 1), (0, 1)])
    return zones


@pytest.fixture
def tracker(zones):
    return Tracker(zones, (NIGHT,), 8)


def test_fires_once_when_someone_stays(tracker):
    assert run(tracker, [(t, [at(60)]) for t in range(200)])[0] == [(60, 1, "noche")]


def test_neighbour_outside_zone_never_fires(tracker):
    assert run(tracker, [(t, [at(150)]) for t in range(200)])[0] == []


def test_each_person_has_their_own_counter(tracker):
    seen = [(t, [at(60)] + ([at(90)] if t >= 30 else [])) for t in range(120)]
    assert run(tracker, seen)[0] == [(60, 1, "noche"), (90, 2, "noche")]


def test_counter_starts_on_entering_zone_not_on_first_sight(tracker):
    seen = [(t, [at(110 if t < 50 else 95)]) for t in range(130)]
    assert run(tracker, seen)[0] == [(110, 1, "noche")]


def test_short_gap_keeps_counting_and_long_gap_restarts(zones):
    short = [(t, [] if 30 <= t < 35 else [at(60)]) for t in range(70)]
    assert run(Tracker(zones, (NIGHT,), 8), short)[0] == [(60, 1, "noche")]
    long = [(t, [] if 30 <= t < 45 else [at(60)]) for t in range(100)]
    assert run(Tracker(zones, (NIGHT,), 8), long)[0] == []


def test_camera_outage_does_not_count_as_presence(tracker):
    seen = [(t, [at(60)]) for t in (0, 1, 2, 600, 601, 602)]
    fired, closed = run(tracker, seen)
    assert fired == [] and len(closed) == 1


def test_day_does_not_fire_but_crossing_into_night_does(zones):
    seen = [(t, [at(60)]) for t in range(200)]
    assert run(Tracker(zones, (NIGHT,), 8), seen, datetime(2026, 1, 1, 15))[0] == []
    late = run(Tracker(zones, (NIGHT,), 8), seen, datetime(2026, 1, 1, 0, 58))
    assert late[0] == [(120, 1, "noche")]


def test_only_unknown_rule_ignores_family(zones):
    rule = Rule("x", time(1), time(5), 10, only_unknown=True)
    tracker = Tracker(zones, (rule,), 8)
    run(tracker, [(t, [at(60)]) for t in range(5)])
    tracker.tracks[0].votes["Ana"] = 2
    assert run(tracker, [(t, [at(60)]) for t in range(5, 60)])[0] == []


def test_entry_exit_and_pass(zones):
    def direction(xs):
        tracker = Tracker(zones, (), 8)
        run(tracker, [(i, [at(x)]) for i, x in enumerate(xs)])
        (track,) = tracker.close()
        return track.direction(zones)

    path = list(range(180, 10, -10))
    assert direction(path) == "entrada"
    assert direction(path[::-1]) == "salida"
    assert direction(path[:8]) == "paso"


def test_flicker_is_not_a_person(tracker):
    seen = [(0, [at(60)]), (1, [at(60)])] + [(t, []) for t in range(2, 20)]
    assert run(tracker, seen)[1] == []


def test_motion_detects_change_and_ignores_still_image():
    motion, still = MotionDetector(0.002), np.full((180, 320, 3), 90, np.uint8)
    motion.moved(still)
    assert not motion.moved(still)
    person = still.copy()
    person[60:120, 100:125] = 220
    assert motion.moved(person)


def test_zones_reject_bad_polygons_and_persist(zones, tmp_path):
    for bad in ([], [(0, 0), (1, 1)], [(0, 0), (2, 0), (1, 1)]):
        with pytest.raises(ValueError):
            zones.save(bad, [])
    assert Zones(tmp_path / "zonas.json").watch == zones.watch


def test_rule_window_across_midnight():
    rule = Rule("x", time(23), time(5), 1)
    assert rule.active_at(time(23, 30)) and rule.active_at(time(2))
    assert not rule.active_at(time(5)) and not rule.active_at(time(12))


@pytest.fixture
def config(tmp_path, monkeypatch):
    for key in ("BAYMAX_CAMARA", "BAYMAX_TELEGRAM_TOKEN", "BAYMAX_TELEGRAM_CHAT",
                "BAYMAX_CLAVE_PANEL"):
        monkeypatch.setenv(key, "")
    shutil.copy(ROOT / "config.ejemplo.toml", tmp_path / "config.toml")
    return cfg.load(tmp_path / "config.toml")


def test_example_config_covers_whole_day(config):
    for hour in range(24):
        assert any(r.active_at(time(hour)) for r in config.rules)


@pytest.mark.parametrize(
    "old,new", [("fps = 3", "fps = 0"), ("confianza = 0.45", "confianza = 45"),
                ('desde = "00:00"', 'desde = "25:00"'), ("[camara]", "[otra]")],
)
def test_bad_config_is_rejected(config, tmp_path, old, new):
    path = tmp_path / "config.toml"
    path.write_text(path.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
    with pytest.raises(cfg.ConfigError):
        cfg.load(path)


class FakeDetector:
    def detect(self, frame):
        return [Person(10, 10, 20, 50, 0.9)]


class FakeFaces:
    def identify(self, frame, person):
        return None


class FakeAlerts:
    def __init__(self):
        self.sent, self.spoken = [], 0

    def notify(self, text, photo=None):
        self.sent.append((text, photo))

    def speak(self):
        self.spoken += 1


def test_guard_escalates_and_saves_evidence(config):
    alerts = FakeAlerts()
    guard = Guard(config, FakeDetector(), FakeFaces(), alerts)
    frame = np.zeros((120, 160, 3), np.uint8)
    for i in range(200 * 3):
        guard.process(frame, i / 3, THREE_AM + timedelta(seconds=i / 3))
    guard.close()
    assert [t.split("\n")[0] for t, _ in alerts.sent] == [r.name for r in config.rules[:2]]
    assert all(photo.startswith(b"\xff\xd8") for _, photo in alerts.sent)
    assert alerts.spoken == 1
    captures = config.data_dir / "capturas"
    assert len(list(captures.glob("*.jpg"))) == 2
    assert all(p.stat().st_size > 1000 for p in captures.glob("*.mp4"))


def test_panel_needs_password_and_serves_statistics(config):
    guard = Guard(config, FakeDetector(), FakeFaces(), FakeAlerts())
    frame, now = np.zeros((120, 160, 3), np.uint8), datetime.now()
    for i in range(10):
        guard.process(frame, i, now)
    server = start_panel(guard, "127.0.0.1", 0, "secreta")
    base = f"http://127.0.0.1:{server.server_port}"

    def call(path, password="secreta", data=None, kind="application/json"):
        token = base64.b64encode(f"baymax:{password}".encode()).decode()
        headers = {"Authorization": f"Basic {token}", "Content-Type": kind}
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, data, headers)) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, b""

    try:
        for path in ("/", "/video", "/api/estado", "/api/estadisticas"):
            assert call(path, "mala")[0] == 401
        assert json.loads(call("/api/estadisticas?dias=1")[1])["personas"] == []
        guard.close()
        stats = json.loads(call("/api/estadisticas?dias=1")[1])
        assert stats["personas"][0]["nombre"] == "Desconocido"
        assert stats["horas"][now.hour]["paso"] == 1
        good = json.dumps({"zona": [[0, 0], [1, 0], [1, 1]], "puerta": []}).encode()
        assert call("/api/zonas", data=good, kind="text/plain")[0] == 404
        assert call("/api/zonas", data=b'{"zona": [], "puerta": []}')[0] == 400
        assert call("/api/zonas", data=good)[0] == 200
        assert guard.zones.watch == [[0, 0], [1, 0], [1, 1]]
    finally:
        server.shutdown()


def test_statistics_filter_by_person_and_date(config, zones):
    guard = Guard(config, FakeDetector(), FakeFaces(), FakeAlerts())
    tracker = Tracker(zones, (), 8)
    run(tracker, [(i, [at(x)]) for i, x in enumerate(range(180, 10, -10))])
    (track,) = tracker.close()
    track.votes["Ana"] = 2
    guard.history.add(track, "entrada")
    guard.close()
    path = config.data_dir / "historial.db"
    assert statistics(path, THREE_AM, "Ana")["horas"][3]["entrada"] == 1
    assert statistics(path, THREE_AM, "Desconocido")["horas"][3]["entrada"] == 0
    assert statistics(path, THREE_AM + timedelta(days=1))["nombres"] == []


def test_telegram_photo_request_is_valid_multipart():
    from email.parser import BytesParser

    request = telegram_request("TOKEN", "42", "¡Ojo!", b"\xff\xd8foto")
    header = f"Content-Type: {request.get_header('Content-type')}\r\n\r\n".encode()
    parts = BytesParser().parsebytes(header + request.data).get_payload()
    assert [p.get_payload(decode=True) for p in parts] == [b"42", "¡Ojo!".encode(), b"\xff\xd8foto"]


def test_telegram_retries_network_errors_but_not_bad_token(monkeypatch):
    calls = []

    def fail_then_work(request, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.URLError("sin red")
        return io.BytesIO(b"{}")

    monkeypatch.setattr(alerts_module.urllib.request, "urlopen", fail_then_work)
    assert Alerts("t", "1", waits=(0, 0)).send("hola")
    assert len(calls) == 3

    def unauthorized(request, timeout):
        calls.append(1)
        raise urllib.error.HTTPError("", 401, "", {}, None)

    calls.clear()
    monkeypatch.setattr(alerts_module.urllib.request, "urlopen", unauthorized)
    assert not Alerts("t", "1", waits=(0, 0)).send("hola")
    assert len(calls) == 1


def test_face_crop_includes_whole_head_when_person_is_close():
    faces = FaceRecognizer.__new__(FaceRecognizer)
    faces.known, seen = [("Ana", None)], []
    faces._encode = lambda image: seen.append(image.shape)
    frame = np.zeros((500, 500, 3), np.uint8)
    faces.identify(frame, Person(50, 50, 340, 400, 0.9))  # busto
    faces.identify(frame, Person(50, 50, 100, 400, 0.9))  # cuerpo entero
    assert [shape[0] for shape in seen] == [400, 200]


def ask(config, tool, **arguments):
    """Llama al conector como lo haría Hermes, con el protocolo real."""

    async def call():
        async with Client(build_server(config)) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(call())


def test_connector_answers_who_was_there_last_night(config, zones):
    guard = Guard(config, FakeDetector(), FakeFaces(), FakeAlerts())
    frame = np.zeros((120, 160, 3), np.uint8)
    for i in range(200):
        guard.process(frame, i, THREE_AM + timedelta(seconds=i))
    guard.close()
    night = {"desde": "2025-12-31T22:00:00", "hasta": "2026-01-01T07:00:00"}

    rows = json.loads(ask(config, "visitas", solo_avisos=True, **night).content[0].text)["visitas"]
    assert [(r["persona"], r["inicio"]) for r in rows] == [("Desconocido", "2026-01-01T03:00:00")]
    assert json.loads(ask(config, "resumen", **night).content[0].text)["visitas_con_aviso"] == 1
    photos = ask(config, "fotos_de_avisos", **night).content
    assert [c.type for c in photos] == ["text", "text", "image", "text", "image"]

    day = {"desde": "2026-01-01T08:00:00", "hasta": "2026-01-01T20:00:00"}
    assert json.loads(ask(config, "visitas", **day).content[0].text)["visitas"] == []
    assert [c.type for c in ask(config, "fotos_de_avisos", **day).content] == ["text"]


def test_connector_reports_problems_instead_of_empty_answers(config):
    assert ask(config, "visitas").is_error  # sin historial todavía
    config = replace(config, panel_port=1)
    assert ask(config, "estado_actual").is_error
    Guard(config, FakeDetector(), FakeFaces(), FakeAlerts()).close()
    bad = ask(config, "visitas", desde="ayer")
    assert bad.is_error and "2026-01-31T03:00:00" in bad.content[0].text


def test_history_is_opened_read_only(config):
    Guard(config, FakeDetector(), FakeFaces(), FakeAlerts()).close()
    with storage._read(config.data_dir / "historial.db") as db:
        with pytest.raises(sqlite3.OperationalError):
            db.execute("DELETE FROM visitas")
