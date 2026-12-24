"""Sigue a cada persona, cuenta sus segundos en la zona y ve si entra o sale."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

from .config import Rule
from .detector import Person
from .zones import Point, Zones

MIN_SIGHTINGS = 3  # menos veces vista = casi seguro un error del detector
NAME_VOTES = 2  # veces que debe coincidir el rostro para dar un nombre


@dataclass
class Track:
    id: int
    started: datetime
    box: Person
    start_point: Point
    point: Point
    t_last: float
    ended: datetime
    sightings: int = 1
    zone_since: float | None = None
    zone_last: float = 0
    zone_total: float = 0  # permanencia más larga en la zona
    votes: Counter = field(default_factory=Counter)
    fired: list[str] = field(default_factory=list)

    @property
    def zone_seconds(self) -> float:
        """Segundos que lleva ahora en la zona (0 si no está)."""
        return 0 if self.zone_since is None else self.zone_last - self.zone_since

    @property
    def name(self) -> str | None:
        best = self.votes.most_common(1)
        return best[0][0] if best and best[0][1] >= NAME_VOTES else None

    def direction(self, zones: Zones) -> str:
        """Quien aparece en la puerta y se aleja, sale; quien desaparece en ella, entra."""
        began, finished = zones.in_door(self.start_point), zones.in_door(self.point)
        if began and not finished:
            return "salida"
        if finished and not began:
            return "entrada"
        return "paso"


class Tracker:
    def __init__(self, zones: Zones, rules: tuple[Rule, ...], grace_seconds: float):
        self.zones = zones
        self.rules = rules
        self.grace = grace_seconds
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, t: float, now: datetime, people: list[Person], shape) -> list[Track]:
        """Actualiza el seguimiento y devuelve las personas que ya se fueron.

        `t` es un reloj que nunca retrocede; `now` es la hora local.
        """
        closed = [k for k in self.tracks if t - k.t_last > self.grace]
        self.tracks = [k for k in self.tracks if t - k.t_last <= self.grace]
        height, width = shape[:2]

        pairs = sorted(
            (
                (closeness, i, j)
                for i, track in enumerate(self.tracks)
                for j, person in enumerate(people)
                if (closeness := _closeness(track.box, person)) is not None
            ),
            reverse=True,
        )
        used_tracks, used_people = set(), set()
        for _, i, j in pairs:
            if i in used_tracks or j in used_people:
                continue
            used_tracks.add(i)
            used_people.add(j)
            track = self.tracks[i]
            track.box, track.t_last, track.ended = people[j], t, now
            track.point = _relative(people[j], width, height)
            track.sightings += 1
            self._count_zone(track, t)
        for j, person in enumerate(people):
            if j not in used_people:
                point = _relative(person, width, height)
                track = Track(self._next_id, now, person, point, point, t, now)
                self._next_id += 1
                self._count_zone(track, t)
                self.tracks.append(track)
        return [k for k in closed if k.sightings >= MIN_SIGHTINGS]

    def _count_zone(self, track: Track, t: float) -> None:
        if self.zones.in_watch(track.point):
            if track.zone_since is None:
                track.zone_since = t
            track.zone_last = t
            track.zone_total = max(track.zone_total, track.zone_seconds)
        elif track.zone_since is not None and t - track.zone_last > self.grace:
            track.zone_since = None

    def visible(self, t: float) -> list[Track]:
        return [k for k in self.tracks if k.t_last == t]

    def alarms(self, t: float, now: datetime) -> list[tuple[Track, Rule]]:
        """Se llama después de mirar los rostros, para saber quién es conocido."""
        found = []
        for track in self.visible(t):
            if track.zone_since is None or track.sightings < MIN_SIGHTINGS:
                continue
            for rule in self.rules:
                if (
                    rule.name not in track.fired
                    and rule.active_at(now.time())
                    and track.zone_seconds >= rule.seconds
                    and not (rule.only_unknown and track.name)
                ):
                    track.fired.append(rule.name)
                    found.append((track, rule))
        return found

    def close(self) -> list[Track]:
        closed, self.tracks = self.tracks, []
        return [k for k in closed if k.sightings >= MIN_SIGHTINGS]


def _relative(person: Person, width: int, height: int) -> Point:
    x, y = person.center
    return min(max(x / width, 0.0), 1.0), min(max(y / height, 0.0), 1.0)


def _closeness(a: Person, b: Person) -> float | None:
    """Cuánto encajan dos rectángulos, o None si no pueden ser la misma persona."""
    left, top = max(a.x, b.x), max(a.y, b.y)
    right, bottom = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    common = max(0, right - left) * max(0, bottom - top)
    overlap = common / max(1, a.w * a.h + b.w * b.h - common)
    (ax, ay), (bx, by) = a.center, b.center
    # Distancia medida en alturas de persona: vale de cerca y de lejos.
    distance = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 / max(1, a.h, b.h)
    return overlap - distance if distance < 0.6 else None
