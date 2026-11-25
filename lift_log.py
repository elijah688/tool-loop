"""Lift log engine: parse a training log, then work out PRs and weekly volume."""

import datetime as dt
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LiftSet:
    weight: float
    reps: int


@dataclass(frozen=True, slots=True)
class Session:
    date: dt.date
    exercise: str
    sets: tuple[LiftSet, ...]


@dataclass(frozen=True, slots=True)
class PR:
    date: dt.date
    weight: float
    reps: int
    e1rm: float


# --- parsing ---------------------------------------------------------------


def parse_log(text: str) -> list[Session]:
    sessions = []
    for n, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            sessions.append(_parse_line(line))
        except ValueError as e:
            raise ValueError(f"line {n}: {e}") from e
    return sessions


def _parse_line(line: str) -> Session:
    fields = [f.strip() for f in line.split(",")]
    if len(fields) < 3 or not fields[1]:
        raise ValueError("need a date, an exercise and at least one set")
    date_s, exercise, *sets = fields
    return Session(
        dt.date.fromisoformat(date_s),
        exercise.lower(),
        tuple(_parse_set(s) for s in sets),
    )


def _parse_set(raw: str) -> LiftSet:
    weight_s, sep, reps_s = raw.partition("x")
    if not sep:
        raise ValueError(f"bad set {raw!r}")
    weight, reps = float(weight_s), int(reps_s)
    if weight <= 0 or reps < 1:
        raise ValueError(f"bad set {raw!r}")
    return LiftSet(weight, reps)


# --- the engine ------------------------------------------------------------


def e1rm(weight: float, reps: int) -> float:
    """Epley estimate. A single rep is its own max."""
    return weight if reps == 1 else weight * (1 + reps / 30)


def personal_records(sessions: Iterable[Session]) -> dict[str, PR]:
    best: dict[str, PR] = {}
    for session in sorted(sessions, key=lambda s: s.date):
        for s in session.sets:
            score = e1rm(s.weight, s.reps)
            current = best.get(session.exercise)
            if current is None or score > current.e1rm:
                best[session.exercise] = PR(session.date, s.weight, s.reps, score)
    return best


def weekly_volume(sessions: Iterable[Session]) -> dict[str, dict[str, float]]:
    weeks: defaultdict[str, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))
    for session in sessions:
        year, week, _ = session.date.isocalendar()
        volume = sum(s.weight * s.reps for s in session.sets)
        weeks[f"{year}-W{week:02d}"][session.exercise] += volume
    return {key: dict(totals) for key, totals in sorted(weeks.items())}
