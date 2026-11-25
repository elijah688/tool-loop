"""The engine side: plain functions the agent can call. Donna talks, the engine decides."""

import datetime as dt
from pathlib import Path

from lift_log import parse_log, personal_records, weekly_volume

LOG_FILE = Path(__file__).parent / "data" / "lifts.log"


def _sessions():
    return parse_log(LOG_FILE.read_text())


def get_personal_record(exercise: str) -> dict:
    """Best set ever for one exercise, by estimated one-rep max."""
    name = exercise.strip().lower()
    pr = personal_records(_sessions()).get(name)
    if pr is None:
        return {"error": f"no lifts logged for {exercise!r}"}
    return {
        "exercise": name,
        "date": pr.date.isoformat(),
        "weight_kg": pr.weight,
        "reps": pr.reps,
        "e1rm_kg": round(pr.e1rm, 1),
    }


def get_weekly_volume(date: str) -> dict:
    """Total kg lifted per exercise in the ISO week (Mon to Sun) that contains `date`.

    Raises ValueError on a date that isn't YYYY-MM-DD.
    """
    year, week, _ = dt.date.fromisoformat(date).isocalendar()
    key = f"{year}-W{week:02d}"
    return {"week": key, "volume_kg": weekly_volume(_sessions()).get(key, {})}
