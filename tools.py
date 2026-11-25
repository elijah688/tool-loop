"""The engine side: plain functions the agent can call. Donna talks, the engine decides."""

import datetime as dt
from pathlib import Path

from google.genai import types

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
    volume = weekly_volume(_sessions()).get(key, {})
    # The engine adds it up, so the model never has to: Donna talks, the engine decides.
    return {"week": key, "volume_kg": volume, "total_kg": sum(volume.values())}


# --- tool schemas: what Gemini sees ---------------------------------------

PERSONAL_RECORD = types.FunctionDeclaration(
    name="get_personal_record",
    description="Best set ever for one exercise, by estimated one-rep max.",
    parameters_json_schema={
        "type": "object",
        "properties": {"exercise": {"type": "string", "description": "e.g. squat, bench"}},
        "required": ["exercise"],
    },
)

WEEKLY_VOLUME = types.FunctionDeclaration(
    name="get_weekly_volume",
    description="Total kg lifted per exercise in the week (Mon to Sun) that contains a date.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "date": {"type": "string", "description": "Any day of the week, YYYY-MM-DD"}
        },
        "required": ["date"],
    },
)

TOOL_SCHEMAS = [PERSONAL_RECORD, WEEKLY_VOLUME]

# name (what Gemini asks for) -> the Python function you run
TOOLS = {
    "get_personal_record": get_personal_record,
    "get_weekly_volume": get_weekly_volume,
}
