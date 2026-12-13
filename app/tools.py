"""Tools that Claude can call.

check_availability is a stub: it invents free slots instead of reading a real calendar.
It follows the clinic's real rules (opening hours, holiday closure, which dentist does
which procedure on which day), and the same question always returns the same slots.
Later it can call the DentistClinic Web API instead.
"""
import random
from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from app.config import CLINIC_TIMEZONE

# procedure -> (duration in minutes, who performs it)  -- matches 03 and 04 in clinic_docs
PROCEDURES: dict[str, tuple[int, list[str]]] = {
    "check-up": (30, ["Dr. Ana Horvat", "Dr. Olena Shevchenko"]),
    "child check-up": (20, ["Dr. Ana Horvat"]),
    "filling": (45, ["Dr. Ana Horvat", "Dr. Olena Shevchenko"]),
    "root canal": (90, ["Dr. Olena Shevchenko"]),
    "crown": (60, ["Dr. Olena Shevchenko"]),
    "extraction": (30, ["Dr. Marko Kovačević"]),
    "wisdom tooth removal": (60, ["Dr. Marko Kovačević"]),
    "implant": (60, ["Dr. Marko Kovačević"]),
    "scaling and polishing": (45, ["Ivana Babić"]),
    "whitening": (90, ["Ivana Babić"]),
    "night guard": (30, ["Dr. Ana Horvat", "Dr. Olena Shevchenko"]),
}

# Working days per person. date.weekday(): Monday=0 ... Sunday=6
WORKDAYS: dict[str, set[int]] = {
    "Dr. Ana Horvat": {0, 2, 4},
    "Dr. Marko Kovačević": {1, 3, 5},
    "Dr. Olena Shevchenko": {0, 1, 2, 3},
    "Ivana Babić": {1, 3, 4, 5},
}

SLOT_STEP_MINUTES = 60    # a possible start time every hour
FREE_SLOT_CHANCE = 0.3    # in the stub, about 30% of possible slots are free
MAX_SLOTS_RETURNED = 6


def today_in_clinic() -> date:
    return datetime.now(ZoneInfo(CLINIC_TIMEZONE)).date()


def opening_hours(day: date) -> tuple[time, time] | None:
    if (day.month == 12 and day.day >= 24) or (day.month == 1 and day.day == 1):
        return None  # holiday closure 24 Dec - 1 Jan
    if day.weekday() == 6:
        return None  # Sunday
    if day.weekday() == 5:
        return time(8, 0), time(13, 0)  # Saturday
    return time(8, 0), time(20, 0)


def check_availability(date_str: str, procedure: str) -> dict[str, Any]:
    try:
        day = date.fromisoformat(date_str)
    except ValueError:
        return {"error": f"Invalid date '{date_str}'. Use the format YYYY-MM-DD."}

    if procedure not in PROCEDURES:
        return {"error": f"Unknown procedure '{procedure}'.", "known_procedures": list(PROCEDURES)}

    if day < today_in_clinic():
        return {"error": f"{date_str} is in the past."}

    hours = opening_hours(day)
    if hours is None:
        return {"date": date_str, "procedure": procedure, "clinic_open": False, "slots": []}

    duration, staff = PROCEDURES[procedure]
    rng = random.Random(f"{date_str}|{procedure}")  # fixed seed: same question -> same slots

    slots = []
    for person in staff:
        if day.weekday() not in WORKDAYS[person]:
            continue
        start = datetime.combine(day, hours[0])
        close = datetime.combine(day, hours[1])
        while start + timedelta(minutes=duration) <= close:
            if rng.random() < FREE_SLOT_CHANCE:
                slots.append({"time": start.strftime("%H:%M"), "with": person})
            start += timedelta(minutes=SLOT_STEP_MINUTES)

    slots.sort(key=lambda s: s["time"])
    return {
        "date": date_str,
        "weekday": day.strftime("%A"),
        "procedure": procedure,
        "clinic_open": True,
        "duration_minutes": duration,
        "slots": slots[:MAX_SLOTS_RETURNED],
    }


TOOLS = [
    {
        "name": "check_availability",
        "description": (
            "Returns free appointment slots at Lipa Dental Studio for one procedure on one date. "
            "Use it whenever the patient asks when they can come, whether a time is free, or "
            "about availability. Call it once per date; for several dates, call it several times. "
            "It only shows free slots; it cannot book."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "The date in YYYY-MM-DD format (clinic local time).",
                },
                "procedure": {
                    "type": "string",
                    "enum": list(PROCEDURES),
                    "description": "The treatment the patient wants, mapped to one of these values.",
                },
            },
            "required": ["date", "procedure"],
        },
    }
]


def run_tool(name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a tool call from Claude to the matching Python function."""
    if name == "check_availability":
        return check_availability(tool_input.get("date", ""), tool_input.get("procedure", ""))
    return {"error": f"Unknown tool '{name}'."}
