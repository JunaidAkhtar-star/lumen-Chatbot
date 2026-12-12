"""Helpers for answering requests about the machine's current local time."""

from __future__ import annotations

import re
from datetime import datetime

_CURRENT_TIME_QUERY = re.compile(
    r"\b(?:"
    r"what(?:'s| is)\s+(?:the\s+)?(?:(?:current|local)\s+)?(?:time|date|day)\b"
    r"|what\s+(?:time|date)\s+is\s+it\b"
    r"|what\s+day\s+is\s+(?:it|today)\b"
    r"|(?:current|local)\s+(?:time|date)\b"
    r"|(?:time|date)\s+(?:right\s+)?now\b"
    r"|today'?s\s+date\b"
    r")",
    re.IGNORECASE,
)
_LOCATION_QUERY = re.compile(r"\b(?:in|for)\s+[a-z][a-z -]*\b", re.IGNORECASE)


def is_current_time_query(prompt: str) -> bool:
    """Return whether a prompt asks for the local clock rather than another timezone."""
    return bool(_CURRENT_TIME_QUERY.search(prompt) and not _LOCATION_QUERY.search(prompt))


def current_datetime_answer(now: datetime | None = None) -> str:
    """Format the local system clock with an explicit timezone and UTC offset."""
    current = now or datetime.now().astimezone()
    if current.tzinfo is None:
        current = current.astimezone()
    offset = current.strftime("%z")
    if len(offset) == 5:
        offset = f"{offset[:3]}:{offset[3:]}"
    timezone = current.tzname() or "local time"
    return (
        f"Current local date and time: "
        f"{current.strftime('%A, %B %d, %Y at %I:%M:%S %p')} "
        f"{timezone} (UTC{offset})."
    )


def current_datetime_instruction() -> str:
    return (
        f"\nThe machine's current local date and time is {current_datetime_answer()} "
        "When asked for the current date or time, use this exact value and name its "
        "timezone. Do not guess it from model knowledge or web search."
    )
