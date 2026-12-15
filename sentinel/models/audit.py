"""Human-authorization audit trail.

Every recommendation the system makes is just that — a recommendation. A
technician approves or defers it, and every decision lands in an append-only
JSONL log with actor, timestamp, and context. Nothing executes silently.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "audit_log.jsonl"


def record(
    actor: str,
    action: str,
    work_order_id: str,
    serial: str,
    details: str = "",
    when: datetime | None = None,
) -> dict:
    entry = {
        "timestamp": (when or datetime.now()).isoformat(timespec="seconds"),
        "actor": actor,
        "action": action,  # approved | deferred | completed | note
        "work_order": work_order_id,
        "serial": serial,
        "details": details,
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def load_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    return [json.loads(line) for line in LOG_PATH.open() if line.strip()]


def latest_decisions() -> dict[str, dict]:
    """Most recent decision per work-order id."""
    decisions: dict[str, dict] = {}
    for entry in load_log():
        decisions[entry["work_order"]] = entry
    return decisions
