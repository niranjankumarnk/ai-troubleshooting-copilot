"""Fleet-priority engine: rank devices for maintenance attention.

Priority blends four factors (each 0..1), weighted:
  - failure probability   0.40  (risk score / 100)
  - clinical criticality  0.25  (department weight: ICU/OR/ED/NICU highest)
  - patient demand        0.20  (device utilization hours / 24)
  - backup scarcity       0.15  (1 - available healthy same-type units in the
                                 same department / that department's total)

A failing monitor in a 22h/day ICU with no healthy spare outranks the same
risk score on a lightly-used radiology unit with three backups.
"""

from __future__ import annotations

CRITICALITY = {
    "ICU": 1.0, "NICU": 1.0, "OR": 0.95, "ED": 0.9,
    "Telemetry": 0.6, "Med-Surg": 0.5, "Radiology": 0.4,
}

WEIGHTS = {"failure": 0.40, "criticality": 0.25, "demand": 0.20, "backup": 0.15}

HEALTHY_RISK = 40  # below this, a same-type unit counts as an available backup


def backup_scarcity(device: dict, fleet_rows: list[dict]) -> tuple[float, int]:
    """Return (scarcity 0..1, healthy backup count) for the device's
    type within its department."""
    peers = [
        r
        for r in fleet_rows
        if r["device_type"] == device["device_type"]
        and r["department"] == device["department"]
        and r["serial"] != device["serial"]
    ]
    healthy = sum(1 for p in peers if p["risk"] < HEALTHY_RISK)
    if not peers:
        return 1.0, 0  # sole unit of its kind in the department
    return 1.0 - healthy / len(peers), healthy


def prioritize(fleet_rows: list[dict]) -> list[dict]:
    """Annotate each row with priority (0-100) and its factor breakdown;
    return rows sorted by priority, highest first."""
    out = []
    for r in fleet_rows:
        scarcity, backups = backup_scarcity(r, fleet_rows)
        factors = {
            "failure": r["risk"] / 100,
            "criticality": CRITICALITY.get(r["department"], 0.5),
            "demand": min(r.get("utilization_hours_per_day", 12) / 24, 1.0),
            "backup": scarcity,
        }
        score = 100 * sum(WEIGHTS[k] * v for k, v in factors.items())
        out.append(
            {
                **r,
                "priority": round(score),
                "priority_factors": {k: round(v, 2) for k, v in factors.items()},
                "healthy_backups": backups,
            }
        )
    out.sort(key=lambda r: r["priority"], reverse=True)
    return out


def priority_tier(score: int, risk: int) -> str:
    """Work-order tier. Risk gates the tier so a healthy-but-critical device
    can't outrank an actually-failing one."""
    if risk >= HEALTHY_RISK and score >= 70:
        return "P1 — immediate"
    if risk >= HEALTHY_RISK and score >= 50:
        return "P2 — this shift"
    if risk >= HEALTHY_RISK:
        return "P3 — within 72h"
    return "routine"
