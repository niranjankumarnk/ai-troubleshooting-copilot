"""Auto-generated work orders: close the predict -> dispatch -> fix loop.

For every device at or above the risk threshold, emit a work order carrying:
  - predicted failure mode (from the dominant fault-signature alarm code)
  - the device family's real-world weak points (FDA MAUDE distribution)
  - predicted failure ETA (trend forecaster; only shown for flagged devices)
  - priority derived from risk x department criticality
  - a suggested copilot question to start troubleshooting from
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent

RISK_THRESHOLD = 40

# signature alarm code range -> (failure mode label, MAUDE problem category)
FAILURE_MODES = {
    range(901, 904): ("Alarm system fault", "Device Alarm System"),
    range(910, 912): ("Battery degradation", "Battery Problem"),
    range(920, 922): ("Display fault", "Display or Visual Feedback Problem"),
    range(930, 933): ("Power supply fault", "Failure to Power Up"),
}

from priority import priority_tier  # noqa: E402

COPILOT_PROMPTS = {
    "Alarm system fault": "The device's audible alarms are intermittent or missing. What should I inspect?",
    "Battery degradation": "The device shows battery faults and short runtimes. How do I test and replace the battery?",
    "Display fault": "The display is flickering or blank. What are the diagnostic steps?",
    "Power supply fault": "The device intermittently fails to power up. How do I isolate the power fault?",
    "General degradation": "The device is alarming far more than usual. What preventive checks does the manual recommend?",
}


def classify_failure_mode(top_sig_code: int | None) -> tuple[str, str | None]:
    if top_sig_code is not None:
        for code_range, (label, maude_cat) in FAILURE_MODES.items():
            if top_sig_code in code_range:
                return label, maude_cat
    return "General degradation", None


def load_maude_stats() -> dict:
    path = APP_DIR / "data" / "maude_stats.json"
    return json.loads(path.read_text()) if path.exists() else {}


COPILOT_PROMPTS_V2 = {
    "Battery degradation": "Battery capacity is dropping fast and runtimes are short. How do I test and replace the battery?",
    "Cooling / overheating": "The device is running hot. How do I service the cooling system?",
    "Calibration / sensor drift": "Measurements are drifting out of calibration. What is the recalibration procedure?",
    "Network / communication fault": "The device keeps dropping its network connection. What should I check?",
    "Power / general degradation": "The device is degrading and may fail to power up. How do I isolate the fault?",
}


def generate_work_orders_v2(
    prioritized_rows: list[dict], now: datetime, threshold: int = RISK_THRESHOLD
) -> list[dict]:
    """v2: rows carry model risk (P(fail<=48h)*100) and a signal-derived
    suspected_mode/maude_category (from risk_v2.suspected_mode)."""
    maude = load_maude_stats()
    orders = []
    eligible = [r for r in prioritized_rows if r["risk"] >= threshold]
    for i, row in enumerate(eligible):
        family_stats = maude.get(row.get("manual_family", ""), {})
        mode = row.get("suspected_mode", "Power / general degradation")
        orders.append(
            {
                "id": f"WO-{now:%Y%m%d}-{i + 1:03d}",
                "created": now.isoformat(timespec="minutes"),
                "serial": row["device_id"],
                "device_type": row["device_type"],
                "department": row["department"],
                "location": row.get("location", ""),
                "risk": row["risk"],
                "p_fail_48h": row.get("p_fail_48h"),
                "priority_score": row["priority"],
                "priority_factors": row.get("priority_factors", {}),
                "healthy_backups": row.get("healthy_backups", 0),
                "priority": priority_tier(row["priority"], row["risk"]),
                "failure_mode": mode,
                "maude_category": row.get("maude_category"),
                "known_weak_points": family_stats.get("problems", [])[:3],
                "maude_report_count": family_stats.get("total", 0),
                "copilot_prompt": COPILOT_PROMPTS_V2.get(
                    mode, COPILOT_PROMPTS_V2["Power / general degradation"]
                ),
            }
        )
    return orders


def generate_work_orders(
    prioritized_rows: list[dict],
    etas: dict[str, float | None],
    now: datetime,
    threshold: int = RISK_THRESHOLD,
) -> list[dict]:
    """prioritized_rows: output of priority.prioritize (carries priority
    score + factor breakdown per device)."""
    maude = load_maude_stats()
    orders = []
    eligible = [r for r in prioritized_rows if r["risk"] >= threshold]
    for i, row in enumerate(eligible):  # already sorted by priority desc
        mode, maude_cat = classify_failure_mode(row.get("top_sig_code"))
        family_stats = maude.get(row.get("manual_family", ""), {})
        weak_points = family_stats.get("problems", [])[:3]
        eta = etas.get(row["serial"])
        eta_boost = eta is not None and eta <= 2
        tier = priority_tier(row["priority"] + (10 if eta_boost else 0), row["risk"])
        orders.append(
            {
                "id": f"WO-{now:%Y%m%d}-{i + 1:03d}",
                "created": now.isoformat(timespec="minutes"),
                "serial": row["serial"],
                "device_type": row["device_type"],
                "department": row["department"],
                "location": row.get("location", ""),
                "risk": row["risk"],
                "eta_days": eta,
                "priority_score": row["priority"],
                "priority_factors": row.get("priority_factors", {}),
                "healthy_backups": row.get("healthy_backups", 0),
                "priority": tier,
                "failure_mode": mode,
                "maude_category": maude_cat,
                "known_weak_points": weak_points,
                "maude_report_count": family_stats.get("total", 0),
                "copilot_prompt": COPILOT_PROMPTS[mode],
            }
        )
    return orders
