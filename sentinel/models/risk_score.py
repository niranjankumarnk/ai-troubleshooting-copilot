"""Device failure-risk scoring from alarm event streams.

Baseline statistical model (no training required, works live in the demo):
per device, compare recent alarm behavior to its own history:
  - rate_z:   z-score of the last 48h alarm rate vs the device's daily history
  - sig_frac: fraction of recent alarms that are fault-signature codes (>= 900)
  - trend:    slope of daily alarm counts over the last 7 days (normalized)

Risk 0-100 = weighted blend. The capstone LSTM forecaster can replace/augment
this later behind the same interface (`score_fleet`).

Usage:
    python risk_score.py --alarms ../simulator/out/alarms.csv \
                         --fleet ../simulator/out/fleet.json
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

SIGNATURE_MIN_CODE = 900  # simulator fault-signature codes; real feeds map their own
RECENT_HOURS = 48
TREND_DAYS = 7


def load_alarms(path: Path) -> dict[str, list[tuple[datetime, int]]]:
    per_device = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            per_device[row["serial"]].append(
                (datetime.fromisoformat(row["timestamp"]), int(row["alarm"]))
            )
    for events in per_device.values():
        events.sort()
    return per_device


def score_device(events: list[tuple[datetime, int]], now: datetime) -> dict:
    events = [e for e in events if e[0] <= now]  # never look into the future
    if not events:
        return {
            "risk": 0,
            "rate_z": 0.0,
            "sig_frac": 0.0,
            "trend": 0.0,
            "recent_alarms": 0,
            "top_sig_code": None,
        }

    daily = defaultdict(int)
    for t, _ in events:
        daily[t.date()] += 1
    history = [daily.get((now - timedelta(days=d)).date(), 0) for d in range(1, 15)]
    mean = statistics.mean(history)
    stdev = statistics.pstdev(history) or 1.0

    recent = [(t, c) for t, c in events if t >= now - timedelta(hours=RECENT_HOURS)]
    recent_daily_rate = len(recent) / (RECENT_HOURS / 24)
    rate_z = (recent_daily_rate - mean) / stdev

    sig_codes = [c for _, c in recent if c >= SIGNATURE_MIN_CODE]
    sig_frac = len(sig_codes) / len(recent) if recent else 0.0
    top_sig = statistics.mode(sig_codes) if sig_codes else None

    week = [daily.get((now - timedelta(days=d)).date(), 0) for d in range(TREND_DAYS)]
    week.reverse()
    xbar = (TREND_DAYS - 1) / 2
    denom = sum((i - xbar) ** 2 for i in range(TREND_DAYS))
    slope = sum((i - xbar) * (v - statistics.mean(week)) for i, v in enumerate(week)) / denom
    trend = slope / (mean or 1.0)

    risk = 100 * (
        0.45 * min(max(rate_z / 4, 0), 1)
        + 0.35 * min(sig_frac * 2, 1)
        + 0.20 * min(max(trend, 0), 1)
    )
    return {
        "risk": round(risk),
        "rate_z": round(rate_z, 2),
        "sig_frac": round(sig_frac, 2),
        "trend": round(trend, 2),
        "recent_alarms": len(recent),
        "top_sig_code": top_sig,
    }


def score_fleet(alarms_path: Path, fleet_path: Path, now: datetime | None = None) -> list[dict]:
    per_device = load_alarms(alarms_path)
    fleet = json.loads(fleet_path.read_text())
    if now is None:
        now = max(t for evs in per_device.values() for t, _ in evs)
    rows = []
    for dev in fleet:
        s = score_device(per_device.get(dev["serial"], []), now)
        rows.append({**dev, **s})
    rows.sort(key=lambda r: r["risk"], reverse=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    base = Path(__file__).parent
    ap.add_argument("--alarms", type=Path, default=base / "../simulator/out/alarms.csv")
    ap.add_argument("--fleet", type=Path, default=base / "../simulator/out/fleet.json")
    ap.add_argument("--out", type=Path, default=base / "../simulator/out/risk_scores.json")
    args = ap.parse_args()

    rows = score_fleet(args.alarms, args.fleet)
    args.out.write_text(json.dumps(rows, indent=2))
    print(f"{'SERIAL':10} {'RISK':>4}  {'z':>6} {'sig':>5} {'trend':>6}  DEVICE / DEPT")
    for r in rows[:12]:
        print(
            f"{r['serial']:10} {r['risk']:>4}  {r['rate_z']:>6} {r['sig_frac']:>5}"
            f" {r['trend']:>6}  {r['device_type']} / {r['department']}"
        )


if __name__ == "__main__":
    main()
