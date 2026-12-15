"""Trend-based failure ETA: estimated days until a device's alarm rate
reaches the failure band.

Method (transparent, no training): fit a least-squares line to the last
7 days of daily alarm counts. Devices approaching failure show escalating
rates (the simulator ramps to ~5x baseline at failure; the same escalation
pattern is documented for real device degradation). ETA = days until the
fitted line crosses FAILURE_MULTIPLE x the device's own baseline rate.

Only meaningful for devices already showing an upward trend; returns None
otherwise. Upgrade path: per-(device, alarm) Prophet/NHITS forecasting from
the capstone notebooks behind this same interface.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from datetime import datetime, timedelta

FAILURE_MULTIPLE = 3.0  # failure band = 3x the device's baseline daily rate
FIT_DAYS = 7  # complete days used for the trend fit (excludes today)
BASELINE_DAYS = 14  # baseline window: the 14 days before the fit window
MAX_ETA_DAYS = 14  # beyond this, the trend is too weak to be actionable


def eta_days(events: list[tuple[datetime, int]], now: datetime) -> float | None:
    """Estimated days from `now` until predicted failure, or None.

    Returns 0.0 when the device is already inside the failure band
    ("imminent"), a positive estimate while it is climbing toward it,
    and None when there is no actionable upward trend.
    """
    events = [e for e in events if e[0] <= now]
    if len(events) < 10:
        return None

    daily = defaultdict(int)
    for t, _ in events:
        daily[t.date()] += 1

    # Fit on complete days only: the day containing `now` is partial and
    # would drag the newest point (and the slope) down.
    fit = [daily.get((now - timedelta(days=d)).date(), 0) for d in range(1, FIT_DAYS + 1)]
    fit.reverse()  # oldest -> newest
    baseline_window = [
        daily.get((now - timedelta(days=d)).date(), 0)
        for d in range(FIT_DAYS + 1, FIT_DAYS + 1 + BASELINE_DAYS)
    ]
    baseline = statistics.mean(baseline_window) if baseline_window else 0.0
    if baseline <= 0:
        return None

    n = len(fit)
    xbar = (n - 1) / 2
    ybar = statistics.mean(fit)
    denom = sum((i - xbar) ** 2 for i in range(n))
    slope = sum((i - xbar) * (y - ybar) for i, y in enumerate(fit)) / denom
    # Current rate from the trailing 24h — a complete window ending at `now`.
    current = sum(1 for t, _ in events if t > now - timedelta(hours=24))
    target = FAILURE_MULTIPLE * baseline

    if current >= target:
        return 0.0  # already in the failure band: imminent
    if slope <= 0:
        return None
    eta = (target - current) / slope
    return round(eta, 1) if eta <= MAX_ETA_DAYS else None


def predict_week_volume(events: list[tuple[datetime, int]], now: datetime) -> int | None:
    """Projected alarm count over the next 7 days from the daily-rate trend."""
    events = [e for e in events if e[0] <= now]
    if len(events) < 10:
        return None
    daily = defaultdict(int)
    for t, _ in events:
        daily[t.date()] += 1
    fit = [daily.get((now - timedelta(days=d)).date(), 0) for d in range(1, FIT_DAYS + 1)]
    fit.reverse()
    n = len(fit)
    xbar = (n - 1) / 2
    ybar = statistics.mean(fit)
    denom = sum((i - xbar) ** 2 for i in range(n))
    slope = sum((i - xbar) * (y - ybar) for i, y in enumerate(fit)) / denom
    projected = sum(max(0.0, fit[-1] + slope * (d + 1)) for d in range(7))
    return round(projected)


if __name__ == "__main__":
    # Backtest: predicted ETA vs actual time-to-failure for simulated incidents
    import csv
    import json
    from pathlib import Path

    sim = Path(__file__).parent / "../simulator/out"
    per_device = defaultdict(list)
    with (sim / "alarms.csv").open() as f:
        for row in csv.DictReader(f):
            per_device[row["serial"]].append(
                (datetime.fromisoformat(row["timestamp"]), int(row["alarm"]))
            )
    incidents = json.loads((sim / "incidents.json").read_text())

    errors = []
    print(f"{'DEVICE':10} {'check@':>7} {'actual':>7} {'predicted':>9}")
    for inc in incidents:
        fail_t = datetime.fromisoformat(inc["failure_time"])
        for lead in (2, 4):
            check_t = fail_t - timedelta(days=lead)
            pred = eta_days(per_device[inc["serial"]], check_t)
            actual = lead
            if pred is not None:
                errors.append(abs(pred - actual))
            print(f"{inc['serial']:10} {f'-{lead}d':>7} {actual:>7} {str(pred):>9}")
    if errors:
        print(
            f"\nMAE {statistics.mean(errors):.1f} days over {len(errors)} predictions "
            f"({len(errors)}/{2 * len(incidents)} produced an ETA)"
        )
