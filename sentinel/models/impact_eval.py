"""Impact evaluation: reactive vs predictive maintenance, measured on the
held-out slice (test devices, after the time cutoff) — never on training data.

Reactive policy  = what the simulator recorded: failures happen, repairs are
                   unplanned (downtime from maintenance.csv).
Predictive policy = alert when model P(failure<=48h) >= threshold; a failure is
                   "caught" if any alert fires in its preceding 48h. A caught
                   failure's unplanned downtime is replaced by a planned
                   service window.

Outputs impact.json with an operating-point table (alerts/day vs recall vs
lead time) and downtime/cost accounting at the chosen threshold.

Run: python impact_eval.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from risk_v2 import FEATURES, build_features, get_model

OUT = Path(__file__).resolve().parent.parent / "simulator" / "out_v2"
PLANNED_SERVICE_HOURS = 2.0
THRESHOLDS = [0.3, 0.5, 0.7, 0.9]
CHOSEN = 0.5


def main() -> None:
    tele = pd.read_parquet(OUT / "telemetry.parquet").sort_values(["device_id", "timestamp"])
    split = json.loads((OUT / "split.json").read_text())
    cutoff = pd.Timestamp(split["time_cutoff"])
    test_dev = set(split["test_devices"])

    test = tele[tele.device_id.isin(test_dev) & (tele.timestamp >= cutoff)]
    test = build_features(test)
    test = test.dropna(subset=["alarms_24h"])
    test["score"] = get_model().predict_proba(test[FEATURES])[:, 1]

    wo = pd.read_csv(OUT / "maintenance.csv", parse_dates=["failure_time"], date_format="ISO8601")
    corrective = wo[(wo.fault.notna()) & (wo.fault != "")]
    events = corrective[
        corrective.device_id.isin(test_dev) & (corrective.failure_time >= cutoff)
    ].copy()

    days = (test.timestamp.max() - test.timestamp.min()).days or 1
    n_dev = test.device_id.nunique()
    rows = []
    for th in THRESHOLDS:
        alerts = test[test.score >= th]
        alert_dev_days = alerts.groupby(
            [pd.Grouper(key="timestamp", freq="D"), "device_id"]
        ).size().shape[0]
        caught, leads = 0, []
        for _, ev in events.iterrows():
            window = alerts[
                (alerts.device_id == ev.device_id)
                & (alerts.timestamp >= ev.failure_time - pd.Timedelta(hours=48))
                & (alerts.timestamp <= ev.failure_time)
            ]
            if not window.empty:
                caught += 1
                leads.append((ev.failure_time - window.timestamp.min()).total_seconds() / 3600)
        rows.append(
            {
                "threshold": th,
                "alerts_per_day": round(alert_dev_days / days, 2),
                "events": len(events),
                "caught": caught,
                "recall": round(caught / len(events), 2) if len(events) else None,
                "median_lead_hours": round(pd.Series(leads).median(), 1) if leads else None,
            }
        )

    chosen = next(r for r in rows if r["threshold"] == CHOSEN)
    reactive_downtime = float(events.downtime_hours.sum())
    mean_downtime = float(events.downtime_hours.mean()) if len(events) else 0.0
    avoided = chosen["caught"] * max(0.0, mean_downtime - PLANNED_SERVICE_HOURS)
    predictive_downtime = reactive_downtime - avoided

    impact = {
        "slice": f"{n_dev} held-out devices, {days} held-out days (after {cutoff.date()})",
        "operating_points": rows,
        "chosen_threshold": CHOSEN,
        "reactive": {
            "failures": len(events),
            "unplanned_downtime_hours": round(reactive_downtime, 1),
            "mean_downtime_per_failure_h": round(mean_downtime, 1),
        },
        "predictive": {
            "failures_caught_early": chosen["caught"],
            "recall": chosen["recall"],
            "median_lead_hours": chosen["median_lead_hours"],
            "alerts_per_day": chosen["alerts_per_day"],
            "downtime_hours": round(predictive_downtime, 1),
            "downtime_avoided_hours": round(avoided, 1),
            "planned_service_hours_per_catch": PLANNED_SERVICE_HOURS,
        },
    }
    (OUT / "impact.json").write_text(json.dumps(impact, indent=1))
    print(json.dumps(impact, indent=1))


if __name__ == "__main__":
    main()
