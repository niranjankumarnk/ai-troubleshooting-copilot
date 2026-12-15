"""Risk model v2: P(failure within 48h) from multi-signal telemetry.

Trained on the semi-synthetic telemetry dataset (observables only — the
latent columns are ground truth and are never features). One feature builder
serves both training and live scoring, so there is no train/serve skew.

Train:
    python risk_v2.py train
Artifacts -> ../simulator/out_v2/risk_model.joblib + metrics.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "simulator" / "out_v2"
MODEL_PATH = OUT / "risk_model.joblib"
METRICS_PATH = OUT / "metrics.json"

WINDOW = 96  # 24h of 15-min steps
FEATURES = [
    "utilization", "battery_health", "temperature", "calibration_drift",
    "alarm_count_1h", "network_disconnects", "backup_devices",
    "alarms_24h", "temp_24h", "batt_slope", "drift_24h", "net_24h",
]

# suspected failure mode from observable signals (never from injected_fault)
MODE_RULES = [
    ("Battery degradation", "Battery Problem",
     lambda r: (r.battery_health < 45) or (r.batt_slope < -1.5)),
    ("Cooling / overheating", "Overheating",
     lambda r: r.temp_24h > 42.5),
    ("Calibration / sensor drift", "Incorrect Measurement",
     lambda r: r.drift_24h > 0.45),
    ("Network / communication fault", "Communication or Transmission Problem",
     lambda r: r.net_24h > 0.12),
]
DEFAULT_MODE = ("Power / general degradation", "Failure to Power Up")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling trend features per device. df must be sorted by
    (device_id, timestamp) and contain the raw observable columns."""
    g = df.groupby("device_id", sort=False)
    df = df.copy()
    df["alarms_24h"] = g.alarm_count_1h.transform(lambda s: s.rolling(WINDOW, min_periods=8).mean())
    df["temp_24h"] = g.temperature.transform(lambda s: s.rolling(WINDOW, min_periods=8).mean())
    df["batt_slope"] = g.battery_health.transform(lambda s: s.rolling(WINDOW, min_periods=8).mean().diff(WINDOW // 2))
    df["drift_24h"] = g.calibration_drift.transform(lambda s: s.rolling(WINDOW, min_periods=8).mean())
    df["net_24h"] = g.network_disconnects.transform(lambda s: s.rolling(WINDOW, min_periods=8).mean())
    return df


def suspected_mode(row) -> tuple[str, str]:
    for label, maude_cat, rule in MODE_RULES:
        try:
            if rule(row):
                return label, maude_cat
        except (TypeError, ValueError):
            continue
    return DEFAULT_MODE


def train() -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score

    df = pd.read_parquet(OUT / "telemetry.parquet").sort_values(["device_id", "timestamp"])
    split = json.loads((OUT / "split.json").read_text())
    cutoff = pd.Timestamp(split["time_cutoff"])
    test_dev = set(split["test_devices"])

    df = build_features(df)
    is_test = df.device_id.isin(test_dev)
    train_df = df[~is_test & (df.timestamp < cutoff)]
    test_df = df[is_test & (df.timestamp >= cutoff)]

    tr = train_df.sample(min(len(train_df), 400_000), random_state=0)
    clf = HistGradientBoostingClassifier(max_iter=250, random_state=0)
    clf.fit(tr[FEATURES], tr.failure_within_48h)

    p = clf.predict_proba(test_df[FEATURES])[:, 1]
    metrics = {
        "auc": round(float(roc_auc_score(test_df.failure_within_48h, p)), 3),
        "pr_auc": round(float(average_precision_score(test_df.failure_within_48h, p)), 3),
        "test_prevalence": round(float(test_df.failure_within_48h.mean()), 4),
        "split": "held-out devices + held-out time (see split.json)",
        "features": FEATURES,
        "train_rows": len(tr),
    }
    joblib.dump(clf, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def score_fleet_at(telemetry: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Latest snapshot + rolling features + P(failure<=48h) per device,
    using only data up to `now`. Returns one row per device."""
    recent = telemetry[
        (telemetry.timestamp <= now) & (telemetry.timestamp > now - pd.Timedelta(days=3))
    ].sort_values(["device_id", "timestamp"])
    if recent.empty:
        return pd.DataFrame()
    feats = build_features(recent)
    snap = feats.groupby("device_id", sort=False).tail(1).copy()
    proba = get_model().predict_proba(snap[FEATURES].fillna(np.nan))[:, 1]
    snap["p_fail_48h"] = proba
    snap["risk"] = (100 * proba).round().astype(int)
    modes = snap.apply(suspected_mode, axis=1)
    snap["suspected_mode"] = [m[0] for m in modes]
    snap["maude_category"] = [m[1] for m in modes]
    return snap


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train()
    else:
        print(__doc__)
