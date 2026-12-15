"""MedTech Sentinel Synthetic Device Telemetry Engine.

Generates a semi-synthetic hospital telemetry dataset driven by a HIDDEN
per-device health process:

    H_t = H_{t-1} - age_degradation - utilization_stress - fault_progression
                  + maintenance_recovery + noise

Observable signals (battery, temperature, calibration drift, alarms, network
disconnects) are generated FROM the hidden state; failure labels come from the
hidden fault process — never from any risk score — so a model trained on this
data cannot simply rediscover its own labeling rule.

Design requirements implemented:
  - ~100 devices, 5 categories (each tied to a real manual family), 5 depts
  - 15-minute cadence over a configurable horizon (default 120 days)
  - fault types: battery degradation, sensor drift, power-supply fault,
    network fault, cooling degradation, calibration failure
  - a share of devices never fail; false alarms and missing measurements exist
  - PM partially restores health; corrective maintenance mostly restores it,
    with a fraction of incorrect repairs that leave the fault in place
  - device-level train/test split + time cutoff emitted for leakage-safe evals
  - provenance recorded in data/PROVENANCE.md (kept alongside this generator)

Outputs (out_v2/): telemetry.parquet, maintenance.csv, fleet_v2.json,
split.json, end_state.json (for the live producer to continue from).

Usage:
    python telemetry_engine.py --devices 100 --days 120 --seed 7
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "out_v2"

CATEGORIES = {
    # category: (id prefix, manual family, base alarm rate/h, battery-powered)
    "Patient Monitor": ("MON", "IntelliVue", 0.55, True),
    "Ventilator": ("VNT", "Bear1000", 0.80, True),
    "ECG": ("ECG", "MAC1200", 0.25, True),
    "Ultrasound": ("USD", "Logiq", 0.30, False),
    "Anesthesia": ("ANE", "Ohmeda", 0.45, False),
}
DEPARTMENTS = ["ICU", "ED", "OR", "Med-Surg", "Radiology"]
DEPT_UTIL = {"ICU": 0.85, "ED": 0.70, "OR": 0.55, "Med-Surg": 0.50, "Radiology": 0.40}

FAULTS = [
    # name, per-step progression (15min), category weights, component replaced
    ("battery_degradation", 0.00045, {"Patient Monitor": 3, "Ventilator": 2, "ECG": 2}, "Battery module"),
    ("sensor_drift", 0.00030, {"Patient Monitor": 2, "ECG": 2, "Anesthesia": 2}, "Sensor assembly"),
    ("power_supply_fault", 0.00075, {"Ventilator": 2, "Ultrasound": 2, "Anesthesia": 2}, "Power supply unit"),
    ("network_fault", 0.00035, {"Patient Monitor": 2, "Ultrasound": 1}, "Network interface board"),
    ("cooling_degradation", 0.00040, {"Ultrasound": 3, "Anesthesia": 1}, "Cooling fan"),
    ("calibration_failure", 0.00030, {"ECG": 2, "Anesthesia": 2, "Ultrasound": 1}, "Calibration module"),
]
FAULT_ACTIONS = {
    "battery_degradation": "Battery inspection and replacement",
    "sensor_drift": "Sensor recalibration and replacement",
    "power_supply_fault": "Power-supply isolation and swap",
    "network_fault": "Network interface reseat/replace",
    "cooling_degradation": "Cooling system service",
    "calibration_failure": "Full recalibration",
}

STEP_MIN = 15
STEPS_PER_DAY = 24 * 60 // STEP_MIN
FAIL_H = 0.15
LABEL_HORIZON_STEPS = 48 * 60 // STEP_MIN  # 48h
DAILY_FAULT_HAZARD = 1 / 75.0  # per eligible device-day; most eligible devices fault within the horizon
NEVER_FAIL_FRACTION = 0.25
WRONG_REPAIR_RATE = 0.12
MISSING_RATE = 0.007


def build_fleet(n: int, rng: np.random.Generator) -> pd.DataFrame:
    cats = list(CATEGORIES)
    rows = []
    counters: dict[str, int] = {}
    for i in range(n):
        cat = cats[i % len(cats)]
        dept = DEPARTMENTS[int(rng.integers(len(DEPARTMENTS)))]
        prefix, family, base_alarm, battery = CATEGORIES[cat]
        counters[prefix] = counters.get(prefix, 0) + 1
        rows.append(
            {
                "device_id": f"{prefix}-{dept.replace('-', '').upper()[:4]}-{counters[prefix]:04d}",
                "device_type": cat,
                "manual_family": family,
                "department": dept,
                "age_years": float(rng.uniform(0.5, 10.0)),
                "base_alarm_rate": base_alarm,
                "battery_powered": battery,
                "never_fail": bool(rng.random() < NEVER_FAIL_FRACTION),
                "pm_interval_days": int(rng.integers(150, 210)),
            }
        )
    return pd.DataFrame(rows)


def fault_weights_for(cat: str) -> np.ndarray:
    w = np.array([f[2].get(cat, 0.5) for f in FAULTS], dtype=float)
    return w / w.sum()


def run(n_devices: int, days: int, seed: int, start: datetime) -> None:
    rng = np.random.default_rng(seed)
    fleet = build_fleet(n_devices, rng)
    n, T = len(fleet), days * STEPS_PER_DAY

    # state vectors
    H = rng.uniform(0.80, 1.0, n)
    battery = rng.uniform(70, 100, n)  # long-term battery capacity %
    drift = rng.uniform(0.0, 0.05, n)
    fault = np.full(n, -1)  # index into FAULTS, -1 = none
    state = np.zeros(n, dtype=int)  # 0 ok, 1 failed, 2 in maintenance
    repair_done_step = np.full(n, -1)
    fault_started = np.full(n, -1)

    age_deg = 1.2e-5 * (1 + fleet.age_years.values / 10)
    util_base = fleet.department.map(DEPT_UTIL).values
    weights = np.vstack([fault_weights_for(c) for c in fleet.device_type])
    dept_cat = fleet.department + "|" + fleet.device_type
    group_ids = pd.factorize(dept_cat)[0]

    cols: dict[str, np.ndarray] = {
        k: np.zeros((T, n), dtype="float32")
        for k in [
            "utilization", "battery_health", "temperature", "calibration_drift",
            "alarm_count_1h", "network_disconnects", "latent_health",
            "backup_devices", "operating_state", "active_fault",
        ]
    }
    failures: list[tuple[int, int]] = []  # (step, device)
    work_orders: list[dict] = []
    pm_next = (fleet.pm_interval_days.values * rng.uniform(0.2, 1.0, n) * STEPS_PER_DAY).astype(int)

    hazard_step = DAILY_FAULT_HAZARD / STEPS_PER_DAY
    prog = np.array([f[1] for f in FAULTS])

    for t in range(T):
        hour = (t % STEPS_PER_DAY) * STEP_MIN / 60
        diurnal = 0.75 + 0.25 * np.sin((hour - 8) / 24 * 2 * np.pi)
        util = np.clip(util_base * diurnal + rng.normal(0, 0.08, n), 0, 1)
        util[state > 0] = 0.0

        # fault injection (eligible: healthy, no fault, can fail)
        eligible = (fault < 0) & (state == 0) & (~fleet.never_fail.values)
        inject = eligible & (rng.random(n) < hazard_step)
        for i in np.where(inject)[0]:
            fault[i] = rng.choice(len(FAULTS), p=weights[i])
            fault_started[i] = t

        # hidden health update
        fp = np.where(fault >= 0, prog[np.maximum(fault, 0)], 0.0)
        H = np.clip(
            H - age_deg - 3e-5 * util - fp + rng.normal(0, 0.0015, n), 0, 1
        )

        # battery capacity: slow decline; battery fault accelerates
        bdec = 0.0006 + np.where(fault == 0, 0.02, 0.0)
        battery = np.clip(battery - bdec * (0.5 + util), 5, 100)
        drift = np.clip(
            drift
            + np.where((fault == 1) | (fault == 5), 0.0018, 0.00004)
            + 0.0008 * (1 - H) * 0.05,
            0,
            1.5,
        )

        # failure: hidden health floor crossed
        newly_failed = (H <= FAIL_H) & (state == 0)
        for i in np.where(newly_failed)[0]:
            state[i] = 1
            failures.append((t, i))
            detect = t + int(rng.uniform(2, 32))  # 0.5h–8h to detect/respond
            dur = int(rng.uniform(4, 24))  # 1h–6h repair
            repair_done_step[i] = detect + dur
            correct = rng.random() > WRONG_REPAIR_RATE
            fname = FAULTS[fault[i]][0] if fault[i] >= 0 else "wear_out"
            work_orders.append(
                {
                    "work_order_id": f"WO-{len(work_orders) + 1:05d}",
                    "device_id": fleet.device_id.iloc[i],
                    "fault": fname,
                    "detected_time": (start + timedelta(minutes=STEP_MIN * detect)).isoformat(),
                    "failure_time": (start + timedelta(minutes=STEP_MIN * t)).isoformat(),
                    "technician_action": FAULT_ACTIONS.get(fname, "General repair"),
                    "component_replaced": FAULTS[fault[i]][3] if fault[i] >= 0 else "Main board",
                    "downtime_hours": round((repair_done_step[i] - t) * STEP_MIN / 60, 1),
                    "recommendation_correct": bool(correct),
                    "returned_to_service": True,
                    "_correct": correct,
                    "_device_index": i,
                }
            )

        # repairs completing
        done = (state == 1) & (repair_done_step > 0) & (t >= repair_done_step)
        for i in np.where(done)[0]:
            wo = next(w for w in reversed(work_orders) if w["_device_index"] == i)
            if wo["_correct"]:
                H[i] = rng.uniform(0.82, 0.97)
                if fault[i] == 0:
                    battery[i] = rng.uniform(92, 100)
                if fault[i] in (1, 5):
                    drift[i] = rng.uniform(0, 0.04)
                fault[i] = -1
            else:  # wrong fix: partial recovery, fault persists
                H[i] = rng.uniform(0.35, 0.55)
            state[i] = 0
            repair_done_step[i] = -1

        # preventive maintenance
        pm_due = (t >= pm_next) & (state == 0)
        for i in np.where(pm_due)[0]:
            H[i] = min(1.0, H[i] + rng.uniform(0.10, 0.22))
            drift[i] *= 0.4
            if battery[i] < 45:
                battery[i] = rng.uniform(90, 100)
            pm_next[i] = t + fleet.pm_interval_days.iloc[i] * STEPS_PER_DAY
            work_orders.append(
                {
                    "work_order_id": f"WO-{len(work_orders) + 1:05d}",
                    "device_id": fleet.device_id.iloc[i],
                    "fault": "",
                    "detected_time": (start + timedelta(minutes=STEP_MIN * t)).isoformat(),
                    "failure_time": "",
                    "technician_action": "Scheduled preventive maintenance",
                    "component_replaced": "",
                    "downtime_hours": round(float(rng.uniform(0.5, 2.0)), 1),
                    "recommendation_correct": True,
                    "returned_to_service": True,
                    "_correct": True,
                    "_device_index": i,
                }
            )

        # observables (from hidden state + noise + false alarms)
        sick = 1 - H
        alarms = rng.poisson(
            fleet.base_alarm_rate.values * (1 + 6 * sick**1.5) * (0.5 + util)
        )
        alarms += (rng.random(n) < 0.01).astype(int) * rng.integers(1, 4, n)  # false alarms
        alarms[state > 0] = 0
        net = rng.poisson(0.02 + np.where(fault == 3, 0.35 * (0.3 + sick), 0.004))
        temp = (
            36.5
            + 5.5 * sick
            + np.where(fault == 4, 4.0 + 5 * sick, 0)
            + 0.8 * util
            + rng.normal(0, 0.35, n)
        )

        healthy_mask = (state == 0).astype(int)
        group_healthy = np.bincount(group_ids, weights=healthy_mask, minlength=group_ids.max() + 1)
        backups = group_healthy[group_ids] - healthy_mask

        cols["utilization"][t] = util
        cols["battery_health"][t] = battery
        cols["temperature"][t] = temp
        cols["calibration_drift"][t] = drift
        cols["alarm_count_1h"][t] = alarms
        cols["network_disconnects"][t] = net
        cols["latent_health"][t] = H
        cols["backup_devices"][t] = backups
        cols["operating_state"][t] = state
        cols["active_fault"][t] = fault

    # ---- assemble long table ----
    timestamps = pd.date_range(start, periods=T, freq=f"{STEP_MIN}min")
    frames = {k: v.reshape(-1) for k, v in cols.items()}
    df = pd.DataFrame(frames)
    df.insert(0, "timestamp", np.repeat(timestamps.values, 1).reshape(T, 1).repeat(n, 1).reshape(-1))
    df.insert(1, "device_id", np.tile(fleet.device_id.values, T))
    df.insert(2, "device_type", np.tile(fleet.device_type.values, T))
    df.insert(3, "department", np.tile(fleet.department.values, T))

    # 48h-ahead failure label from the hidden failure events
    label = np.zeros((T, n), dtype="int8")
    for t_fail, i in failures:
        label[max(0, t_fail - LABEL_HORIZON_STEPS): t_fail + 1, i] = 1
    df["failure_within_48h"] = label.reshape(-1)

    state_names = np.array(["In use", "Failed", "In maintenance"])
    df["operating_state"] = state_names[df["operating_state"].astype(int)]
    df.loc[df["utilization"] < 0.15, "operating_state"] = np.where(
        df.loc[df["utilization"] < 0.15, "operating_state"] == "In use",
        "Idle",
        df.loc[df["utilization"] < 0.15, "operating_state"],
    )
    fault_names = np.array([f[0] for f in FAULTS] + [""])
    df["injected_fault"] = fault_names[df["active_fault"].astype(int)]
    df.drop(columns=["active_fault"], inplace=True)

    # missing measurements
    for col in ["battery_health", "temperature", "calibration_drift"]:
        mask = rng.random(len(df)) < MISSING_RATE
        df.loc[mask, col] = np.nan

    # ---- write outputs ----
    OUT.mkdir(exist_ok=True)
    df.to_parquet(OUT / "telemetry.parquet", index=False)
    wo = pd.DataFrame([{k: v for k, v in w.items() if not k.startswith("_")} for w in work_orders])
    wo.to_csv(OUT / "maintenance.csv", index=False)
    fleet.to_json(OUT / "fleet_v2.json", orient="records", indent=1)

    test_devices = fleet.device_id.sample(frac=0.3, random_state=seed).tolist()
    cutoff = start + timedelta(days=int(days * 0.75))
    (OUT / "split.json").write_text(json.dumps({
        "test_devices": test_devices,
        "time_cutoff": cutoff.isoformat(),
        "rule": "train: non-test devices before cutoff; test: test devices after cutoff",
    }, indent=1))
    (OUT / "end_state.json").write_text(json.dumps({
        "last_timestamp": timestamps[-1].isoformat(),
        "H": H.tolist(), "battery": battery.tolist(), "drift": drift.tolist(),
        "fault": fault.tolist(), "seed": seed,
    }))

    n_fail = len(failures)
    print(f"rows={len(df):,} devices={n} days={days}")
    print(f"failures={n_fail} on {df[df.failure_within_48h == 1].device_id.nunique()} devices "
          f"| label positives={df.failure_within_48h.mean():.3%}")
    print(f"work orders={len(wo)} (corrective={int((wo.fault != '').sum())}, PM={int((wo.fault == '').sum())})")
    print(f"-> {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", type=int, default=100)
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    run(args.devices, args.days, args.seed, start=datetime(2026, 5, 1))
