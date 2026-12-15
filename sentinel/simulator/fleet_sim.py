"""Synthetic hospital device fleet + alarm-stream generator.

Produces event logs shaped like the ALPI dataset the capstone models consume:
    (timestamp, serial, alarm)
plus a fleet inventory (device metadata) for the dashboard.

Failure archetypes are modeled on MAUDE `product_problems` categories for our
device families (e.g. "Device Alarm System", "Display or Visual Feedback Problem",
"Battery Problem", "Failure to Power Up").

Usage:
    python fleet_sim.py --days 30 --out ./out
"""

import argparse
import csv
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

DEPARTMENTS = ["ICU", "ED", "OR", "Med-Surg", "Telemetry", "Radiology", "NICU"]

DEVICE_TYPES = {
    # type: (manual family, alarm code space, baseline alarms/day)
    "Philips IntelliVue MP5": ("IntelliVue", 40, 6),
    "Philips IntelliVue MP2": ("IntelliVue", 40, 5),
    "GE Dash 4000": ("Dash", 35, 5),
    "GE MAC 1200": ("MAC1200", 25, 2),
    "GE Logiq 400": ("Logiq", 30, 3),
    "Bear 1000 Ventilator": ("Bear1000", 45, 8),
    "Ohmeda 7000 Anesthesia": ("Ohmeda", 30, 4),
}

# Failure archetypes: escalating alarm patterns in the days before a hard failure.
# (name, MAUDE product_problem label, signature alarm codes, ramp days)
ARCHETYPES = [
    ("alarm_system_fault", "Device Alarm System", [901, 902, 903], 10),
    ("battery_degradation", "Battery Problem", [910, 911], 14),
    ("display_fault", "Display or Visual Feedback Problem", [920, 921], 7),
    ("power_fault", "Failure to Power Up", [930, 931, 932], 5),
]


# Typical device duty cycle by department (hours in clinical use per day)
DEPT_UTILIZATION = {
    "ICU": 22, "NICU": 22, "Telemetry": 20, "ED": 16,
    "OR": 10, "Med-Surg": 12, "Radiology": 8,
}

PM_ACTIONS = [
    "Annual preventive maintenance",
    "Battery replacement",
    "Firmware update",
    "Calibration check",
    "Electrical safety test",
]


def make_fleet(n_devices: int, rng: random.Random) -> list[dict]:
    fleet = []
    for i in range(n_devices):
        dtype = rng.choice(list(DEVICE_TYPES))
        family, _, _ = DEVICE_TYPES[dtype]
        fleet.append(
            {
                "serial": f"DEV-{1000 + i}",
                "device_type": dtype,
                "manual_family": family,
                "department": rng.choice(DEPARTMENTS),
                "install_year": rng.randint(2015, 2024),
            }
        )
    return fleet


def add_twin_fields(fleet: list[dict]) -> None:
    """Digital-twin metadata: location, utilization, maintenance history.

    Uses a dedicated RNG so adding these fields never perturbs the main
    event-stream RNG — alarm data and failure ground truth stay reproducible.
    """
    twin_rng = random.Random(4242)
    for dev in fleet:
        floor = twin_rng.randint(1, 5)
        room = twin_rng.randint(1, 40)
        dev["location"] = f"Bldg A · Floor {floor} · Rm {floor}{room:02d}"
        base_hours = DEPT_UTILIZATION[dev["department"]]
        dev["utilization_hours_per_day"] = max(
            2, min(24, base_hours + twin_rng.randint(-2, 2))
        )
        history = []
        year = 2026
        for months_ago in sorted(twin_rng.sample(range(2, 30), twin_rng.randint(2, 4))):
            month = 9 - months_ago
            y, m = year + (month - 1) // 12, (month - 1) % 12 + 1
            history.append(
                {
                    "date": f"{y}-{m:02d}-{twin_rng.randint(1, 28):02d}",
                    "action": twin_rng.choice(PM_ACTIONS),
                    "technician": f"Tech-{twin_rng.randint(1, 9)}",
                }
            )
        dev["maintenance_history"] = sorted(history, key=lambda h: h["date"], reverse=True)
        dev["last_pm_date"] = dev["maintenance_history"][0]["date"]


def simulate(
    fleet: list[dict], days: int, failure_fraction: float, rng: random.Random
) -> tuple[list[tuple], list[dict]]:
    """Return (events, incidents). Events are (iso_timestamp, serial, alarm_code)."""
    end = datetime(2026, 10, 15)
    start = end - timedelta(days=days)
    events = []
    incidents = []

    failing = rng.sample(fleet, max(1, int(len(fleet) * failure_fraction)))
    failing_serials = {d["serial"]: rng.choice(ARCHETYPES) for d in failing}

    for dev in fleet:
        _, code_space, base_rate = DEVICE_TYPES[dev["device_type"]]
        archetype = failing_serials.get(dev["serial"])
        fail_day = rng.uniform(days * 0.6, days * 0.95) if archetype else None

        t = start
        while t < end:
            day_idx = (t - start).total_seconds() / 86400
            rate = base_rate
            sig_codes = []
            if archetype:
                name, _, codes, ramp = archetype
                days_to_fail = fail_day - day_idx
                if 0 < days_to_fail <= ramp:
                    # escalate: alarm rate grows as failure approaches
                    boost = (ramp - days_to_fail) / ramp
                    rate = base_rate * (1 + 4 * boost)
                    sig_codes = codes
                elif days_to_fail <= 0:
                    break  # device is down after failure
            # draw next event (Poisson-ish via exponential inter-arrival)
            t += timedelta(days=rng.expovariate(rate) if rate > 0 else 1)
            if t >= end:
                break
            if sig_codes and rng.random() < 0.5:
                code = rng.choice(sig_codes)
            else:
                code = rng.randint(100, 100 + code_space)
            events.append((t.isoformat(), dev["serial"], code))

        if archetype and fail_day is not None and fail_day < days:
            name, problem, _, _ = archetype
            incidents.append(
                {
                    "serial": dev["serial"],
                    "device_type": dev["device_type"],
                    "department": dev["department"],
                    "archetype": name,
                    "maude_problem": problem,
                    "failure_time": (start + timedelta(days=fail_day)).isoformat(),
                }
            )

    events.sort()
    return events, incidents


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", type=int, default=60)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--failure-fraction", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    fleet = make_fleet(args.devices, rng)
    events, incidents = simulate(fleet, args.days, args.failure_fraction, rng)
    add_twin_fields(fleet)  # after simulate: never perturbs the event RNG

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "fleet.json").open("w") as f:
        json.dump(fleet, f, indent=2)
    with (args.out / "alarms.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "serial", "alarm"])
        w.writerows(events)
    with (args.out / "incidents.json").open("w") as f:
        json.dump(incidents, f, indent=2)
    print(
        f"fleet={len(fleet)} events={len(events)} incidents={len(incidents)} -> {args.out}"
    )


if __name__ == "__main__":
    main()
