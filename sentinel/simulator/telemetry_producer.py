"""Live telemetry producer: emits per-device JSON messages, continuing from
the telemetry engine's saved end state.

Each tick advances simulated time and appends messages like:
    {"timestamp": "...", "device_id": "MON-ICU-0054", "battery_health": 63.2,
     "temperature": 42.1, "alarm_count_1h": 7, "utilization": 0.87, ...}
to out_v2/live_telemetry.jsonl. A dashboard (or any consumer) can tail the
file exactly as it would an MQTT/HL7 feed.

Physics: the same hidden-health update as telemetry_engine (simplified for
streaming); clearly synthetic, labeled as such.

Usage:
    python telemetry_producer.py --escalate MON-ICU-0001 --tick-seconds 2
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from telemetry_engine import CATEGORIES, DEPT_UTIL, FAULTS, STEP_MIN

OUT = Path(__file__).parent / "out_v2"
STREAM = OUT / "live_telemetry.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--escalate", default=None, help="device_id to degrade live")
    ap.add_argument("--fault", default="battery_degradation")
    ap.add_argument("--tick-seconds", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    fleet = pd.read_json(OUT / "fleet_v2.json")
    end = json.loads((OUT / "end_state.json").read_text())
    rng = random.Random(args.seed)

    H = dict(zip(fleet.device_id, end["H"]))
    battery = dict(zip(fleet.device_id, end["battery"]))
    drift = dict(zip(fleet.device_id, end["drift"]))
    sim_now = datetime.fromisoformat(end["last_timestamp"])
    fault_idx = {f[0]: k for k, f in enumerate(FAULTS)}
    esc_prog = FAULTS[fault_idx.get(args.fault, 0)][1]

    if args.escalate:
        print(f"escalating {args.escalate} with {args.fault}")

    MAX_BYTES = 60 * 1024 * 1024  # rotate so the stream file stays bounded
    tick_count = 0
    with STREAM.open("a") as f:
        while True:
            tick_count += 1
            if tick_count % 300 == 0 and STREAM.stat().st_size > MAX_BYTES:
                f.flush()
                lines = STREAM.read_bytes().splitlines()[-200_000:]
                STREAM.write_bytes(b"\n".join(lines) + b"\n")
                f.seek(0, 2)
                print(f"rotated stream file to {len(lines)} lines", flush=True)
            sim_now += timedelta(minutes=STEP_MIN)
            hour = sim_now.hour + sim_now.minute / 60
            for _, dev in fleet.iterrows():
                did = dev.device_id
                util_base = DEPT_UTIL[dev.department]
                util = max(0.0, min(1.0, util_base * (0.75 + 0.25 * math.sin((hour - 8) / 24 * 2 * math.pi)) + rng.gauss(0, 0.08)))
                escalating = did == args.escalate
                H[did] = max(0.0, min(1.0, H[did] - 1.2e-5 - 3e-5 * util - (esc_prog if escalating else 0.0) + rng.gauss(0, 0.0015)))
                sick = 1 - H[did]
                battery[did] = max(5.0, battery[did] - (0.0006 + (0.02 if escalating and args.fault == "battery_degradation" else 0.0)) * (0.5 + util))
                drift[did] = min(1.5, drift[did] + (0.0018 if escalating and args.fault in ("sensor_drift", "calibration_failure") else 0.00004))
                base_alarm = CATEGORIES[dev.device_type][2]
                lam = base_alarm * (1 + 6 * sick**1.5) * (0.5 + util)
                alarms = sum(1 for _ in range(10) if rng.random() < lam / 10)
                msg = {
                    "timestamp": sim_now.isoformat(),
                    "device_id": did,
                    "device_type": dev.device_type,
                    "department": dev.department,
                    "operating_state": "In use" if util >= 0.15 else "Idle",
                    "utilization": round(util, 2),
                    "battery_health": round(battery[did], 1),
                    "temperature": round(36.5 + 5.5 * sick + 0.8 * util + rng.gauss(0, 0.35), 1),
                    "calibration_drift": round(drift[did], 3),
                    "alarm_count_1h": alarms,
                    "network_disconnects": 1 if rng.random() < 0.02 else 0,
                    "synthetic": True,
                }
                f.write(json.dumps(msg) + "\n")
            f.flush()
            esc_h = H.get(args.escalate, 1.0) if args.escalate else None
            print(f"{sim_now:%b %d %H:%M} · {len(fleet)} msgs" + (f" · {args.escalate} H={esc_h:.2f}" if esc_h is not None else ""), flush=True)
            time.sleep(args.tick_seconds)


if __name__ == "__main__":
    main()
