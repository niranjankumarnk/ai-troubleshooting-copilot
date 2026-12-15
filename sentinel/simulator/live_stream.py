"""Live alarm-stream generator: the real-time feed for MedTech Sentinel.

Appends new alarm events to out/live_alarms.csv, continuing simulated time
forward from the end of the batch dataset. Each real second advances the
simulation clock by --sim-minutes-per-tick. One device can be escalated to
demonstrate a failure developing live.

This process stands in for a hospital device feed (HL7 / IHE PCD / MQTT):
the dashboard consumes the stream exactly as it would a real one.

Usage:
    python live_stream.py                     # steady fleet behavior
    python live_stream.py --escalate DEV-1007 # plus one device degrading
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

from fleet_sim import DEVICE_TYPES, ARCHETYPES

OUT = Path(__file__).parent / "out"
LIVE = OUT / "live_alarms.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--escalate", default=None, help="serial to degrade live")
    ap.add_argument("--sim-minutes-per-tick", type=float, default=30.0)
    ap.add_argument("--tick-seconds", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()

    fleet = json.loads((OUT / "fleet.json").read_text())
    rng = random.Random(args.seed)

    # continue sim time from the end of the batch alarms file
    last = None
    with (OUT / "alarms.csv").open() as f:
        for row in csv.DictReader(f):
            last = row["timestamp"]
    sim_now = datetime.fromisoformat(last)

    archetype = rng.choice(ARCHETYPES)
    if args.escalate:
        print(f"escalating {args.escalate}: {archetype[0]}")

    write_header = not LIVE.exists()
    with LIVE.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "serial", "alarm"])
        escalation = 0.0
        while True:
            sim_now += timedelta(minutes=args.sim_minutes_per_tick)
            step_days = args.sim_minutes_per_tick / (60 * 24)
            rows = []
            for dev in fleet:
                _, code_space, base_rate = DEVICE_TYPES[dev["device_type"]]
                rate = base_rate
                sig_codes = None
                if dev["serial"] == args.escalate:
                    escalation = min(1.0, escalation + step_days / 5)  # 5-day ramp
                    rate = base_rate * (1 + 4 * escalation)
                    sig_codes = archetype[2]
                # small-lambda Poisson draw of events in this step
                expected = rate * step_days
                n = 0
                acc = rng.random()
                p = math.exp(-expected)
                cum = p
                while acc > cum and n < 20:
                    n += 1
                    p *= expected / n
                    cum += p
                for _ in range(n):
                    t = sim_now - timedelta(
                        minutes=rng.uniform(0, args.sim_minutes_per_tick)
                    )
                    if sig_codes and rng.random() < 0.5 * escalation + 0.2:
                        code = rng.choice(sig_codes)
                    else:
                        code = rng.randint(100, 100 + code_space)
                    rows.append((t.isoformat(), dev["serial"], code))
            rows.sort()
            writer.writerows(rows)
            f.flush()
            print(f"{sim_now:%b %d %H:%M} +{len(rows)} events", flush=True)
            time.sleep(args.tick_seconds)


if __name__ == "__main__":
    main()
