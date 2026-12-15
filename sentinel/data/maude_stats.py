"""Aggregate pulled MAUDE reports into per-family failure-mode statistics.

Produces data/maude_stats.json:
    {family: {"total": N, "problems": [[problem, count], ...top 8],
              "event_types": {type: count}}}

Usage:
    python maude_stats.py
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent

# Administrative categories that say nothing about the device's failure mode
NOISE = {
    "Adverse Event Without Identified Device or Use Problem",
    "Insufficient Device Problem Information",
    "Appropriate Term/Code Not Available",
    "Unknown (for use when the device problem is not known)",
}


def build() -> dict:
    stats = {}
    for path in sorted((HERE / "raw").glob("*.jsonl")):
        problems = Counter()
        event_types = Counter()
        total = 0
        for line in path.open():
            r = json.loads(line)
            total += 1
            event_types[r.get("event_type") or "Unknown"] += 1
            for p in r.get("product_problems") or []:
                if p and p not in NOISE:
                    problems[p] += 1
        stats[path.stem] = {
            "total": total,
            "problems": problems.most_common(8),
            "event_types": dict(event_types),
        }
    return stats


def main() -> None:
    stats = build()
    out = HERE / "maude_stats.json"
    out.write_text(json.dumps(stats, indent=2))
    for fam, s in stats.items():
        top = s["problems"][0] if s["problems"] else ("-", 0)
        print(f"{fam:12} {s['total']:5} reports | top problem: {top[0]} ({top[1]})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
