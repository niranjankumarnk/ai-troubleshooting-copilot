"""Pull FDA MAUDE device adverse-event reports via openFDA for target device families.

Saves slim JSONL (one report per line, only the fields we use) to data/raw/,
and a combined CSV summary to data/maude_reports.csv.

Usage:
    python maude_pull.py            # pull all configured families
    python maude_pull.py IntelliVue # pull one family
"""

import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.fda.gov/device/event.json"
PAGE_SIZE = 100
MAX_RECORDS_PER_FAMILY = 3000  # cap to keep pulls polite and files small

# Device families we have service manuals for (Capstone/manuals/)
FAMILIES = {
    "IntelliVue": 'device.brand_name:"IntelliVue"',
    "Dash": 'device.brand_name:"Dash 3000" device.brand_name:"Dash 4000" device.brand_name:"Dash 5000"',
    "MAC1200": 'device.brand_name:"MAC 1200"',
    "Logiq": 'device.brand_name:"Logiq"',
    "Bear1000": 'device.brand_name:"Bear 1000"',
    "Ohmeda": 'device.brand_name:"Ohmeda"',
}

RAW_DIR = Path(__file__).parent / "raw"


def slim(report: dict) -> dict:
    dev = (report.get("device") or [{}])[0]
    texts = {
        t.get("text_type_code", ""): t.get("text", "")
        for t in report.get("mdr_text", [])
        if t.get("text_type_code") != "Additional Manufacturer Narrative"
    }
    return {
        "report_number": report.get("report_number"),
        "event_type": report.get("event_type"),
        "date_received": report.get("date_received"),
        "date_of_event": report.get("date_of_event"),
        "reporter_occupation": report.get("reporter_occupation_code"),
        "product_problems": [p for p in (report.get("product_problems") or []) if p],
        "brand_name": dev.get("brand_name"),
        "generic_name": dev.get("generic_name"),
        "manufacturer": dev.get("manufacturer_d_name"),
        "model_number": dev.get("model_number"),
        "product_code": dev.get("device_report_product_code"),
        "narrative": texts.get("Description of Event or Problem", ""),
    }


def fetch(url: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return json.load(resp)
        except Exception as e:  # noqa: BLE001 - retry any transient failure
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def pull_family(name: str, search: str) -> list[dict]:
    out_path = RAW_DIR / f"{name}.jsonl"
    records = []
    skip = 0
    while skip < MAX_RECORDS_PER_FAMILY:
        params = urllib.parse.urlencode(
            {"search": search, "limit": PAGE_SIZE, "skip": skip}
        )
        try:
            data = fetch(f"{API}?{params}")
        except urllib.error.HTTPError as e:
            if e.code == 404:  # openFDA returns 404 past the last page
                break
            raise
        results = data.get("results", [])
        if not results:
            break
        records.extend(slim(r) for r in results)
        total = data["meta"]["results"]["total"]
        skip += PAGE_SIZE
        print(f"  {name}: {min(skip, total)}/{total}")
        if skip >= total:
            break
        time.sleep(0.3)  # stay well under openFDA rate limits
    with out_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"  wrote {len(records)} -> {out_path}")
    return records


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or list(FAMILIES)
    all_records = []
    for name in wanted:
        print(f"Pulling {name} ...")
        recs = pull_family(name, FAMILIES[name])
        for r in recs:
            r["family"] = name
        all_records.extend(recs)

    csv_path = Path(__file__).parent / "maude_reports.csv"
    if all_records:
        fields = list(all_records[0].keys())
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for r in all_records:
                r = dict(r, product_problems="; ".join(r["product_problems"]))
                writer.writerow(r)
        print(f"Combined CSV: {csv_path} ({len(all_records)} reports)")


if __name__ == "__main__":
    main()
