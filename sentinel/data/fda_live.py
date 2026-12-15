"""Live FDA device-recall lookups via openFDA, with a local cache.

Real regulatory data for the fleet's device families: open recalls, reasons,
recalling firm. Cached to fda_recalls.json (24h TTL) so the dashboard stays
fast and works offline after the first fetch.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.fda.gov/device/recall.json"
CACHE = Path(__file__).parent / "fda_recalls.json"
TTL_SECONDS = 24 * 3600

FAMILY_QUERIES = {
    "IntelliVue": 'product_description:"IntelliVue"',
    "Dash": 'product_description:"Dash 3000" product_description:"Dash 4000"',
    "MAC1200": 'product_description:"MAC 1200"',
    "Logiq": 'product_description:"Logiq"',
    "Bear1000": 'product_description:"Bear 1000"',
    "Ohmeda": 'product_description:"Ohmeda"',
}


def _fetch_family(query: str, limit: int = 8) -> list[dict]:
    params = urllib.parse.urlencode(
        {"search": query, "sort": "event_date_initiated:desc", "limit": limit}
    )
    try:
        with urllib.request.urlopen(f"{API}?{params}", timeout=30) as resp:
            results = json.load(resp).get("results", [])
    except Exception:
        return []
    return [
        {
            "date": r.get("event_date_initiated", ""),
            "firm": r.get("recalling_firm", ""),
            "product": (r.get("product_description") or "")[:160],
            "reason": (r.get("reason_for_recall") or "")[:400],
            "status": r.get("recall_status", ""),
        }
        for r in results
    ]


def load_cache() -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    return {}


def get_recalls(family: str, refresh: bool = False) -> dict:
    """Return {fetched_at, recalls: [...]} for a device family."""
    cache = load_cache()
    entry = cache.get(family)
    fresh = entry and (time.time() - entry.get("fetched_at", 0) < TTL_SECONDS)
    if fresh and not refresh:
        return entry
    recalls = _fetch_family(FAMILY_QUERIES.get(family, f'product_description:"{family}"'))
    if not recalls and entry:  # offline: keep stale cache rather than nothing
        return entry
    entry = {"fetched_at": time.time(), "recalls": recalls}
    cache[family] = entry
    CACHE.write_text(json.dumps(cache, indent=1))
    return entry


if __name__ == "__main__":
    for fam in FAMILY_QUERIES:
        e = get_recalls(fam, refresh=True)
        open_n = sum(1 for r in e["recalls"] if r["status"].lower().startswith("open"))
        print(f"{fam:12} {len(e['recalls'])} recent recalls ({open_n} open)")
        time.sleep(0.3)
