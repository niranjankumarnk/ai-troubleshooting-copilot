"""Real device-identity lookups: AccessGUDID data via openFDA's UDI endpoint.

Gives the digital twin real UDI-DIs, company names, and model identifiers for
each device family. Cached like fda_live (24h TTL).
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.fda.gov/device/udi.json"
CACHE = Path(__file__).parent / "gudid_identity.json"
TTL_SECONDS = 24 * 3600

FAMILY_QUERIES = {
    "IntelliVue": 'brand_name:"IntelliVue"',
    "Dash": 'brand_name:"Dash 4000" brand_name:"Dash 3000"',
    "MAC1200": 'brand_name:"MAC 1200"',
    "Logiq": 'brand_name:"LOGIQ"',
    "Bear1000": 'brand_name:"Bear"',
    "Ohmeda": 'brand_name:"Ohmeda"',
}


def _fetch(query: str, limit: int = 3) -> list[dict]:
    params = urllib.parse.urlencode({"search": query, "limit": limit})
    try:
        with urllib.request.urlopen(f"{API}?{params}", timeout=30) as resp:
            results = json.load(resp).get("results", [])
    except Exception:
        return []
    out = []
    for r in results:
        ids = (r.get("identifiers") or [{}])[0]
        out.append(
            {
                "brand_name": r.get("brand_name", ""),
                "company": r.get("company_name", ""),
                "model": r.get("version_or_model_number", ""),
                "udi_di": ids.get("id", ""),
                "issuing_agency": ids.get("issuing_agency", ""),
            }
        )
    return out


def get_identity(family: str, refresh: bool = False) -> dict:
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    entry = cache.get(family)
    if entry and (time.time() - entry.get("fetched_at", 0) < TTL_SECONDS) and not refresh:
        return entry
    records = _fetch(FAMILY_QUERIES.get(family, f'brand_name:"{family}"'))
    if not records and entry:
        return entry
    entry = {"fetched_at": time.time(), "records": records}
    cache[family] = entry
    CACHE.write_text(json.dumps(cache, indent=1))
    return entry


if __name__ == "__main__":
    for fam in FAMILY_QUERIES:
        e = get_identity(fam, refresh=True)
        first = e["records"][0] if e["records"] else {}
        print(f"{fam:12} {len(e['records'])} records | {first.get('company','-')[:40]} | UDI-DI {first.get('udi_di','-')}")
        time.sleep(0.3)
