"""Build and search a local catalog of equipment manuals.

Rather than asking a general web search engine about equipment and filtering out
printers and marketing PDFs, this harvests a repository that hosts *only*
equipment manuals and indexes it once. Searching is then local: instant, free,
no API key, no quota, and every hit is a real manual.

Frank's Hospital Workshop publishes a flat static structure:

    equipment.html
      -> equipment/<category>_equipment.html
      -> equipment/<category>_service_manuals.html   <- PDF links live here
      -> equipment/<category>_user_manuals.html

Harvesting walks those pages once and records every PDF. Re-run occasionally to
pick up additions:

    python RAG_PDF/manual_catalog.py --harvest
"""

import argparse
import json
import os
import re
import time
from html import unescape
from urllib.parse import urljoin, urlparse

import requests

CATALOG_PATH = os.path.join("output", "manual_catalog.json")
USER_AGENT = "EquipmentManualAssistant/1.0 (capstone project; contact via repo)"

SOURCES = [
    {
        "name": "frankshospitalworkshop",
        # HTTP only -- this host does not serve HTTPS.
        "base": "http://frankshospitalworkshop.com/",
        "index": "equipment.html",
        "category_pattern": r'href="(equipment/[^"]+_equipment\.html)"',
        "manual_page_suffixes": ["_service_manuals.html", "_user_manuals.html"],
    },
]

REQUEST_DELAY = 0.5  # be a polite guest
TIMEOUT = 25

_LINK = re.compile(r'<a[^>]+href="([^"]+\.pdf)"[^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL)
_TAGS = re.compile(r"<[^>]+>")
_WORD = re.compile(r"[a-z0-9]+")


def _clean(text):
    return re.sub(r"\s+", " ", unescape(_TAGS.sub(" ", text))).strip()


def _get(session, url):
    try:
        response = session.get(url, timeout=TIMEOUT)
        if response.ok:
            return response.text
    except Exception:  # noqa: BLE001 - a dead page shouldn't stop the harvest
        pass
    return ""


# Most links on this site are labelled "Download" -- the equipment name lives in
# the filename instead. Anchor text matching this is treated as uninformative.
_GENERIC_ANCHOR = re.compile(
    r"^(download|open|view|read|click\s*here|here|pdf|link|more|"
    r"(service|user|technical|instruction|operator'?s?|maintenance)?\s*manual)$",
    re.IGNORECASE,
)


def _title_from(link_text, url):
    """Best available name for a manual: the filename unless the anchor is richer."""
    anchor = _clean(link_text)

    name = os.path.basename(urlparse(url).path)
    name = requests.utils.unquote(name).rsplit(".", 1)[0]
    from_filename = re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", name)).strip()

    if not anchor or _GENERIC_ANCHOR.match(anchor) or len(anchor) < 8:
        return from_filename or anchor
    return anchor if len(anchor) >= len(from_filename) else from_filename


def harvest(verbose=True):
    """Walk the configured sources and write a catalog of every manual PDF."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    entries, seen = [], set()

    for source in SOURCES:
        base, name = source["base"], source["name"]
        index_html = _get(session, urljoin(base, source["index"]))
        categories = sorted(set(re.findall(source["category_pattern"], index_html)))
        if verbose:
            print(f"{name}: {len(categories)} categories")

        for category_path in categories:
            stem = category_path[: -len("_equipment.html")]
            category = os.path.basename(stem)

            for suffix in source["manual_page_suffixes"]:
                page_url = urljoin(base, stem + suffix)
                html = _get(session, page_url)
                time.sleep(REQUEST_DELAY)
                if not html:
                    continue

                kind = "service" if "service" in suffix else "user"
                found = 0
                for href, link_text in _LINK.findall(html):
                    pdf_url = urljoin(page_url, href)
                    if pdf_url in seen:
                        continue
                    seen.add(pdf_url)
                    entries.append(
                        {
                            "title": _title_from(link_text, pdf_url),
                            "url": pdf_url,
                            "category": category,
                            "kind": kind,
                            "source": name,
                        }
                    )
                    found += 1

                if verbose and found:
                    print(f"   {category:32} {kind:8} {found:4d} PDFs")

    os.makedirs(os.path.dirname(CATALOG_PATH), exist_ok=True)
    with open(CATALOG_PATH, "w") as fh:
        json.dump(entries, fh, indent=2)

    if verbose:
        service = sum(1 for e in entries if e["kind"] == "service")
        print(f"\nCatalog: {len(entries)} manuals ({service} service) -> {CATALOG_PATH}")
    return entries


_catalog_cache = None


def load_catalog(path=CATALOG_PATH):
    global _catalog_cache
    if _catalog_cache is None:
        if not os.path.isfile(path):
            _catalog_cache = []
        else:
            with open(path) as fh:
                _catalog_cache = json.load(fh)
    return _catalog_cache


# Model names split inconsistently across sources: "HD11" in a query vs "HD 11"
# in a title, "MX850" vs "MX 850". Emitting both the joined and split forms lets
# them match either way.
_ALNUM_BOUNDARY = re.compile(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")


def _tokens(text):
    base = _WORD.findall((text or "").lower())
    tokens = set(base)
    for token in base:
        parts = [p for p in _ALNUM_BOUNDARY.split(token) if p]
        if len(parts) > 1:
            tokens.update(parts)
    # Crude singularisation so "defibrillator" matches the "defibrillators"
    # category and "ventilators" matches "ventilator".
    for token in list(tokens):
        if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
            tokens.add(token[:-1])
    return tokens


def _entry_text(entry):
    """Searchable text for an entry: its title plus its category.

    Titles often omit the device type -- "Nihon Kohden Cardiolife TEC-7100" is a
    defibrillator, but never says so. The category carries that word.
    """
    return f"{entry['title']} {entry.get('category', '').replace('_', ' ')}"


_idf_cache = None


def _idf():
    """Inverse document frequency of every token across catalog titles.

    Plain word-overlap scoring is wrong here: "Philips IntelliVue patient
    monitor" shares two of four words with "GE B30 Patient Monitor", so a naive
    50% overlap ranked a GE monitor as a match for a Philips query. Weighting by
    IDF makes the identifying words ("philips", "intellivue") count far more than
    the device-type words ("patient", "monitor"). A query term that appears
    nowhere in the catalog gets the maximum weight, so an unavailable model
    correctly returns nothing instead of a superficially similar device.
    """
    global _idf_cache
    if _idf_cache is not None:
        return _idf_cache

    catalog = load_catalog()
    total = max(len(catalog), 1)
    document_frequency = {}
    for entry in catalog:
        for token in _tokens(_entry_text(entry)):
            document_frequency[token] = document_frequency.get(token, 0) + 1

    _idf_cache = {
        "total": total,
        "df": document_frequency,
    }
    return _idf_cache


def _weight(token):
    stats = _idf()
    import math

    df = stats["df"].get(token, 0)
    return math.log(1 + stats["total"] / (df + 1))


def search_catalog(query, limit=8, min_score=0.5, min_coverage=0.5):
    """Rank catalog entries against a free-text query, weighting rare terms.

    min_coverage is a plain unweighted floor on how much of the query matched.
    IDF weighting alone lets one very distinctive word carry a hit -- "Siemens
    x-ray" scored 0.77 against a Siemens *ultrasound* manual purely on the
    strength of the brand. Requiring half the query terms to appear as well keeps
    the device type honest.
    """
    catalog = load_catalog()
    query_tokens = _tokens(query)
    if not catalog or not query_tokens:
        return []

    weights = {token: _weight(token) for token in query_tokens}
    total_weight = sum(weights.values()) or 1.0

    # The most identifying query word that the catalog actually contains --
    # usually the brand. Requiring it stops "Siemens x-ray" matching an Agfa
    # x-ray on the strength of "x" and "ray" alone. Terms the catalog has never
    # seen (an unstocked model number) can't be required, but they carry maximum
    # weight in the denominator, so a query for a device we don't hold still
    # scores near zero rather than surfacing a different brand.
    known = {t: w for t, w in weights.items() if _idf()["df"].get(t)}
    key_term = max(known, key=known.get) if known else None

    results = []
    for entry in catalog:
        title_tokens = _tokens(_entry_text(entry))
        matched = query_tokens & title_tokens
        if not matched or (key_term is not None and key_term not in matched):
            continue
        if len(matched) / len(query_tokens) < min_coverage:
            continue
        score = sum(weights[token] for token in matched) / total_weight
        if score < min_score:
            continue
        # A service manual is what a technician actually wants.
        if entry["kind"] == "service":
            score = min(score + 0.05, 1.0)
        results.append({**entry, "score": round(score, 3)})

    results.sort(key=lambda e: (-e["score"], e["kind"] != "service"))
    return results[:limit]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvest", action="store_true", help="rebuild the catalog")
    parser.add_argument("--search", metavar="QUERY", help="search the existing catalog")
    args = parser.parse_args()

    if args.harvest:
        harvest()
    if args.search:
        for hit in search_catalog(args.search):
            print(f"  [{hit['score']:.2f}] ({hit['kind']}) {hit['title'][:66]}")
            print(f"          {hit['url'][:96]}")
    if not args.harvest and not args.search:
        parser.print_help()
