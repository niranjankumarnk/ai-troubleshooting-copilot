"""Search archive.org for equipment manuals and download them safely.

The previous implementation ran `f'{keyword} AND mediatype:texts'` and grabbed
the first PDF it found in the first matching item. Archive.org treats that as a
loose token match, so searching "GE MAC 1200 service manual" returned CIA
reading-room documents ahead of the actual manuals -- which is how an unrelated
`cia-rdp68-...` folder ended up in output/.

This module fixes three things:
  * queries the title field, which returns relevant items,
  * ranks candidates and returns them for the user to choose from rather than
    auto-picking the first,
  * downloads with a size cap, a timeout and a PDF sanity check.
"""

import os
import re
import tempfile

import internetarchive as ia
import requests

DEFAULT_MAX_BYTES = 150 * 1024 * 1024  # skip multi-GB scans
DOWNLOAD_TIMEOUT = 60

# Archive.org derives several PDFs per scanned item. The "Additional Text PDF"
# carries an OCR text layer, so preferring it means the ingest pipeline gets real
# text instead of having to OCR every page itself.
_FORMAT_PREFERENCE = ["additional text pdf", "text pdf", "image container pdf", "pdf"]

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text):
    return set(_WORD.findall((text or "").lower()))


def _relevance(query, title):
    """Fraction of the query's words present in the title."""
    query_tokens = _tokens(query)
    if not query_tokens:
        return 0.0
    return len(query_tokens & _tokens(title)) / len(query_tokens)


# Words that describe *any* manual and so carry no identifying signal.
_GENERIC = {
    "service", "manual", "manuals", "user", "users", "owner", "owners",
    "instruction", "instructions", "guide", "repair", "maintenance",
    "technical", "handbook", "operating", "operation", "operators", "operator",
    "reference", "equipment", "pdf",
}

MIN_RELEVANCE = 0.5


def _query_terms(query):
    """Distinctive query words, most identifying first (model numbers kept)."""
    seen, terms = set(), []
    for token in _WORD.findall(query.lower()):
        if token in _GENERIC or token in seen:
            continue
        seen.add(token)
        terms.append(token)
    return terms


def _candidate_queries(query):
    """Search strings from most to least specific.

    Archive.org ANDs the terms of a loose query across full text, so an
    over-specified request ("Datex Ohmeda 7100 anesthesia service manual")
    matches nothing at all. Progressively dropping the least-identifying words
    recovers the real hits; a bare OR query was tried and returned unrelated
    documents, so it is deliberately not used.
    """
    yield f"title:({query}) AND mediatype:texts"

    terms = _query_terms(query)
    for count in range(len(terms), 1, -1):
        # Never drop a token containing a digit -- that is usually the model number.
        subset = terms[:count]
        if len(subset) < len(terms) and any(c.isdigit() for c in terms[count]):
            continue
        yield f"title:({' '.join(subset)}) AND mediatype:texts"

    yield f'"{query}" AND mediatype:texts'
    yield f"{query} AND mediatype:texts"


def search_manuals(query, limit=8):
    """Return ranked candidate items for a free-text equipment query."""
    query = (query or "").strip()
    if not query:
        return []

    best_effort = {}

    for search_query in _candidate_queries(query):
        try:
            hits = list(
                ia.search_items(
                    search_query,
                    fields=["identifier", "title", "year", "downloads"],
                    params={"rows": limit * 3},
                )
            )
        except Exception:  # noqa: BLE001 - try the next strategy
            continue

        candidates = []
        for hit in hits:
            identifier = hit.get("identifier")
            if not identifier:
                continue
            title = (hit.get("title") or identifier).strip()
            candidates.append(
                {
                    "identifier": identifier,
                    "title": title,
                    "year": hit.get("year"),
                    "downloads": int(hit.get("downloads") or 0),
                    "score": _relevance(query, title),
                }
            )
            best_effort.setdefault(identifier, candidates[-1])

        # Only accept results that genuinely resemble the request. Without this
        # the loose fallback happily returns unrelated scanned documents.
        relevant = [c for c in candidates if c["score"] >= MIN_RELEVANCE]
        if relevant:
            relevant.sort(key=lambda c: (-c["score"], -c["downloads"]))
            return relevant[:limit]

    # Nothing cleared the bar; show the closest matches rather than nothing.
    ranked = sorted(best_effort.values(), key=lambda c: (-c["score"], -c["downloads"]))
    return [c for c in ranked if c["score"] > 0][:limit]


def search_related(query, limit=6):
    """Find same-family manuals when the exact model isn't available.

    Deliberately searches the *name* words only (e.g. "IntelliVue") and never a
    bare model number. Model numbers collide across industries -- archive.org
    has no Philips IntelliVue MX850, but it does have the Canon PIXMA MX850, and
    returning a printer manual for a patient monitor would be worse than
    returning nothing.
    """
    query = (query or "").strip()
    if not query:
        return []

    names = [t for t in _query_terms(query) if not any(c.isdigit() for c in t)]
    if not names:
        return []

    try:
        hits = list(
            ia.search_items(
                f"title:({' '.join(names)}) AND mediatype:texts",
                fields=["identifier", "title", "year", "downloads"],
                params={"rows": limit * 3},
            )
        )
    except Exception:  # noqa: BLE001
        return []

    name_tokens = set(names)
    candidates = []
    for hit in hits:
        identifier = hit.get("identifier")
        if not identifier:
            continue
        title = (hit.get("title") or identifier).strip()
        # Require every family word to appear, so "IntelliVue" can't drift.
        if not name_tokens.issubset(_tokens(title)):
            continue
        candidates.append(
            {
                "identifier": identifier,
                "title": title,
                "year": hit.get("year"),
                "downloads": int(hit.get("downloads") or 0),
                "score": _relevance(query, title),
                "related": True,
            }
        )

    candidates.sort(key=lambda c: (-c["score"], -c["downloads"]))
    return candidates[:limit]


def _format_rank(file_format):
    value = (file_format or "").strip().lower()
    return _FORMAT_PREFERENCE.index(value) if value in _FORMAT_PREFERENCE else len(_FORMAT_PREFERENCE)


def list_pdfs(identifier, max_bytes=DEFAULT_MAX_BYTES):
    """List downloadable PDFs in an item, best candidate first."""
    try:
        item = ia.get_item(identifier)
        files = list(item.files)
    except Exception:  # noqa: BLE001
        return []

    pdfs = []
    for entry in files:
        name = entry.get("name", "")
        if not name.lower().endswith(".pdf"):
            continue
        size = int(entry.get("size") or 0)
        if max_bytes and size > max_bytes:
            continue
        pdfs.append(
            {
                "name": name,
                "size": size,
                "format": entry.get("format", ""),
                "url": f"https://archive.org/download/{identifier}/{requests.utils.quote(name)}",
            }
        )

    # Prefer a text-layer PDF; among equals prefer the larger (more complete) file.
    pdfs.sort(key=lambda f: (_format_rank(f["format"]), -f["size"]))
    return pdfs


def download_pdf(url, dest_dir="manuals", filename=None, max_bytes=DEFAULT_MAX_BYTES,
                 progress=None):
    """Stream a PDF to disk, enforcing a size cap and verifying it is a PDF.

    Writes to a temporary file and renames on success so a failed or truncated
    download never leaves a half-written manual behind.
    """
    os.makedirs(dest_dir, exist_ok=True)
    filename = filename or os.path.basename(url.split("?")[0]) or "manual.pdf"
    dest_path = os.path.join(dest_dir, filename)

    with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
        response.raise_for_status()

        declared = int(response.headers.get("Content-Length") or 0)
        if max_bytes and declared > max_bytes:
            raise ValueError(f"File is {declared/1e6:.0f}MB, over the {max_bytes/1e6:.0f}MB limit")

        handle, tmp_path = tempfile.mkstemp(suffix=".pdf", dir=dest_dir)
        written = 0
        try:
            with os.fdopen(handle, "wb") as out:
                for block in response.iter_content(chunk_size=65536):
                    if not block:
                        continue
                    if written == 0 and not block.startswith(b"%PDF"):
                        raise ValueError("Server did not return a PDF")
                    written += len(block)
                    if max_bytes and written > max_bytes:
                        raise ValueError(f"Download exceeded {max_bytes/1e6:.0f}MB limit")
                    out.write(block)
                    if progress and declared:
                        progress(min(written / declared, 1.0))
        except Exception:
            os.unlink(tmp_path)
            raise

        os.replace(tmp_path, dest_path)

    return dest_path


def find_and_download(query, dest_dir="manuals", max_bytes=DEFAULT_MAX_BYTES):
    """Convenience path: best match for a query, downloaded. Returns path or None."""
    for candidate in search_manuals(query, limit=5):
        pdfs = list_pdfs(candidate["identifier"], max_bytes=max_bytes)
        if not pdfs:
            continue
        try:
            return download_pdf(pdfs[0]["url"], dest_dir=dest_dir, filename=pdfs[0]["name"],
                                max_bytes=max_bytes)
        except Exception:  # noqa: BLE001 - try the next candidate
            continue
    return None
