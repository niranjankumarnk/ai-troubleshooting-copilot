"""Pluggable manual-search backends.

Archive.org alone cannot find manuals for current equipment -- it has the
Philips IntelliVue MP-series but nothing for the MX-series, and the only
"MX850" it holds is a Canon printer. These backends widen the net to the open
web while keeping the same result shape, so the app can merge them into one
ranked list.

Backends:
    archive.org   always available, no key
    google        Programmable Search JSON API   GOOGLE_API_KEY + GOOGLE_CSE_ID
    brave         Brave Search API               BRAVE_API_KEY

A backend with no credentials reports itself unavailable and is skipped, so the
app degrades to archive.org rather than erroring.

Every result is normalised to:
    {source, title, url|identifier, snippet, score, related}
`resolve_pdf()` then turns any result into a downloadable
{name, url, size, format} regardless of which backend produced it.
"""

import os
import re
from urllib.parse import unquote, urlparse

import requests
from dotenv import load_dotenv

from manual_catalog import load_catalog, search_catalog
from manual_search import (
    DEFAULT_MAX_BYTES,
    _relevance,
    _query_terms,
    list_pdfs,
    search_manuals,
    search_related,
)

load_dotenv()

REQUEST_TIMEOUT = 20
USER_AGENT = "EquipmentManualAssistant/1.0"

# A hit must look like a manual, not a spec sheet or a parts listing.
_MANUAL_HINTS = ("manual", "service", "maintenance", "repair", "instruction",
                 "handbook", "guide", "technical")


def _looks_like_manual(title, url):
    haystack = f"{title} {url}".lower()
    return any(hint in haystack for hint in _MANUAL_HINTS)


def _filename_from_url(url):
    name = os.path.basename(unquote(urlparse(url).path)) or "manual.pdf"
    name = re.sub(r"[^\w\-. ]+", "_", name)
    return name if name.lower().endswith(".pdf") else f"{name}.pdf"


class SearchBackend:
    name = "base"

    def __init__(self):
        # Set when a search fails, so the app can say *why* a configured backend
        # returned nothing instead of silently showing fewer results.
        self.last_error = None

    def available(self):
        raise NotImplementedError

    def search(self, query, limit=8):
        raise NotImplementedError


def _describe_http_error(response):
    """Pull a useful message out of a Google/Brave error response."""
    try:
        payload = response.json()
    except Exception:  # noqa: BLE001
        return f"HTTP {response.status_code}"

    error = payload.get("error")
    if isinstance(error, dict):
        message = error.get("message", "")
        reason = ""
        for detail in error.get("details", []):
            if isinstance(detail, dict) and detail.get("reason"):
                reason = detail["reason"]
                break
        if "not supported by this API" in message or reason == "CREDENTIALS_MISSING":
            return (
                "the key was rejected. Check that it is a Google Cloud API key "
                "(starts with 'AIza') and that Custom Search API is enabled for "
                "its project"
            )
        if response.status_code == 429 or "quota" in message.lower():
            return "daily quota exhausted (free tier is 100 queries/day)"
        return message or f"HTTP {response.status_code}"
    return f"HTTP {response.status_code}"


class ArchiveOrgBackend(SearchBackend):
    """Archive.org: no credentials, stable direct downloads."""

    name = "archive.org"

    def available(self):
        return True

    def search(self, query, limit=8):
        results = []
        for hit in search_manuals(query, limit=limit):
            results.append({
                "source": self.name,
                "title": hit["title"],
                "identifier": hit["identifier"],
                "url": None,
                "snippet": "",
                "score": hit["score"],
                "related": False,
                "downloads": hit.get("downloads", 0),
            })
        return results

    def search_related(self, query, limit=6):
        return [{
            "source": self.name,
            "title": hit["title"],
            "identifier": hit["identifier"],
            "url": None,
            "snippet": "",
            "score": hit["score"],
            "related": True,
            "downloads": hit.get("downloads", 0),
        } for hit in search_related(query, limit=limit)]


class CatalogBackend(SearchBackend):
    """Local index of a repository that hosts only equipment manuals.

    No API key, no quota, and no false positives from unrelated industries,
    because nothing outside the repository is in the index. Build it with
    `python RAG_PDF/manual_catalog.py --harvest`.
    """

    name = "catalog"

    def available(self):
        return bool(load_catalog())

    def search(self, query, limit=8):
        results = []
        for hit in search_catalog(query, limit=limit):
            results.append({
                "source": self.name,
                "title": hit["title"],
                "identifier": None,
                "url": hit["url"],
                "snippet": f"{hit['category'].replace('_', ' ')} · {hit['kind']} manual",
                "score": hit["score"],
                "related": False,
                "downloads": 0,
            })
        return results


class GoogleCSEBackend(SearchBackend):
    """Google Programmable Search, restricted to PDFs. Free tier: 100 queries/day."""

    name = "google"
    ENDPOINT = "https://www.googleapis.com/customsearch/v1"

    def __init__(self):
        super().__init__()
        self.api_key = os.getenv("GOOGLE_API_KEY")
        self.cse_id = os.getenv("GOOGLE_CSE_ID")

    def available(self):
        return bool(self.api_key and self.cse_id)

    def search(self, query, limit=8):
        if not self.available():
            return []
        self.last_error = None
        params = {
            "key": self.api_key,
            "cx": self.cse_id,
            "q": f"{query} service manual",
            "fileType": "pdf",
            "num": min(limit, 10),  # API caps at 10 per request
        }
        try:
            response = requests.get(self.ENDPOINT, params=params, timeout=REQUEST_TIMEOUT)
            if not response.ok:
                self.last_error = _describe_http_error(response)
                return []
            payload = response.json()
        except Exception as exc:  # noqa: BLE001 - a dead backend must not break the search
            self.last_error = f"{type(exc).__name__}: {exc}"
            return []

        results = []
        for item in payload.get("items", []):
            url = item.get("link", "")
            title = (item.get("title") or _filename_from_url(url)).strip()
            if not url.lower().split("?")[0].endswith(".pdf"):
                continue
            results.append({
                "source": self.name,
                "title": title,
                "identifier": None,
                "url": url,
                "snippet": (item.get("snippet") or "").strip(),
                "score": _relevance(query, f"{title} {url}"),
                "related": False,
                "downloads": 0,
            })
        return results


class BraveBackend(SearchBackend):
    """Brave Search API. Free tier available; no PDF filter, so we filter locally."""

    name = "brave"
    ENDPOINT = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self):
        super().__init__()
        self.api_key = os.getenv("BRAVE_API_KEY")

    def available(self):
        return bool(self.api_key)

    def search(self, query, limit=8):
        if not self.available():
            return []
        self.last_error = None
        headers = {
            "X-Subscription-Token": self.api_key,
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        params = {"q": f"{query} service manual filetype:pdf", "count": min(limit, 20)}
        try:
            response = requests.get(self.ENDPOINT, headers=headers, params=params,
                                    timeout=REQUEST_TIMEOUT)
            if not response.ok:
                self.last_error = _describe_http_error(response)
                return []
            payload = response.json()
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            return []

        results = []
        for item in (payload.get("web", {}) or {}).get("results", []):
            url = item.get("url", "")
            if not url.lower().split("?")[0].endswith(".pdf"):
                continue
            title = (item.get("title") or _filename_from_url(url)).strip()
            results.append({
                "source": self.name,
                "title": title,
                "identifier": None,
                "url": url,
                "snippet": (item.get("description") or "").strip(),
                "score": _relevance(query, f"{title} {url}"),
                "related": False,
                "downloads": 0,
            })
        return results


BACKENDS = [CatalogBackend(), ArchiveOrgBackend(), GoogleCSEBackend(), BraveBackend()]


def available_backends():
    return [b.name for b in BACKENDS if b.available()]


def backend_errors():
    """{backend name: message} for configured backends whose last search failed."""
    return {b.name: b.last_error for b in BACKENDS if b.available() and b.last_error}


def _dedupe_key(result):
    if result.get("identifier"):
        return ("ia", result["identifier"])
    url = (result.get("url") or "").split("?")[0].lower()
    return ("url", url)


def search_all(query, limit=10, min_score=0.5):
    """Search every configured backend and return one merged, ranked list."""
    query = (query or "").strip()
    if not query:
        return []

    collected, seen = [], set()
    for backend in BACKENDS:
        if not backend.available():
            continue
        try:
            hits = backend.search(query, limit=limit)
        except Exception:  # noqa: BLE001
            continue
        for hit in hits:
            key = _dedupe_key(hit)
            if key in seen:
                continue
            seen.add(key)
            collected.append(hit)

    # Web results are noisier than archive.org's, so require both a decent
    # term overlap and something manual-ish in the title or URL.
    filtered = []
    for hit in collected:
        if hit["source"] in ("catalog", "archive.org"):
            filtered.append(hit)
        elif hit["score"] >= min_score and _looks_like_manual(hit["title"], hit.get("url") or ""):
            filtered.append(hit)

    # Prefer archive.org at equal relevance: known-good PDFs, stable URLs.
    source_rank = {"catalog": 0, "archive.org": 1, "google": 2, "brave": 3}
    filtered.sort(key=lambda h: (-h["score"], source_rank.get(h["source"], 9), -h["downloads"]))
    return filtered[:limit]


def search_all_related(query, limit=6):
    """Same-family fallback. Only archive.org supports this reliably."""
    return ArchiveOrgBackend().search_related(query, limit=limit)


def resolve_pdf(result, max_bytes=DEFAULT_MAX_BYTES):
    """Turn any search result into a downloadable {name, url, size, format}."""
    if result.get("identifier"):
        pdfs = list_pdfs(result["identifier"], max_bytes=max_bytes)
        return pdfs[0] if pdfs else None

    url = result.get("url")
    if not url:
        return None

    size, content_type = 0, ""
    try:
        head = requests.head(url, timeout=REQUEST_TIMEOUT, allow_redirects=True,
                             headers={"User-Agent": USER_AGENT})
        if head.ok:
            size = int(head.headers.get("Content-Length") or 0)
            content_type = (head.headers.get("Content-Type") or "").lower()
    except Exception:  # noqa: BLE001 - some hosts reject HEAD; size stays unknown
        pass

    if content_type and "pdf" not in content_type and "octet-stream" not in content_type:
        return None
    if max_bytes and size > max_bytes:
        return None

    return {
        "name": _filename_from_url(url),
        "url": url,
        "size": size,
        "format": result["source"],
    }
