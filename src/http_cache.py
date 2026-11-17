# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Polite, cached HTTP GET used by every data script.

Rules it enforces (from docs/plan.md):
- every response is saved to data/raw/cache/ so nothing is downloaded twice;
- one request at a time, with a pause between requests;
- on HTTP 429 wait for Retry-After, then retry; retry a few times on 5xx errors;
- the USGS key goes in the X-Api-Key header, and only to api.waterdata.usgs.gov.
"""
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.parse import urlencode, urlparse

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "cache"
load_dotenv(PROJECT_ROOT / ".env")

_session = requests.Session()
_session.headers["User-Agent"] = "student-river-ice-research/0.1 (python-requests)"
_last_request_time = 0.0


def _cache_path(url, params):
    """Cache file name = hash of the full URL, so the same request maps to the same file."""
    full = url + ("?" + urlencode(sorted(params.items()), doseq=True) if params else "")
    digest = hashlib.sha256(full.encode()).hexdigest()[:24]
    host = urlparse(url).netloc.replace(":", "_")
    return CACHE_DIR / host / f"{digest}.bin", full


def _retry_after_seconds(value, default=60):
    """Retry-After can be seconds ("120") or an HTTP date; fall back to 60 s if unreadable."""
    if not value:
        return default
    try:
        return max(0, int(value))
    except ValueError:
        pass
    try:
        from email.utils import parsedate_to_datetime
        return max(0, int(parsedate_to_datetime(value).timestamp() - time.time()))
    except (TypeError, ValueError):
        return default


def get(url, params=None, pause=1.0, use_cache=True, max_tries=6):
    """Return the response body (bytes) for url+params, from cache if we already have it."""
    global _last_request_time
    params = params or {}
    path, full = _cache_path(url, params)
    if use_cache and path.exists():
        return path.read_bytes()

    headers = {}
    if urlparse(url).netloc == "api.waterdata.usgs.gov":
        key = os.environ.get("USGS_API_KEY", "").strip()
        if key:
            headers["X-Api-Key"] = key

    for attempt in range(1, max_tries + 1):
        wait = pause - (time.time() - _last_request_time)
        if wait > 0:
            time.sleep(wait)
        try:
            r = _session.get(url, params=params, headers=headers, timeout=120)
        except requests.RequestException as e:
            print(f"  network error ({e.__class__.__name__}), retry {attempt}/{max_tries}")
            time.sleep(10 * attempt)
            continue
        finally:
            _last_request_time = time.time()

        if r.status_code == 200:
            if use_cache:  # images are saved by the caller instead, so don't store them twice
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix + ".part")
                tmp.write_bytes(r.content)
                os.replace(tmp, path)                       # atomic: never a half-written cache file
                # small sidecar so a human can see what each cache file is
                path.with_suffix(".url.txt").write_text(full)
            return r.content
        if r.status_code == 429:
            delay = _retry_after_seconds(r.headers.get("Retry-After"))
            print(f"  HTTP 429 rate limit: waiting {delay} s")
            time.sleep(delay + 1)
            continue
        if r.status_code >= 500 or r.status_code == 503:
            print(f"  HTTP {r.status_code}, retry {attempt}/{max_tries}")
            time.sleep(10 * attempt)
            continue
        # 4xx other than 429: a real error in our request, don't retry
        raise RuntimeError(f"HTTP {r.status_code} for {full}\n{r.text[:500]}")
    raise RuntimeError(f"Gave up after {max_tries} tries: {full}")


def get_json(url, params=None, **kw):
    return json.loads(get(url, params, **kw))
