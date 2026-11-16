# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Check that the USGS API key can be found, without ever printing it.

Usage (from the project folder):
    .venv\\Scripts\\python.exe src\\check_api_key.py          # local check only, no internet
    .venv\\Scripts\\python.exe src\\check_api_key.py --ping   # also one request to the API front page

The --ping request asks only for the API's landing page (no river data) and
prints the rate-limit headers, so we learn the real hourly limit for a keyed user.
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Landing pages to try: the newer v1 path first, then v0 (see docs/plan.md)
LANDING_URLS = [
    "https://api.waterdata.usgs.gov/ogcapi/v1/",
    "https://api.waterdata.usgs.gov/ogcapi/v0/",
]


def get_key():
    """Return the key from the environment, or from .env if it isn't set there."""
    load_dotenv(PROJECT_ROOT / ".env")  # does nothing if .env is missing
    return os.environ.get("USGS_API_KEY", "").strip()


def ping(key):
    """Make one keyed request to the landing page and show the rate-limit headers."""
    import requests

    for url in LANDING_URLS:
        # Key goes in a header, not the URL, so it never appears in logs
        r = requests.get(url, headers={"X-Api-Key": key}, params={"f": "json"}, timeout=30)
        print(f"GET {url} -> HTTP {r.status_code}")
        if r.status_code == 404:
            continue  # this API version path doesn't exist; try the next one
        for name in ("X-RateLimit-Limit", "X-RateLimit-Remaining", "Retry-After"):
            if name in r.headers:
                print(f"  {name}: {r.headers[name]}")
        if r.status_code == 403:
            print("  403 usually means the key was rejected: check for a typo or extra spaces.")
        return r.status_code == 200
    return False


def main():
    key = get_key()
    if not key:
        print("USGS_API_KEY not found. Set it with setx (then reopen the terminal) or put it in .env.")
        return 1
    print(f"Key found ({len(key)} characters). Value not shown on purpose.")
    if "--ping" in sys.argv:
        return 0 if ping(key) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
