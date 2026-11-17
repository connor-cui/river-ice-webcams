# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Step 2: download USGS field-measurement records that carry an ice or clear control condition.

One query per (control_condition, winter, region). Every page is cached by http_cache,
so re-running costs no requests. Output: data/interim/field_measurements_raw.csv
(one row per record; a visit has several records, deduplicated in build_visits.py).

Notes learned from the API (2026-11-16 probe):
- /ogcapi/v1/ works; paging is by the rel="next" link (opaque cursor).
- `time` holds only the DATE; the UTC clock time is in `time_of_day` (e.g. "15:36:30+00:00").
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # works with python -I too (2026-11-17)
import http_cache as h  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "interim" / "field_measurements_raw.csv"

BASES = [
    "https://api.waterdata.usgs.gov/ogcapi/v1/collections/field-measurements/items",
    "https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/items",  # fallback
]
CONDITIONS = ["Ice - Cover", "Ice - Shore", "Ice - Anchor", "Clear"]
# November-April only, so "clear" photos are winter photos (no season shortcut)
WINTERS = {
    "2023-24": "2023-11-01T00:00:00Z/2024-04-30T23:59:59Z",
    "2024-25": "2024-11-01T00:00:00Z/2025-04-30T23:59:59Z",
    "2025-26": "2025-11-01T00:00:00Z/2026-04-30T23:59:59Z",
}
REGIONS = {
    "conus_north": "-125,42,-66,49.5",  # lower 48 at latitude >= 42
    "alaska": "-180,51,-129,72",
}
PROPERTIES = ",".join([
    "monitoring_location_id", "field_visit_id", "time", "time_of_day", "control_condition",
    "reading_type", "parameter_code", "approval_status", "measurement_rated",
])


def fetch_all(base, params):
    """Yield every feature, following rel=next links until there are none."""
    data = h.get_json(base, params)
    while True:
        for f in data.get("features", []):
            yield f["properties"]
        nxt = [l["href"] for l in data.get("links", []) if l.get("rel") == "next"]
        if not nxt or not data.get("features"):
            break
        data = h.get_json(nxt[0])  # next link already contains all query params


def main():
    rows = []
    base = BASES[0]
    for cond in CONDITIONS:
        for winter, t in WINTERS.items():
            for region, bbox in REGIONS.items():
                params = {"f": "json", "limit": 50000, "control_condition": cond, "time": t,
                          "bbox": bbox, "skipGeometry": "true", "properties": PROPERTIES}
                try:
                    recs = list(fetch_all(base, params))
                except RuntimeError as e:
                    if "HTTP 404" in str(e) and base == BASES[0]:
                        print("v1 returned 404, falling back to v0")
                        base = BASES[1]
                        recs = list(fetch_all(base, params))
                    else:
                        raise
                for r in recs:
                    r["query_condition"], r["winter"], r["region"] = cond, winter, region
                rows.extend(recs)
                print(f"{cond:12s} {winter} {region:12s} {len(recs):6d} records", flush=True)

    df = pd.DataFrame(rows)
    n = len(df)
    df = df.drop_duplicates()  # the API returns some identical records twice
    print(f"Dropped {n - len(df)} exact duplicate records")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nWrote {len(df)} records to {OUT}")
    print("control_condition values seen:", df["control_condition"].value_counts(dropna=False).to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
