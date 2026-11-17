# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Refinement: download ALL field-measurement records at camera gages (no condition filter).

Why: the condition-filtered pull can't see a visit whose other records say e.g. "Debris -
Moderate", so it can't detect conflicting visits. This pull also gives the full
control_condition vocabulary and the month/day fields (null month/day = placeholder date).
Output: data/interim/site_records.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # works with python -I too (2026-11-17)
import http_cache as h  # noqa: E402
from fetch_field_measurements import BASES, WINTERS, fetch_all

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data" / "interim"
CHUNK = 100
PROPS = ("monitoring_location_id,field_visit_id,time,time_of_day,month,day,control_condition,"
         "reading_type,parameter_code,approval_status")


def main():
    cams = pd.read_csv(INTERIM / "cameras_cold.csv", dtype=str)
    sites = sorted(cams["monitoring_location_id"].unique())
    rows = []
    for winter, t in WINTERS.items():
        for i in range(0, len(sites), CHUNK):
            chunk = sites[i:i + CHUNK]
            params = {"f": "json", "limit": 50000, "monitoring_location_id": ",".join(chunk),
                      "time": t, "skipGeometry": "true", "properties": PROPS}
            try:
                recs = list(fetch_all(BASES[0], params))
            except RuntimeError as e:
                if "HTTP 404" not in str(e):
                    raise
                recs = list(fetch_all(BASES[1], params))  # v1 missing -> fall back to v0
            for r in recs:
                r["winter"] = winter
            rows.extend(recs)
            print(f"{winter} sites {i + 1}-{i + len(chunk)}: {len(recs)} records", flush=True)
    df = pd.DataFrame(rows).drop_duplicates()  # API returns some identical records twice
    df.to_csv(INTERIM / "site_records.csv", index=False)
    print(f"\nWrote {len(df)} records at {df['monitoring_location_id'].nunique()} gages")
    print("control_condition vocabulary:")
    print(df["control_condition"].value_counts(dropna=False).to_string())
    print("null month or day (placeholder dates):", (df["month"].isna() | df["day"].isna()).sum())
    return 0


if __name__ == "__main__":
    sys.exit(main())
