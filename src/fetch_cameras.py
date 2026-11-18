# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Step 1: get the NIMS camera list and keep cold-region cameras linked to a USGS gage.

Output: data/interim/cameras_cold.csv (one row per camera; a gage can have several cameras).
Record fields seen 2026-11-16: camId, nwisId (the gage number), lat, lng, stateAbrv, tz,
createdDate, newestImageDT, hideCam, smallDir (720-px folder), ingest.intr (minutes).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # works with python -I too (2026-11-17)
import http_cache as h  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "interim" / "cameras_cold.csv"
URL = "https://api.waterdata.usgs.gov/nims/v0/cameras"
LAST_WINTER_END = pd.Timestamp("2026-04-30T23:59:59Z")
# cameras found by eye (one-photo-per-camera contact sheet) not to show the river; filled in after review
NOT_RIVER = set()


def main():
    keep = select(pd.json_normalize(h.get_json(URL)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    keep.to_csv(OUT, index=False)
    print(f"Kept {len(keep)} cameras at {keep['nwisId'].nunique()} gages -> {OUT}")
    print("By state:", keep["stateAbrv"].value_counts().head(12).to_dict())
    return 0


def select(cams, last_winter_end=LAST_WINTER_END):
    """The project's camera filters (split out 2026-11-18 so a later winter can reuse them with its own end date)."""
    print(f"All cameras: {len(cams)}")
    cams["lat"] = pd.to_numeric(cams["lat"], errors="coerce")
    cams["lng"] = pd.to_numeric(cams["lng"], errors="coerce")
    cams["createdDate"] = pd.to_datetime(cams["createdDate"], utc=True, errors="coerce")
    cams["nwisId"] = cams["nwisId"].fillna("").astype(str).str.strip()

    # real gage number: 8-15 digits and not a placeholder like 11111111 / 00000000 / 88888888
    has_gage = (cams["nwisId"].str.fullmatch(r"\d{8,15}")
                & ~cams["nwisId"].str.fullmatch(r"(\d)\1+"))
    visible = cams["hideCam"] != True  # noqa: E712  (treat missing as visible)
    cold = (cams["lat"] >= 42) | (cams["stateAbrv"] == "AK")
    old_enough = cams["createdDate"] <= last_winter_end
    # plan: "with images from 2023 on" -> newest image must be after the first winter's start
    recent = pd.to_datetime(cams["newestImageDT"], utc=True, errors="coerce") >= pd.Timestamp("2023-11-01", tz="UTC")
    for name, m in [("linked to a real gage", has_gage), ("not hidden", visible),
                    ("lat>=42 or Alaska", cold), ("created by 2026-04-30", old_enough),
                    ("images since 2023-11", recent)]:
        print(f"  {name:24s}: {m.sum()}")

    # refinement round 2: "..._STANDPIPE" cameras film an instrument standpipe, not the river
    river_view = ~cams["camId"].str.upper().str.endswith("_STANDPIPE") & ~cams["camId"].isin(NOT_RIVER)
    print(f"  {'river view (not standpipe)':24s}: {river_view.sum()}")
    keep = cams[has_gage & visible & cold & old_enough & recent & river_view].copy()
    keep["monitoring_location_id"] = "USGS-" + keep["nwisId"]
    cols = ["camId", "nwisId", "monitoring_location_id", "camName", "stateAbrv", "lat", "lng",
            "tz", "createdDate", "newestImageDT", "ingest.intr", "smallDir"]
    return keep[[c for c in cols if c in keep.columns]].sort_values(["stateAbrv", "camId"])


if __name__ == "__main__":
    sys.exit(main())
