# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Steps 3-4: one row per field visit, then count visits at camera gages (Gate G1a).

Inputs:  data/interim/field_measurements_raw.csv, data/interim/cameras_cold.csv
Outputs: data/interim/visits.csv              (all deduplicated visits)
         data/interim/visits_at_cameras.csv   (visit x camera rows, visit after camera install)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data" / "interim"
LABELS = {"Ice - Cover": "ice", "Clear": "open", "Ice - Shore": "shore", "Ice - Anchor": "anchor"}
MAX_SPAN_MIN = 120  # same order as the +-60 min photo window


def record_times(df):
    """`time` is the date; `time_of_day` is the UTC clock time. Missing clock time -> NaT."""
    # keep the offset ("15:36:30+00:00") so a non-UTC offset would be converted, not ignored
    tod = df["time_of_day"].astype("string")
    return pd.to_datetime(df["time"].astype(str) + "T" + tod, utc=True, errors="coerce",
                          format="ISO8601")


def build_visits(raw):
    raw = raw.copy()
    raw["t"] = record_times(raw)
    g = raw.groupby("field_visit_id")
    visits = pd.DataFrame({
        "monitoring_location_id": g["monitoring_location_id"].first(),
        "n_sites": g["monitoring_location_id"].nunique(),
        "n_records": g.size(),
        "n_conditions": g["control_condition"].nunique(),
        "control_condition": g["control_condition"].first(),
        "n_timed": g["t"].count(),
        "visit_time_utc": g["t"].median(),           # middle of the visit's readings
        "t_first": g["t"].min(),                     # crew is on site roughly t_first..t_last
        "t_last": g["t"].max(),
        "visit_span_min": (g["t"].max() - g["t"].min()).dt.total_seconds() / 60,
        "winter": g["winter"].first(),
    }).reset_index()
    n0 = len(visits)
    conflict = (visits["n_conditions"] > 1) | (visits["n_sites"] > 1)
    no_time = visits["n_timed"] == 0
    print(f"Visits: {n0}; dropped {conflict.sum()} with conflicting condition/site, "
          f"{(no_time & ~conflict).sum()} with no clock time")
    visits = visits[~conflict & ~no_time].copy()
    long_span = visits["visit_span_min"] > MAX_SPAN_MIN
    print(f"Dropped {long_span.sum()} visits whose readings span > {MAX_SPAN_MIN} min "
          f"(one 'visit time' is meaningless for them)")
    visits = visits[~long_span].copy()
    visits["label"] = visits["control_condition"].map(LABELS)
    visits["month"] = visits["visit_time_utc"].dt.month  # needed to study the season shortcut
    return visits.drop(columns=["n_sites", "n_conditions", "n_timed"])


NON_INFORMATIVE = {"Unspecifed", "Unspecified"}  # USGS spells it "Unspecifed"


def conflicting_visits(site_records):
    """Visits whose records name more than one real condition (e.g. Clear + Debris)."""
    s = site_records.dropna(subset=["control_condition"])
    s = s[~s["control_condition"].isin(NON_INFORMATIVE)]
    n = s.groupby("field_visit_id")["control_condition"].nunique()
    return set(n[n > 1].index)


def is_local_midnight(times_utc, tz_names):
    """True where the UTC time is exactly 00:00:00 in the camera's local time zone."""
    out, bad_tz = [], set()
    for t, tz in zip(times_utc, tz_names):
        utc_mid = t.hour == 0 and t.minute == 0 and t.second == 0
        try:
            lt = t.tz_convert(tz)
            out.append(utc_mid or (lt.hour == 0 and lt.minute == 0 and lt.second == 0))
        except Exception:
            bad_tz.add(str(tz))
            out.append(utc_mid)
    if bad_tz:
        print(f"WARNING: unknown time zones (only the UTC-midnight check applied): {sorted(bad_tz)}")
    return pd.Series(out, index=times_utc.index)


def main():
    raw = pd.read_csv(INTERIM / "field_measurements_raw.csv", dtype=str)
    cams = pd.read_csv(INTERIM / "cameras_cold.csv", dtype={"nwisId": str})
    cams["createdDate"] = pd.to_datetime(cams["createdDate"], utc=True)

    visits = build_visits(raw)
    site_file = INTERIM / "site_records.csv"
    if site_file.exists():
        bad = conflicting_visits(pd.read_csv(site_file, dtype=str))
        before = len(visits)
        visits = visits[~visits["field_visit_id"].isin(bad)]
        print(f"Dropped {before - len(visits)} visits whose other records name a different "
              f"condition ({len(bad)} conflicting visits at camera gages)")
    else:
        print("site_records.csv missing: conflict check limited to ice/clear records")
    visits.to_csv(INTERIM / "visits.csv", index=False)
    print("All visits by label:", visits["label"].value_counts().to_dict())

    cams["newestImageDT"] = pd.to_datetime(cams["newestImageDT"], utc=True, errors="coerce")
    vc = visits.merge(cams[["camId", "monitoring_location_id", "stateAbrv", "tz", "createdDate",
                            "newestImageDT", "ingest.intr"]], on="monitoring_location_id")
    n = len(vc)
    # camera must exist at the visit and still have produced images afterwards
    vc = vc[(vc["visit_time_utc"] >= vc["createdDate"]) & (vc["visit_time_utc"] <= vc["newestImageDT"])]
    print(f"Kept {len(vc)}/{n} visit-camera rows inside each camera's image period")
    midnight = is_local_midnight(vc["visit_time_utc"], vc["tz"])
    print(f"Dropped {midnight.sum()} visit-camera rows at exactly local midnight (placeholder times)")
    vc = vc[~midnight]
    vc.to_csv(INTERIM / "visits_at_cameras.csv", index=False)

    one = vc.drop_duplicates("field_visit_id")  # count visits, not visit x camera rows
    print(f"\n=== Gate G1a: visits at camera gages (after camera install) ===")
    print(f"visits: {len(one)}  gages: {one['monitoring_location_id'].nunique()}  "
          f"visit-camera rows: {len(vc)}")
    print(pd.crosstab(one["label"], one["winter"], margins=True).to_string())
    print("\nIce-Cover visits by state:", one[one.label == "ice"]["stateAbrv"].value_counts().head(10).to_dict())
    print("Gages with >=1 ice visit:", one[one.label == "ice"]["monitoring_location_id"].nunique())
    return 0


if __name__ == "__main__":
    sys.exit(main())
