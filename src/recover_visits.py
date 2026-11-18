# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""Recover labelled visits that the "camera must be registered before the visit" rule threw away.

build_visits.py (and external_winter.py) kept a visit only if visit_time >= the camera's NIMS createdDate. That date
turned out to be a poor proxy for "the camera was taking photos": 459 ice/clear visits in 2023-26 and 432 in 2022-23
fell before it. Here the photo bucket itself decides: a recovered visit is kept only if pair_images finds crew-free
frames for it, with every other project rule unchanged (conflicts, spans > 120 min, midnight placeholders, image
period end, crew windows of ALL visits at the gage, QC, crops, one frame per gage per day). Days already used in the
project (same gage, same local... UTC day as an existing labelled photo) are excluded, so every recovered photo is new.

Writes data/recovered/table.csv (+ crops); nothing in the existing data or results is changed. No model is run here.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_visits as bv  # noqa: E402
import make_splits as ms  # noqa: E402
import pair_images as pi  # noqa: E402
import qc_images as qi  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "recovered"
IMG, CROPS = OUT / "images", OUT / "crops"


def all_visits():
    vproj = pd.read_csv(ROOT / "data" / "interim" / "visits.csv")
    raw22 = pd.read_csv(ROOT / "data" / "external_2022_23" / "field_measurements_raw.csv", dtype=str)
    v22 = bv.build_visits(raw22)
    sr22 = pd.read_csv(ROOT / "data" / "external_2022_23" / "site_records.csv", dtype=str)
    v22 = v22[~v22.field_visit_id.isin(bv.conflicting_visits(sr22))]
    v = pd.concat([vproj, v22], ignore_index=True)
    for c in ("visit_time_utc", "t_first", "t_last"):
        v[c] = pd.to_datetime(v[c], utc=True, format="ISO8601")
    return v


def main():
    for d in (OUT, IMG, CROPS):
        d.mkdir(parents=True, exist_ok=True)
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv", dtype={"nwisId": str})
    cams["createdDate"] = pd.to_datetime(cams.createdDate, utc=True)
    cams["newestImageDT"] = pd.to_datetime(cams.newestImageDT, utc=True, errors="coerce")
    v = all_visits()
    vc = v.merge(cams[["camId", "monitoring_location_id", "stateAbrv", "tz", "createdDate", "newestImageDT",
                       "ingest.intr"]], on="monitoring_location_id")
    vc = vc[vc.visit_time_utc <= vc.newestImageDT]
    vc = vc[~bv.is_local_midnight(vc.visit_time_utc, vc.tz)]
    windows_all = vc.copy()                                # crew windows from EVERY visit at the gage
    target = vc[(vc.visit_time_utc < vc.createdDate) & vc.label.isin(["ice", "open"])]
    print(f"visits before camera createdDate: {target.field_visit_id.nunique()} "
          f"({target.drop_duplicates('field_visit_id').label.value_counts().to_dict()})")
    # pair with the project's own function, but crew windows from all visits at the gage
    w = pi.crew_windows(windows_all)
    rows = []
    for r in target.rename(columns={"ingest.intr": "interval_min"}).itertuples(index=False):
        cands = pi.candidates(r.camId, r.t_first, r.t_last, r.interval_min)
        cands = [c for c in cands if not any(a <= c[1] <= b for a, b in w.get(r.monitoring_location_id, []))]
        if not cands:
            continue
        k, t, gap, size = min(cands, key=lambda c: abs(c[2]))
        rows.append({"field_visit_id": r.field_visit_id, "site": r.monitoring_location_id, "camera": r.camId,
                     "state": r.stateAbrv, "winter": r.winter, "visit_time_utc": r.visit_time_utc,
                     "control_condition": r.control_condition, "label": r.label, "image_key": k,
                     "image_time_utc": t, "gap_min": round(gap, 2), "month": r.visit_time_utc.month})
    p = pd.DataFrame(rows)
    p["abs_gap"] = p.gap_min.abs()
    p = p.sort_values("abs_gap").drop_duplicates("field_visit_id").drop(columns="abs_gap")
    print(f"paired: {len(p)} visits ({p.label.value_counts().to_dict()})")
    pi.IMG_DIR = IMG
    pi.download(p.image_key.tolist())
    q = []
    for key in p.image_key:
        src = IMG / key
        if not src.exists():
            q.append({"qc_fail": "missing"})
            continue
        crop, met = qi.measure(src, qi.crop_px_for(key), qi.bottom_px_for(key))
        if crop is not None:
            (CROPS / key).parent.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(CROPS / key))
        met["qc_fail"] = qi.flag(met)
        q.append(met)
    p = pd.concat([p.reset_index(drop=True), pd.DataFrame(q)], axis=1)
    p["qc_pass"] = p.qc_fail.fillna("") == ""
    p.to_csv(OUT / "manifest_qc.csv", index=False)
    d = ms.one_per_gage_day(p[p.qc_pass])
    # never reuse a gage-day already in the project or the 2022-23 test
    s = pd.read_csv(ROOT / "results" / "splits.csv")
    e = pd.read_csv(ROOT / "data" / "external_2022_23" / "table.csv")
    used = set(zip(pd.concat([s.site, e.site]),
                   pd.to_datetime(pd.concat([s.visit_time_utc, e.visit_time_utc]), utc=True, format="ISO8601").dt.date))
    d = d[[(a, b) not in used for a, b in zip(d.site, pd.to_datetime(d.visit_time_utc, utc=True).dt.date)]]
    dev_sites, test_sites = set(s[s.split == "dev"].site), set(s[s.split == "test"].site)
    d["river"] = np.where(d.site.isin(test_sites), "locked-test river",
                          np.where(d.site.isin(dev_sites), "dev river", "river new to the project"))
    d["y"] = (d.label == "ice").astype(int)
    d.to_csv(OUT / "table.csv", index=False)
    print(pd.crosstab([d.winter, d.river], d.label, margins=True).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
