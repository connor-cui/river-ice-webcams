# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Collect EXTRA crew-free frames for every labelled photo (for the multi-frame experiment).

For each labelled image (dev + locked test from results/splits.csv, and the 2022-23 external table) take the same
visit's crew-free windows (pair_images.candidates: 45-80 min before the first reading, 20-80 min after the last),
drop frames inside ANY visit's crew window at that gage (pair_images.crew_windows), and keep up to MAX_EXTRA frames
closest in time to the readings, excluding the original frame. Each is downloaded, cropped and QC'd with exactly the
project's rules (qc_images.measure / flag); failing frames are dropped.

Writes data/extra_frames/frames.csv (image_key, extra_key, gap_min, qc_pass) and crops in data/extra_frames/crops/.
Data only: no model is run here. Test and 2022-23 frames are collected now but only used at the final confirmation.
"""
import sys
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_visits as bv  # noqa: E402
import http_cache as h  # noqa: E402
import pair_images as pi  # noqa: E402
import qc_images as qi  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "extra_frames"
RAW, CROPS = OUT / "raw", OUT / "crops"
MAX_EXTRA = 4


def visit_tables():
    """t_first / t_last / camera interval for every labelled visit, project winters + 2022-23."""
    vc = pd.read_csv(ROOT / "data" / "interim" / "visits_at_cameras.csv")
    ext = ROOT / "data" / "external_2022_23"
    raw = pd.read_csv(ext / "field_measurements_raw.csv", dtype=str)
    v22 = bv.build_visits(raw)
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv")
    v22 = v22.merge(cams[["camId", "monitoring_location_id", "ingest.intr"]], on="monitoring_location_id")
    allv = pd.concat([vc, v22], ignore_index=True)
    for c in ("t_first", "t_last"):
        allv[c] = pd.to_datetime(allv[c], utc=True, format="ISO8601")
    return allv


def labelled():
    s = pd.read_csv(ROOT / "results" / "splits.csv")[["image_key", "field_visit_id", "site", "camera", "split"]]
    e = pd.read_csv(ROOT / "data" / "external_2022_23" / "table.csv")[["image_key", "field_visit_id", "site", "camera"]]
    e["split"] = "external_2022_23"
    return pd.concat([s, e], ignore_index=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    CROPS.mkdir(parents=True, exist_ok=True)
    allv = visit_tables()
    windows = pi.crew_windows(allv)
    vinfo = allv.drop_duplicates(["field_visit_id", "camId"]).set_index(["field_visit_id", "camId"])
    lab = labelled()
    rows = []
    for r in tqdm(lab.itertuples(index=False), total=len(lab), desc="frames"):
        try:
            v = vinfo.loc[(r.field_visit_id, r.camera)]
        except KeyError:
            continue
        cands = pi.candidates(r.camera, v.t_first, v.t_last, v["ingest.intr"])
        busy = windows.get(r.site, [])
        cands = [c for c in cands if not any(a <= c[1] <= b for a, b in busy) and c[0] != r.image_key]
        for k, t, gap, size in sorted(cands, key=lambda c: abs(c[2]))[:MAX_EXTRA]:
            rows.append({"image_key": r.image_key, "split": r.split, "extra_key": k, "gap_min": round(gap, 2)})
    f = pd.DataFrame(rows)
    print(f"{len(f)} extra frames for {f.image_key.nunique()} of {len(lab)} labelled images")
    pi.IMG_DIR = RAW
    pi.download(sorted(set(f.extra_key)))
    qc = {}
    for k in tqdm(sorted(set(f.extra_key)), desc="qc"):
        src = RAW / k
        if not src.exists():
            qc[k] = False
            continue
        crop, met = qi.measure(src, qi.crop_px_for(k), qi.bottom_px_for(k))
        ok = crop is not None and qi.flag(met) in ("", None)
        if ok:
            dest = CROPS / k
            dest.parent.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(dest))
        qc[k] = ok
    f["qc_pass"] = f.extra_key.map(qc)
    f.to_csv(OUT / "frames.csv", index=False)
    print(f.groupby("split").agg(images=("image_key", "nunique"), frames=("extra_key", "size"),
                                 passing=("qc_pass", "sum")).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
