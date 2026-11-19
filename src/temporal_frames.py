# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""Window frames for the temporal-context experiment (docs/temporal_protocol.md). DEV PHOTOS ONLY. Data only:
no model is run here, and no label is attached to any window frame.

For each dev photo: on days d-1, d+1 (T1) and d-7, d+7 (placebo), where d is the visit's local day, take the frame
closest to 12:00 local (camera time zone), within +-30 min, after dropping frames inside any visit's crew window at
that gage. No day-d frame (crew traces). Then download, crop and QC each one with the project's rules.

  python src/temporal_frames.py           -> data/temporal/frames.csv, data/temporal/crops/
  python src/temporal_frames.py --list    (list only, no downloads; prints counts)
"""
import sys
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extra_frames as xf  # noqa: E402
import pair_images as pi  # noqa: E402
import qc_images as qi  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "temporal"
RAW, CROPS = OUT / "raw", OUT / "crops"
DAYS, HOURS, TOL_MIN = (-7, -1, 1, 7), (12,), 30


def dev_photos():
    s = pd.read_csv(ROOT / "results" / "splits.csv")
    d = s[s.split == "dev"][["image_key", "field_visit_id", "site", "camera", "visit_time_utc"]].copy()
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv")[["camId", "tz", "ingest.intr"]]
    d = d.merge(cams.rename(columns={"ingest.intr": "interval_min"}), left_on="camera", right_on="camId", how="left")
    assert d.tz.notna().all(), "camera without a time zone"
    d["visit_time_utc"] = pd.to_datetime(d.visit_time_utc, utc=True, format="ISO8601")
    return d


def targets(r):
    day = r.visit_time_utc.tz_convert(r.tz).tz_localize(None).normalize()   # local calendar day, wall clock
    out = []
    for off in DAYS:
        for hr in HOURS:
            t_local = day + pd.Timedelta(days=off, hours=hr)                    # wall-clock time, then localise
            out.append((off, hr, t_local.tz_localize(r.tz, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")))
    return out


def select(d, windows):
    rows = []
    for r in tqdm(d.itertuples(index=False), total=len(d), desc="listing"):
        tol = pd.Timedelta(minutes=TOL_MIN)
        busy = windows.get(r.site, [])
        for off, hr, t in targets(r):
            frames = pi.list_window(r.camera, t - tol, t + tol, r.interval_min)
            near = [(k, ft) for k, ft, _ in frames if abs(ft - t) <= tol and not any(a <= ft <= b for a, b in busy)]
            if not near:
                continue
            k, ft = min(near, key=lambda c: abs(c[1] - t))
            if k == r.image_key:
                continue
            rows.append({"image_key": r.image_key, "frame_key": k, "day_offset": off, "target_hour": hr,
                         "frame_time_utc": ft, "dt_min": round((ft - t).total_seconds() / 60, 1)})
    return pd.DataFrame(rows).drop_duplicates(["image_key", "frame_key"])


def main():
    d = dev_photos()
    windows = pi.crew_windows(xf.visit_tables())
    f = select(d, windows)
    print(f"{len(f)} window frames for {f.image_key.nunique()} of {len(d)} dev photos;",
          f.groupby("day_offset").size().to_dict())
    if "--list" in sys.argv:
        return 0
    RAW.mkdir(parents=True, exist_ok=True)
    CROPS.mkdir(parents=True, exist_ok=True)
    pi.IMG_DIR = RAW
    pi.download(sorted(set(f.frame_key)))
    qc = {}
    for k in tqdm(sorted(set(f.frame_key)), desc="qc"):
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
    f["qc_pass"] = f.frame_key.map(qc)
    f.to_csv(OUT / "frames.csv", index=False)
    print(f.groupby("day_offset").agg(frames=("frame_key", "size"), passing=("qc_pass", "sum")).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
