# AI-assisted (Claude), 2026-11-19, see ai_log.md
"""Neighbouring-day noon frames for a winter's scored photos (protocol Amendment 4 of docs/winter_2026_27_protocol.md).
Same rules as docs/temporal_protocol.md: frame closest to 12:00 local on d-1 and d+1 (d = the visit's local day),
within +-30 min, after removing frames inside any known crew window at that gage (this winter's visits); QC and crop
with the project's rules. No day-d frame. No label is attached to any frame.

Used by confirm_winter.py ('neighbours' step, then 'score'). Dry run on an already-used winter, writing only to a
scratch folder:
  python src/neighbour_frames.py --winter 2022-23 --out <scratch dir>
"""
import sys
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_visits as bv  # noqa: E402
import pair_images as pi  # noqa: E402
import qc_images as qi  # noqa: E402
import temporal_frames as tf  # noqa: E402

DAYS = (-1, 1)


def crew_windows(raw_visits_csv, cams):
    """{gage: [(start, end)]} from this winter's field visits (same buffers as the project's pairing)."""
    v = bv.build_visits(pd.read_csv(raw_visits_csv, dtype=str))
    v = v.merge(cams[["camId", "monitoring_location_id"]], on="monitoring_location_id")
    for c in ("t_first", "t_last"):
        v[c] = pd.to_datetime(v[c], utc=True, format="ISO8601")
    return pi.crew_windows(v)


def select(photos, windows, use_cache=True):
    """photos: image_key, site, camera, visit_time_utc (tz-aware), tz, interval_min."""
    rows, tol = [], pd.Timedelta(minutes=tf.TOL_MIN)
    for r in tqdm(photos.itertuples(index=False), total=len(photos), desc="listing"):
        busy = windows.get(r.site, [])
        for off, hr, t in tf.targets(r):
            if off not in DAYS:
                continue
            frames = pi.list_window(r.camera, t - tol, t + tol, r.interval_min, use_cache=use_cache)
            near = [(k, ft) for k, ft, _ in frames if abs(ft - t) <= tol and not any(a <= ft <= b for a, b in busy)]
            if not near:
                continue
            k, ft = min(near, key=lambda c: abs(c[1] - t))
            if k == r.image_key:
                continue
            rows.append({"image_key": r.image_key, "frame_key": k, "day_offset": off, "target_hour": hr,
                         "frame_time_utc": ft, "dt_min": round((ft - t).total_seconds() / 60, 1)})
    cols = ["image_key", "frame_key", "day_offset", "target_hour", "frame_time_utc", "dt_min"]
    return pd.DataFrame(rows, columns=cols).drop_duplicates(["image_key", "frame_key"])


def fetch(table, cams, raw_visits_csv, out_dir, use_cache=True):
    """List, download, QC and crop d-1/d+1 frames for every photo in table -> out_dir/frames.csv, out_dir/crops/."""
    out_dir = Path(out_dir)
    raw, crops = out_dir / "raw", out_dir / "crops"
    p = table[["image_key", "site", "camera", "visit_time_utc"]].merge(
        cams[["camId", "tz", "ingest.intr"]].rename(columns={"ingest.intr": "interval_min"}),
        left_on="camera", right_on="camId", how="left")
    assert p.tz.notna().all(), "camera without a time zone"
    p["visit_time_utc"] = pd.to_datetime(p.visit_time_utc, utc=True, format="ISO8601")
    f = select(p, crew_windows(raw_visits_csv, cams), use_cache)
    raw.mkdir(parents=True, exist_ok=True)
    crops.mkdir(parents=True, exist_ok=True)
    old = pi.IMG_DIR
    pi.IMG_DIR = raw
    try:
        pi.download(sorted(set(f.frame_key)))
    finally:
        pi.IMG_DIR = old
    qc = {}
    for k in tqdm(sorted(set(f.frame_key)), desc="qc"):
        src = raw / k
        if not src.exists():
            qc[k] = False
            continue
        crop, met = qi.measure(src, qi.crop_px_for(k), qi.bottom_px_for(k))
        ok = crop is not None and qi.flag(met) in ("", None)
        if ok:
            dest = crops / k
            dest.parent.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(dest))
        qc[k] = ok
    f["qc_pass"] = f.frame_key.map(qc).fillna(False).astype(bool)
    f.to_csv(out_dir / "frames.csv", index=False)
    print(f"{len(f)} frames for {f.image_key.nunique()} of {len(table)} photos; passing QC {int(f.qc_pass.sum())}")
    return f


def main():
    args = sys.argv[1:]
    winter = args[args.index("--winter") + 1]
    out = Path(args[args.index("--out") + 1])
    import external_winter as ew
    ew.configure(winter)
    table = pd.read_csv(ew.EXT / "table.csv")
    cams = pd.concat([pd.read_csv(ew.ROOT / "data" / "interim" / "cameras_cold.csv"),
                      pd.read_csv(ew.EXT / "cameras.csv")]) if (ew.EXT / "cameras.csv").exists() else \
        pd.read_csv(ew.ROOT / "data" / "interim" / "cameras_cold.csv")
    cams = cams.drop_duplicates("camId")
    fetch(table, cams, ew.EXT / "field_measurements_raw.csv", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
