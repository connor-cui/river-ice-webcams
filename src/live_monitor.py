# AI-assisted (Claude), 2026-12-08, see ai_log.md
"""Shadow-mode live monitor (reports/Research and product readiness audit.md). Runs on this laptop only; deploys,
publishes and schedules nothing. Each run, for each camera:
  1. list the last few hours of frames in the public USGS NIMS bucket and take the newest daylight one;
  2. gates: out of the validated season (Nov-Apr), sun below 10 degrees (NOAA solar-position formula), unreadable,
     dark or blank frames (qc_images thresholds) -> "no call" with the reason; blur is logged only (smooth ice looks
     blurry to the check);
  3. v1 (frozen DINOv2-S CLS + logistic regression) -> raw P(ice), calibrated P(ice), 95% answer set, review flag
     (src/v1_uncertainty.py, all fitted on dev only);
  4. camera-move check: cosine of the frame's embedding to the camera's October anchor (logged, no threshold yet);
  5. append one JSON line per camera to data/live/scores.jsonl (git-ignored) with model and code hashes.
Calls are provisional and for review only; they never qualify an official USGS record.
  python live_monitor.py [--cameras ID ID ...] [--hours 4] [--at 2026-12-08T18:00Z]
"""
import argparse
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "data" / "live"
SITE_CAMS = Path("D:/os/30-code/river-ice-site/src/data/feed_cameras.json")
SEASON = {11, 12, 1, 2, 3, 4}
MIN_SUN_DEG = 10.0


def solar_elevation(t_utc, lat, lon):
    """NOAA general solar position (degrees). Accurate to well under a degree, enough for a night gate."""
    t = pd.Timestamp(t_utc).tz_convert("UTC")
    doy = t.day_of_year
    hour = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                    - 0.040849 * math.sin(2 * g))
    tst = hour * 60 + eqt + 4 * lon
    ha = math.radians(tst / 4 - 180)
    la = math.radians(lat)
    cz = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    return 90 - math.degrees(math.acos(max(-1.0, min(1.0, cz))))


def file_hash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def anchors_for(cams):
    """Camera October anchor (median CLS of its anchor frames, any winter) from the method-round data, if present."""
    out = {}
    try:
        z = np.load(ROOT / "data" / "unlab" / "emb_s_clsmean.npz", allow_pickle=True)
        emb = dict(zip(z["keys"], z["emb"]))
        a = pd.read_csv(ROOT / "data" / "unlab" / "anchors.csv")
        a = a[a.qc_pass & a.key.isin(emb)]
        for c in cams:
            ks = a[a.camera == c].key.tolist()
            if len(ks) >= 5:
                out[c] = np.median(np.stack([emb[k][:384] for k in ks]), 0)
    except FileNotFoundError:
        pass
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cameras", nargs="*", help="NIMS camera ids (default: the website's feed cameras)")
    ap.add_argument("--hours", type=float, default=4.0, help="how far back to look for the newest frame")
    ap.add_argument("--at", help="run as of this UTC time (ISO, e.g. 2026-12-08T18:00Z): for tests and backfills")
    a = ap.parse_args()
    import http_cache as h
    import pair_images as pi
    import qc_images as qc
    import try_model as tm
    import v1_uncertainty as vu

    meta = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv").set_index("camId")
    cams = a.cameras or [c["id"] for c in json.loads(SITE_CAMS.read_text(encoding="utf-8"))]
    now = pd.Timestamp(a.at).tz_convert("UTC") if a.at else pd.Timestamp.now(tz="UTC")
    model = tm.load_model("v1")
    pack = vu.load()
    anchors = anchors_for(cams)
    versions = {"model": file_hash(tm.MODEL), "uncertainty_pack": file_hash(vu.PACK),
                "code": file_hash(Path(__file__))}
    LIVE.mkdir(parents=True, exist_ok=True)
    rows = []
    for cam in cams:
        rec = {"run_utc": now.isoformat(), "backfill": bool(a.at), "camera": cam, **{f"v_{k}": v for k, v in versions.items()}}
        if cam not in meta.index:
            rows.append({**rec, "status": "no call", "reason": "camera not in project metadata"})
            continue
        m = meta.loc[cam]
        rec.update(lat=float(m.lat), lon=float(m.lng))
        if now.tz_convert(m.tz).month not in SEASON:
            rows.append({**rec, "status": "no call", "reason": "outside validated season (Nov-Apr)"})
            continue
        try:
            keys = pi.list_window(cam, now - pd.Timedelta(hours=a.hours), now,
                                  int(m["ingest.intr"]) if pd.notna(m["ingest.intr"]) else 60, use_cache=False)
        except Exception as ex:  # noqa: BLE001
            rows.append({**rec, "status": "no call", "reason": f"listing failed: {ex!r}"[:160]})
            continue
        if not keys:
            rows.append({**rec, "status": "no call", "reason": f"no frame in the last {a.hours:g} h (camera offline?)"})
            continue
        key, t, _ = sorted(keys, key=lambda k: k[1])[-1]
        sun = solar_elevation(t, m.lat, m.lng)
        rec.update(frame=key, frame_utc=pd.Timestamp(t).isoformat(), sun_deg=round(sun, 1),
                   frame_age_h=round((now - pd.Timestamp(t)).total_seconds() / 3600, 2))
        if sun < MIN_SUN_DEG:
            rows.append({**rec, "status": "no call", "reason": f"sun {sun:.0f} deg (night or twilight)"})
            continue
        raw = h.get(pi.BUCKET + key, pause=0.3, use_cache=False)
        tmp = LIVE / "tmp.jpg"
        tmp.write_bytes(raw)
        crop, qm = qc.measure(tmp, qc.crop_px_for(key), qc.bottom_px_for(key))
        flag = qc.flag(qm) if crop is not None else "unreadable"
        rec["qc_flags"] = flag
        if crop is None or any(f in flag for f in ("dark", "blank", "unreadable", "small")):
            rows.append({**rec, "status": "no call", "reason": f"quality check: {flag}"})
            continue
        im = tm.crop_usgs(Image.open(io.BytesIO(raw)).convert("RGB"), key)
        z = tm.embed([im], "v1")
        p = float(model["clf"].predict_proba(model["features"].transform(z))[:, 1][0])
        rec.update(status="call", p_raw=round(p, 4), p_calibrated=round(float(vu.calibrate(p, pack)), 4),
                   call="ice" if p >= 0.5 else "open water", answer_set_95=vu.answer_set(p, pack),
                   review=bool(vu.review(p, pack)))
        if cam in anchors:
            v = anchors[cam]
            rec["anchor_cosine"] = round(float(z[0] @ v / (np.linalg.norm(z[0]) * np.linalg.norm(v))), 4)
        rows.append(rec)
        time.sleep(0.5)
    with open(LIVE / "scores.jsonl", "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    for r in rows:
        print(f"{r['camera'][:44]:44s} {r['status']:7s} " + (
            f"{r['call']:10s} P {r['p_raw']:.2f} (cal {r['p_calibrated']:.2f}) set {r['answer_set_95']}"
            f"{' REVIEW' if r['review'] else ''} sun {r['sun_deg']} age {r['frame_age_h']} h"
            + (f" anchor cos {r['anchor_cosine']}" if 'anchor_cosine' in r else '')
            if r["status"] == "call" else r["reason"]))
    print(f"-> {LIVE / 'scores.jsonl'} ({len(rows)} lines appended)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
