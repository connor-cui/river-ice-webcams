# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Step 5-6: pair each visit with a crew-free 720-px webcam photo on S3, write a manifest.

Usage:
    python pair_images.py --state MN --winter 2024-25 --download   # pilot
    python pair_images.py --download                                # everything

S3 keys look like 720/<camId>/<camId>___YYYY-MM-DDTHH-MM-SSZ.jpg (UTC). Within one camera,
alphabetical key order is time order, so listing with start-after = <window start> returns
the photos in a time window.

Rule (refinement round 1, 2026-11-16): the photo closest to the visit's time ON SITE caught the
field crew standing on the ice ("people = ice" shortcut). So only frames 20-80 min BEFORE the
first reading or 20-80 min AFTER the last reading are eligible; the one nearest the visit wins.
(Round 2: the BEFORE window now starts at 45 min, because crews set up 20-45 min before the first reading.)
gap_min is signed minutes from the nearest reading (negative = before the crew arrived).
"""
import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))   # works with python -I too (2026-11-17)
import http_cache as h  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
IMG_DIR = ROOT / "data" / "raw" / "images"
BUCKET = "https://usgs-nims-images.s3.amazonaws.com/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
# Refinement round 2: an eye check of 24 ice frames per window found crews in ~15% of frames 20-45 min
# BEFORE the first reading (setting up / drilling), vs ~0-4% at 45-80 min before and 20-80 min after.
CREW_BUFFER_BEFORE_MIN, CREW_BUFFER_AFTER_MIN, MAX_OFFSET_MIN = 45, 20, 80


def key_time(key):
    """'720/CAM/CAM___2025-01-14T16-00-02Z.jpg' -> UTC Timestamp (or NaT if unparseable)."""
    stamp = key.rsplit("___", 1)[-1].removesuffix(".jpg")
    return pd.to_datetime(stamp, format="%Y-%m-%dT%H-%M-%SZ", utc=True, errors="coerce")


def list_window(cam, start, end, interval_min, use_cache=True):
    """All (key, time, size) for this camera with start <= time <= end (follows truncation)."""
    start_after = f"720/{cam}/{cam}___{start:%Y-%m-%dT%H-%M-%S}Z.jpg"
    interval = interval_min if interval_min and interval_min > 0 else 5
    span = (end - start).total_seconds() / 60
    max_keys = min(1000, int(span / interval) + 10)
    out = []
    for _page in range(20):
        xml = h.get(BUCKET, use_cache=use_cache, params={"list-type": "2", "prefix": f"720/{cam}/", "start-after": start_after,
                             "max-keys": str(max_keys)}, pause=0.5)
        root = ET.fromstring(xml)
        contents = root.findall("s3:Contents", NS)
        for c in contents:
            k = c.find("s3:Key", NS).text
            t = key_time(k)
            if pd.isna(t):
                continue
            if t > end:
                return out
            out.append((k, t, int(c.find("s3:Size", NS).text)))
        truncated = root.findtext("s3:IsTruncated", default="false", namespaces=NS) == "true"
        if not truncated or not contents:
            return out
        start_after = contents[-1].find("s3:Key", NS).text
    return out


def candidates(cam, t_first, t_last, interval_min):
    """Crew-free frames: [t_first-80, t_first-45] and [t_last+20, t_last+80] minutes.
    Returns (key, time, signed gap to nearest reading in min, size)."""
    bb, ba = pd.Timedelta(minutes=CREW_BUFFER_BEFORE_MIN), pd.Timedelta(minutes=CREW_BUFFER_AFTER_MIN)
    m = pd.Timedelta(minutes=MAX_OFFSET_MIN)
    out = [(k, t, (t - t_first).total_seconds() / 60, s)
           for k, t, s in list_window(cam, t_first - m, t_first - bb, interval_min)]
    out += [(k, t, (t - t_last).total_seconds() / 60, s)
            for k, t, s in list_window(cam, t_last + ba, t_last + m, interval_min)]
    return out


def crew_windows(vc):
    """{gage: [(start, end), ...]} - times when ANY visit's crew may be on site at that gage."""
    bb = pd.Timedelta(minutes=CREW_BUFFER_BEFORE_MIN)
    ba = pd.Timedelta(minutes=CREW_BUFFER_AFTER_MIN)
    v = vc.drop_duplicates("field_visit_id")
    out = {}
    for site, f, l in zip(v.monitoring_location_id, v.t_first, v.t_last):
        out.setdefault(site, []).append((f - bb, l + ba))
    return out


def pair(vc):
    rows = []
    windows = crew_windows(vc)
    vc = vc.rename(columns={"ingest.intr": "interval_min"})  # dotted name isn't a valid attribute
    for r in tqdm(vc.itertuples(index=False), total=len(vc), desc="pairing"):
        cands = candidates(r.camId, r.t_first, r.t_last, r.interval_min)
        # refinement: drop frames that fall inside ANY visit's crew window at this gage (same-day visits)
        busy = windows.get(r.monitoring_location_id, [])
        cands = [c for c in cands if not any(a <= c[1] <= b for a, b in busy)]
        best = min(cands, key=lambda c: abs(c[2])) if cands else None
        rows.append({
            "field_visit_id": r.field_visit_id, "site": r.monitoring_location_id, "camera": r.camId,
            "state": r.stateAbrv, "winter": r.winter, "visit_time_utc": r.visit_time_utc,
            "control_condition": r.control_condition, "label": r.label,
            "n_candidates": len(cands),
            "image_key": best[0] if best else None,
            "image_time_utc": best[1] if best else None,
            "gap_min": round(best[2], 2) if best else None,
            "image_bytes": best[3] if best else None,
            "month": r.visit_time_utc.month,
        })
    out = pd.DataFrame(rows, columns=["field_visit_id", "site", "camera", "state", "winter",
                                      "visit_time_utc", "control_condition", "label", "n_candidates",
                                      "image_key", "image_time_utc", "gap_min", "image_bytes", "month"])
    out["gap_min"] = pd.to_numeric(out["gap_min"])  # all-None column would otherwise be object
    out["high_conf"] = out["gap_min"].abs() <= 30    # plan.md: <= 30 min = high-confidence subset
    # one gage can have several cameras: keep the camera whose photo is closest in time
    out["abs_gap"] = out["gap_min"].abs()
    paired = (out.dropna(subset=["image_key"]).sort_values("abs_gap")
              .drop_duplicates("field_visit_id").drop(columns="abs_gap"))
    unpaired = out[~out["field_visit_id"].isin(paired["field_visit_id"])].drop_duplicates("field_visit_id")
    return paired, unpaired


def download(keys):
    for k in tqdm(keys, desc="images"):
        dest = IMG_DIR / k  # keeps 720/<camId>/<file>.jpg structure
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            dest.write_bytes(h.get(BUCKET + k, pause=0.3, use_cache=False))
        except RuntimeError as e:                 # e.g. 403/404 for one frame: report it, keep going
            print(f"  could not download {k}: {str(e).splitlines()[0]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state")
    ap.add_argument("--winter")
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()

    vc = pd.read_csv(INTERIM / "visits_at_cameras.csv")
    for c in ("visit_time_utc", "t_first", "t_last"):
        vc[c] = pd.to_datetime(vc[c], utc=True)
    if a.state:
        vc = vc[vc["stateAbrv"] == a.state]
    if a.winter:
        vc = vc[vc["winter"] == a.winter]
    tag = "_".join(x for x in [a.state, a.winter] if x) or "all"
    n_visits = vc["field_visit_id"].nunique()
    print(f"{n_visits} visits ({len(vc)} visit-camera rows) for {tag}")

    paired, unpaired = pair(vc)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    name = "manifest.csv" if tag == "all" else f"manifest_{tag}.csv"
    paired.to_csv(PROCESSED / name, index=False)
    unpaired.to_csv(INTERIM / f"unpaired_{tag}.csv", index=False)

    rate = len(paired) / n_visits if n_visits else 0
    print(f"\nPaired {len(paired)}/{n_visits} visits = {rate:.0%} (G1b needs >= 60%)")
    print(f"  within 30 min of a reading: {paired['high_conf'].sum()}; "
          f"before crew: {(paired['gap_min'] < 0).sum()}, after crew: {(paired['gap_min'] > 0).sum()}")
    if len(paired):
        print(pd.crosstab(paired["label"], paired["winter"], margins=True).to_string())
        print("\nLabel by month (season-shortcut check):")
        print(pd.crosstab(paired["label"], paired["month"]).to_string())
    print(f"Manifest -> {PROCESSED / name}")
    if a.download:
        download(paired["image_key"].tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())
