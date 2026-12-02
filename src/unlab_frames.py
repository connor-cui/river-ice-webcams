# AI-assisted (Claude), 2026-12-02, see ai_log.md
"""Unlabelled camera frames for the method round (docs/methods_plan.md). Download approved by Connor 2026-12-02.
No labels are made here: frames are model inputs only, never ground truth.

  python unlab_frames.py anchors   # Oct 15-31 noon frames for every camera-winter with a labelled photo
  python unlab_frames.py daily     # every 2nd day, Nov 1-Apr 30, noon frames for a seeded sample of dev camera-winters
  python unlab_frames.py usgs      # USGS daily discharge qualifiers (amendment-1 ice proxy) for every labelled gage
  python unlab_frames.py embed     # DINOv2-S: CLS and mean patch token (one pass) for all QC-passing frames
Crops (not raw images) are kept in data/unlab/crops/ (git-ignored); tables in data/unlab/*.csv.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_phenology_run as dpr  # noqa: E402
import pair_images as pi  # noqa: E402
import qc_images as qc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
U = ROOT / "data" / "unlab"
CROPS, TMP = U / "crops", U / "tmp"
N_DAILY = 150          # dev camera-winters for the daily stage (seeded sample)


def camera_winters(which):
    e = pd.read_csv(ROOT / "results" / "error_analysis_predictions.csv")
    if which == "daily":
        e = e[e.set == "dev (out-of-fold)"]
    cw = e.groupby(["camera", "winter"]).agg(set=("set", "first"), site=("site", "first")).reset_index()
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv").set_index("camId")
    cw = cw[cw.camera.isin(cams.index)]
    cw["tz"] = cw.camera.map(cams.tz)
    cw["interval"] = cw.camera.map(cams["ingest.intr"])
    if which == "daily":
        cw = cw.sample(min(N_DAILY, len(cw)), random_state=20261202)
    return cw.reset_index(drop=True)


def windows(r, which):
    y0 = int(r.winter[:4])
    if which == "anchors":
        return [(pd.Timestamp(f"{y0}-10-15", tz=r.tz), pd.Timestamp(f"{y0}-10-31 23:59", tz=r.tz))]
    return [(pd.Timestamp(f"{y0}-11-01", tz=r.tz), pd.Timestamp(f"{y0 + 1}-04-30 23:59", tz=r.tz))]


def select(which):
    cw = camera_winters(which)
    print(f"{which}: {len(cw)} camera-winters on {cw.camera.nunique()} cameras", flush=True)
    sel = []
    for i, r in enumerate(cw.itertuples()):
        for start, end in windows(r, which):
            rr = SimpleNamespace(camera=r.camera, start=start, end=end, tz=r.tz,
                                 interval=int(r.interval) if pd.notna(r.interval) else 60)
            try:
                keys = dpr.list_camera(rr)
            except Exception as ex:  # noqa: BLE001
                print(f"  list failed {r.camera} {r.winter}: {ex!r}"[:160], flush=True)
                continue
            d = dpr.pick_daily(keys, r.tz)
            if which == "daily" and len(d):
                d = d[pd.to_datetime(d.day).map(lambda x: x.toordinal()) % 2 == 0]
            sel.append(d.assign(camera=r.camera, site=r.site, winter=r.winter, tz=r.tz, set=r.set))
        if i % 50 == 0:
            print(f"  listed {i + 1}/{len(cw)}", flush=True)
    return pd.concat(sel, ignore_index=True).drop(columns=["d13"], errors="ignore")


def download(sel, out_csv):
    s = requests.Session()
    s.headers["User-Agent"] = "student-river-ice-research/0.1"
    TMP.mkdir(parents=True, exist_ok=True)

    def get(key):
        dest = CROPS / key
        if dest.exists():
            return key, ""
        for attempt in range(5):
            try:
                rr = s.get(pi.BUCKET + key, timeout=60)
                if rr.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(3 * (attempt + 1))
        else:
            return key, "download"
        tmp = TMP / key.replace("/", "__")
        tmp.write_bytes(rr.content)
        crop, m = qc.measure(tmp, qc.crop_px_for(key), qc.bottom_px_for(key))
        tmp.unlink()                                # temporary copy of the raw frame (crop is kept)
        if crop is None:
            return key, "unreadable"
        f = qc.flag(m)
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop[:, :, ::-1]).save(dest, quality=90)
        return key, f
    t0 = time.time()
    res = {}
    with ThreadPoolExecutor(6) as ex:
        for i, (k, f) in enumerate(ex.map(get, sel.key)):
            res[k] = f
            if i % 1000 == 0:
                print(f"  {i}/{len(sel)} {time.time() - t0:.0f} s", flush=True)
    sel["qc"] = sel.key.map(res)
    sel["qc_pass"] = sel.qc == ""
    sel.to_csv(out_csv, index=False)
    print(f"{len(sel)} frames, {sel.qc_pass.sum()} pass QC -> {out_csv}", flush=True)


def embed():
    import torch
    import phase2_models as pm
    torch.set_num_threads(10)
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
    keys = []
    for f in ("anchors.csv", "daily.csv"):
        if (U / f).exists():
            t = pd.read_csv(U / f)
            keys += t[t.qc_pass].key.tolist()
    keys = sorted(set(keys))
    out_npz = U / "emb_s_clsmean.npz"
    done = {}
    if out_npz.exists():
        z = np.load(out_npz, allow_pickle=True)
        done = dict(zip(z["keys"], z["emb"]))
    todo = [k for k in keys if k not in done]
    print(f"embed: {len(keys)} frames, {len(todo)} to do", flush=True)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(todo), 16):
            b = todo[i:i + 16]
            x = torch.stack([pm.EVAL_TF(Image.open(CROPS / k).convert("RGB")) for k in b])
            o = m.forward_features(x)
            e = torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], 1).numpy()
            done.update(zip(b, e.astype(np.float32)))
            if i % 1600 == 0:
                print(f"  {i}/{len(todo)} {time.time() - t0:.0f} s", flush=True)
                np.savez(out_npz, keys=np.array(list(done), dtype=object), emb=np.stack(list(done.values())))
    np.savez(out_npz, keys=np.array(list(done), dtype=object), emb=np.stack(list(done.values())))
    print(f"embedded {len(done)} frames -> {out_npz}", flush=True)


def usgs():
    import http_cache as h
    e = pd.read_csv(ROOT / "results" / "error_analysis_predictions.csv")
    rows = []
    for site in sorted(e.site.unique()):
        q = {"monitoring_location_id": site, "parameter_code": "00060", "statistic_id": "00003",
             "time": "2022-10-01/2026-05-31", "properties": "time,value,qualifier,approval_status",
             "f": "json", "limit": "10000"}
        try:
            js = h.get_json("https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/items", params=q, pause=1.0)
        except Exception as ex:  # noqa: BLE001
            print(f"  {site}: failed {ex!r}"[:120], flush=True)
            continue
        for ft in js.get("features", []):
            pp = ft["properties"]
            rows.append({"site": site, "day": pp["time"][:10], "value": pp.get("value"),
                         "qualifier": str(pp.get("qualifier")), "approval": pp.get("approval_status")})
    d = pd.DataFrame(rows)
    d["ice"] = d.apply(dpr.ref_state, axis=1)
    U.mkdir(parents=True, exist_ok=True)
    d.to_csv(U / "usgs_daily.csv", index=False)
    print(f"{d.site.nunique()} gages, {len(d)} gage-days, ice share Nov-Mar "
          f"{d[pd.to_datetime(d.day).dt.month.isin([11, 12, 1, 2, 3])].ice.mean():.3f}", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage in ("anchors", "daily"):
        download(select(stage), U / f"{stage}.csv")
    elif stage == "usgs":
        usgs()
    elif stage == "embed":
        embed()
