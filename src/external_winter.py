# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""External test on a NEW WINTER (2022-23), following docs/external_winter_protocol.md.

Same rules as the project (the functions are imported from the project scripts, not copied):
  python external_winter.py data      fetch 2022-23 visits, pair crew-free photos, QC + crop, AFDD, slices
                                      -> data/external_2022_23/table.csv   (no models, no predictions)
  python external_winter.py cameras   one photo per camera NEW to the project, no labels shown, for the
                                      label-blind eye check -> data/external_2022_23/camera_sheet_*.jpg + index
                                      (write results/external_2022_23_camera_review.csv: camera, keep 1/0)
  python external_winter.py score     ONCE: frozen dev-trained models -> results/external_2022_23_*.csv
                                      (writes results/external_2022_23_SCORED.txt and refuses to run again)
Nothing here writes to the project's existing data or result files.
"""
import datetime as dt
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_visits as bv  # noqa: E402
import compute_fdd as cf  # noqa: E402
import eval_utils as ev  # noqa: E402
import fetch_field_measurements as ffm  # noqa: E402
import fetch_site_records as fsr  # noqa: E402
import make_splits as ms  # noqa: E402
import pair_images as pi  # noqa: E402
import qc_images as qi  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data" / "interim"
RES = ROOT / "results"


def configure(winter="2022-23"):
    """Point every path at one winter (default 2022-23, the run already scored). Added 2026-11-18 so the same
    pipeline can be reused for the 2026-27 confirmation (docs/winter_2026_27_protocol.md)."""
    global EXT, IMG, CROPS, OUT, SENTINEL, WINTER, WINDOW, PREFIX, CAMS
    y = int(winter[:4])
    WINTER, WINDOW = winter, f"{y}-11-01T00:00:00Z/{y + 1}-04-30T23:59:59Z"
    PREFIX = f"external_{winter.replace('-', '_')}"
    EXT = ROOT / "data" / PREFIX
    IMG, CROPS, OUT = EXT / "images", EXT / "crops", EXT / "out"
    SENTINEL = RES / f"{PREFIX}_SCORED.txt"
    CAMS = ROOT / "data" / "interim" / "cameras_cold.csv"   # the confirmation run points this at a fresh list


configure()
SEED = 20261116


# ------------------------------------------------------------------ data
def fetch_records():
    rows = []
    for cond in ffm.CONDITIONS:
        for region, bbox in ffm.REGIONS.items():
            params = {"f": "json", "limit": 50000, "control_condition": cond, "time": WINDOW,
                      "bbox": bbox, "skipGeometry": "true", "properties": ffm.PROPERTIES}
            recs = list(ffm.fetch_all(ffm.BASES[0], params))
            for r in recs:
                r["query_condition"], r["winter"], r["region"] = cond, WINTER, region
            rows.extend(recs)
            print(f"{cond:12s} {region:12s} {len(recs):6d} records", flush=True)
    raw = pd.DataFrame(rows).drop_duplicates()
    cams = pd.read_csv(CAMS, dtype=str)
    sites = sorted(cams["monitoring_location_id"].unique())
    srec = []
    for i in range(0, len(sites), fsr.CHUNK):
        params = {"f": "json", "limit": 50000, "monitoring_location_id": ",".join(sites[i:i + fsr.CHUNK]),
                  "time": WINDOW, "skipGeometry": "true", "properties": fsr.PROPS}
        srec.extend(ffm.fetch_all(ffm.BASES[0], params))
    site_records = pd.DataFrame(srec).drop_duplicates()
    raw.to_csv(EXT / "field_measurements_raw.csv", index=False)
    site_records.to_csv(EXT / "site_records.csv", index=False)
    # read back exactly as build_visits.main reads its inputs (all strings)
    return (pd.read_csv(EXT / "field_measurements_raw.csv", dtype=str),
            pd.read_csv(EXT / "site_records.csv", dtype=str))


def visits_at_cameras(raw, site_records):
    """Exactly build_visits.main's rules, for this winter."""
    cams = pd.read_csv(CAMS, dtype={"nwisId": str})
    cams["createdDate"] = pd.to_datetime(cams["createdDate"], utc=True)
    cams["newestImageDT"] = pd.to_datetime(cams["newestImageDT"], utc=True, errors="coerce")
    visits = bv.build_visits(raw)
    bad = bv.conflicting_visits(site_records)
    visits = visits[~visits["field_visit_id"].isin(bad)]
    vc = visits.merge(cams[["camId", "monitoring_location_id", "stateAbrv", "tz", "createdDate",
                            "newestImageDT", "ingest.intr"]], on="monitoring_location_id")
    vc = vc[(vc["visit_time_utc"] >= vc["createdDate"]) & (vc["visit_time_utc"] <= vc["newestImageDT"])]
    vc = vc[~bv.is_local_midnight(vc["visit_time_utc"], vc["tz"])]
    print(f"{WINTER}: {vc.field_visit_id.nunique()} visits at camera gages "
          f"({vc.drop_duplicates('field_visit_id').label.value_counts().to_dict()})")
    return vc


def qc_and_crop(m):
    rows = []
    for key in m["image_key"]:
        src = IMG / key
        if not src.exists():
            rows.append({"qc_fail": "missing"})
            continue
        crop, met = qi.measure(src, qi.crop_px_for(key), qi.bottom_px_for(key))
        if crop is not None:
            dest = CROPS / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            buf.tofile(str(dest))
        met["qc_fail"] = qi.flag(met)
        rows.append(met)
    q = pd.concat([m.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    q["qc_pass"] = q["qc_fail"].fillna("") == ""
    return q


def afdd(q):
    """compute_fdd.main's rules (nearest valid station per gage-winter; day before, local date)."""
    w = pd.read_csv(INTERIM / "weather_daily.csv")
    cand = pd.read_csv(INTERIM / "gage_stations.csv")
    tz = pd.read_csv(CAMS).set_index("camId")["tz"].to_dict()
    series, _ = cf.build_station_afdd(w)
    chosen = {}
    for site in q.site.unique():
        for c in cand[cand.site == site].sort_values("rank").itertuples():
            if (c.network, c.station, WINTER) in series:
                chosen[site] = c
                break
    out = []
    for r in q.itertuples():
        local = pd.Timestamp(r.visit_time_utc).tz_convert(tz.get(r.camera, "UTC"))
        prev_day = pd.Timestamp(local.date()) - pd.Timedelta(days=1)
        c, rec = chosen.get(r.site), {"afdd_net": np.nan, "afdd_cum": np.nan}
        if c is not None:
            s = series[(c.network, c.station, WINTER)]
            if prev_day in s.index:
                rec = {"afdd_net": round(s.loc[prev_day, "afdd_net"], 2), "afdd_cum": round(s.loc[prev_day, "afdd_cum"], 2)}
        out.append(rec)
    return pd.concat([q.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def data():
    for d in (EXT, IMG, CROPS):
        d.mkdir(parents=True, exist_ok=True)
    raw, site_records = fetch_records()
    vc = visits_at_cameras(raw, site_records)
    for c in ("visit_time_utc", "t_first", "t_last"):
        vc[c] = pd.to_datetime(vc[c], utc=True)
    paired, unpaired = pi.pair(vc)
    print(f"paired {len(paired)}/{vc.field_visit_id.nunique()} visits")
    pi.IMG_DIR = IMG                                     # download into the external folder, not data/raw
    pi.download(paired.image_key.tolist())
    q = qc_and_crop(paired)
    q.to_csv(EXT / "manifest_qc.csv", index=False)
    d = q[q.qc_pass & q.label.isin(["ice", "open"])]
    d = ms.one_per_gage_day(d)
    d = afdd(d)
    # slices: dev gages vs new rivers (> 10 km from every dev gage, the locked-test rule)
    s = pd.read_csv(RES / "splits.csv")
    dev_sites = set(s[s.split == "dev"].site)
    # coordinates: the project's camera list (has every dev gage) plus this run's list (may add new gages)
    cams = pd.concat([pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv"), pd.read_csv(CAMS)])
    cams = cams.rename(columns={"monitoring_location_id": "site"})
    xy = cams.drop_duplicates("site").set_index("site")[["lat", "lng"]]
    dlat, dlng = xy.loc[sorted(dev_sites), "lat"].to_numpy(), xy.loc[sorted(dev_sites), "lng"].to_numpy()
    near = {g: float(ms.haversine_km(xy.loc[g, "lat"], xy.loc[g, "lng"], dlat, dlng).min()) for g in d.site.unique()}
    d["dist_to_dev_km"] = d.site.map(near).round(2)
    d["slice"] = np.where(d.site.isin(dev_sites), "C_seen_river",
                          np.where(d.dist_to_dev_km > ms.GROUP_KM, "B_new_river", "near_dev_not_dev"))
    d["in_project"] = d.camera.isin(set(s.camera))
    groups = ms.gage_groups(xy.loc[sorted(d.site.unique())].reset_index())
    d["group"] = d.site.map(groups)
    d["mm_eval"] = False
    b = d[d.slice == "B_new_river"]
    d.loc[b.index, "mm_eval"] = ms.month_matched(b, SEED)
    d["y"] = (d.label == "ice").astype(int)
    d.to_csv(EXT / "table.csv", index=False)
    print(pd.crosstab(d.slice, d.label, margins=True).to_string())
    print("gages:", d.groupby("slice").site.nunique().to_dict(), "| with AFDD:", int(d.afdd_net.notna().sum()),
          "| cameras new to the project:", d[~d.in_project].camera.nunique())


# ------------------------------------------------------------------ label-blind camera check
def cameras():
    d = pd.read_csv(EXT / "table.csv")
    new = sorted(d[~d.in_project].camera.unique())
    rows = []
    for i in range(0, len(new), 20):
        sheet = np.full((4 * 190, 5 * 330, 3), 255, np.uint8)
        for j, cam in enumerate(new[i:i + 20]):
            k = d[d.camera == cam].sort_values("image_key").image_key.iloc[0]   # first by name, not by label
            im = cv2.imdecode(np.fromfile(str(CROPS / k), np.uint8), cv2.IMREAD_COLOR)
            t = cv2.resize(im, (320, 160))
            cv2.putText(t, str(i + j), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            y, x = (j // 5) * 190, (j % 5) * 330
            sheet[y:y + 160, x:x + 320] = t
            rows.append({"index": i + j, "camera": cam})
        cv2.imencode(".jpg", sheet)[1].tofile(str(EXT / f"camera_sheet_{i // 20:02d}.jpg"))
    pd.DataFrame(rows).to_csv(EXT / "camera_sheet_index.csv", index=False)
    print(f"{len(new)} cameras new to the project -> {EXT}/camera_sheet_*.jpg")


# ------------------------------------------------------------------ score once
def score():
    if SENTINEL.exists():
        sys.exit(f"REFUSING: already scored ({SENTINEL.read_text().splitlines()[0]})")
    import score_test as st
    import phase2_models as pm
    import torch
    torch.set_num_threads(4)
    from baselines import month_onehot
    d = pd.read_csv(EXT / "table.csv")
    rev = pd.read_csv(RES / f"{PREFIX}_camera_review.csv")
    drop = set(rev[rev.keep == 0].camera)
    d = d[~d.camera.isin(drop)].reset_index(drop=True)
    print(f"camera eye check: dropped {len(drop)} cameras -> {len(d)} images ({int(d.y.sum())} ice)")
    dev, _ = st.tables(with_test_labels=False)
    sq = lambda t, c: np.sqrt(t[[c]].to_numpy(dtype=float))  # noqa: E731
    p = {}
    p["month"], _ = st.fit_predict(dev, month_onehot(dev.month), month_onehot(d.month))
    p["fdd_net"], _ = st.fit_predict(dev, np.zeros((len(dev), 1)), np.zeros((len(d), 1)), sq(dev, "afdd_net"), sq(d, "afdd_net"))
    OUT.mkdir(exist_ok=True)
    for name in ("resnet18", "dinov2_vits14"):
        z = np.load(st.DEV_EMB / f"emb_{name}.npz", allow_pickle=True)
        lk = dict(zip(z["keys"], z["emb"]))
        Xd = np.stack([lk[k] for k in dev.image_key])
        Xe = pm.embed(d.assign(y=0), CROPS, name, OUT, batch=16)
        p[f"probe_{name}"], _ = st.fit_predict(dev, Xd, Xe)
        if name == "dinov2_vits14":
            p["fusion_dinov2_vits14"], _ = st.fit_predict(dev, Xd, Xe, sq(dev, "afdd_net"), sq(d, "afdd_net"), pca_dim=32)
    for k, v in p.items():
        d[f"p_{k}"] = v
        d[f"pred_{k}"] = np.where(np.isnan(v), np.nan, (v >= 0.5).astype(float))

    rows, pm_rows = [], []
    slices = {"A all": d, "B new rivers": d[d.slice == "B_new_river"], "C seen rivers": d[d.slice == "C_seen_river"],
              "B new rivers, month-matched": d[(d.slice == "B_new_river") & d.mm_eval]}
    for m in p:
        for name, g in slices.items():
            g = g[g[f"p_{m}"].notna()].copy()
            if g.y.nunique() < 2:
                continue
            g["pred"] = g[f"pred_{m}"].astype(int)
            r = ev.summary(g.y, g.pred, g[f"p_{m}"])
            lo, hi = ev.site_bootstrap_ci(g, "bal_acc", n_boot=2000, seed=1)
            r.update({"model": m, "slice": name, "bal_acc_ci": f"[{lo:.3f}, {hi:.3f}]", "n_gages": g.site.nunique(),
                      "n_gages_with_ice": g[g.y == 1].site.nunique()})
            rows.append(r)
        g = d[d[f"p_{m}"].notna()].assign(pred=lambda x, m=m: x[f"pred_{m}"].astype(int), p_ice=lambda x, m=m: x[f"p_{m}"])
        t = ev.per_month(g).reset_index()
        t.insert(0, "model", m)
        pm_rows.append(t)
    res = pd.DataFrame(rows)[["model", "slice", "n", "ice_prev", "n_gages", "n_gages_with_ice", "bal_acc", "bal_acc_ci",
                              "macro_f1", "roc_auc", "pr_auc", "recall_ice", "recall_open"]]
    b = slices["B new rivers"]
    obs, lo, hi = ev.paired_site_bootstrap_diff(b.assign(A=b.pred_probe_dinov2_vits14.astype(int),
                                                         B=b.pred_month.astype(int)), "A", "B", n_boot=2000, seed=1)
    prim = pd.DataFrame([{"comparison": "DINOv2 probe - month only", "slice": "B new rivers", "n": len(b),
                          "n_ice": int(b.y.sum()), "diff_bal_acc": obs, "ci": f"[{lo:+.3f}, {hi:+.3f}]",
                          "holds": bool(lo > 0), "too_small": bool(b.y.sum() < 20)}])
    res.to_csv(RES / f"{PREFIX}_results.csv", index=False)
    prim.to_csv(RES / f"{PREFIX}_primary.csv", index=False)
    pd.concat(pm_rows).to_csv(RES / f"{PREFIX}_per_month.csv", index=False)
    d[["image_key", "site", "group", "camera", "month", "slice", "in_project", "mm_eval", "y"]
      + [f"p_{k}" for k in p]].to_csv(RES / f"{PREFIX}_predictions.csv", index=False)
    SENTINEL.write_text(f"scored {dt.datetime.now().isoformat(timespec='seconds')}\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))
    print(prim.round(3).to_string(index=False))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    {"data": data, "cameras": cameras, "score": score}.get(step, lambda: sys.exit(__doc__))()
