# AI-assisted (Claude), 2026-11-30, see ai_log.md
"""Run part D of docs/depth_protocol.md (settings frozen in commit 0abcd12 before any frame was fetched).

  python depth_phenology_run.py frames   # list + download + crop + QC one frame per day per camera-winter
  python depth_phenology_run.py embed    # DINOv2-S CLS (checks 20 stored dev crops first)
  python depth_phenology_run.py usgs     # USGS daily-value qualifiers for each gage
  python depth_phenology_run.py score    # v1 + Platt + HMM / baselines, metrics vs both references
Everything is cached under data/phenology/ (git-ignored); results go to results/depth_phenology_*.
"""
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_phenology as ph  # noqa: E402
import eval_utils as ev  # noqa: E402
import http_cache as h  # noqa: E402
import lr_cv  # noqa: E402
import pair_images as pi  # noqa: E402
import qc_images as qc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
P = ROOT / "data" / "phenology"
RAW, CROPS = P / "raw", P / "crops"
WINTERS = ["2023-24", "2024-25", "2025-26"]
PRIOR, STAY, TEMPER, P0, K = 0.212, 0.98, 0.5, 0.1, 7
NB = 2000


def camera_winters():
    s = pd.read_csv(RES / "splits.csv")
    t = s[s.split == "test"]
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv")
    cams = cams[cams.camId.isin(t.camera.unique())]
    rows = []
    for c in cams.to_dict("records"):
        created = pd.to_datetime(c["createdDate"], utc=True)
        newest = pd.to_datetime(c["newestImageDT"], utc=True)
        for w in WINTERS:
            y0 = int(w[:4])
            start = pd.Timestamp(f"{y0}-10-15", tz=c["tz"])
            end = pd.Timestamp(f"{y0 + 1}-05-15 23:59", tz=c["tz"])
            if created < start and newest > end:
                rows.append({"camera": c["camId"], "site": c["monitoring_location_id"], "tz": c["tz"], "winter": w,
                             "start": start, "end": end, "interval": c["ingest.intr"]})
    return pd.DataFrame(rows)


def pick_daily(keys, tz):
    """keys: list of (key, utc time, size). One per local day: closest to 13:00 within 10:00-16:00."""
    f = pd.DataFrame(keys, columns=["key", "t", "size"])
    if f.empty:
        return f
    f["local"] = f.t.dt.tz_convert(tz)
    f = f[(f.local.dt.hour >= 10) & (f.local.dt.hour < 16)].copy()
    f["day"] = f.local.dt.date
    f["d13"] = (f.local.dt.hour * 60 + f.local.dt.minute - 13 * 60).abs()
    return f.sort_values("d13").groupby("day").head(1).sort_values("day")


def list_camera(r):
    """Hourly cameras: one full listing. Cameras every < 30 min: one small listing per day starting 12:30 local,
    so the 20-page limit of pair_images.list_window never truncates a winter."""
    if r.interval and r.interval >= 30:
        return pi.list_window(r.camera, r.start.tz_convert("UTC"), r.end.tz_convert("UTC"), r.interval)
    import xml.etree.ElementTree as ET
    out = []
    n = int(np.ceil(60 / max(r.interval, 1))) + 3
    for day in pd.date_range(r.start.date(), r.end.date(), freq="D"):
        t = pd.Timestamp(f"{day:%Y-%m-%d} 12:30", tz=r.tz).tz_convert("UTC")
        xml = h.get(pi.BUCKET, params={"list-type": "2", "prefix": f"720/{r.camera}/", "max-keys": str(n),
                    "start-after": f"720/{r.camera}/{r.camera}___{t:%Y-%m-%dT%H-%M-%S}Z.jpg"}, pause=0.3)
        for c in ET.fromstring(xml).findall("s3:Contents", pi.NS):
            k = c.find("s3:Key", pi.NS).text
            tk = pi.key_time(k)
            if pd.notna(tk) and tk <= t + pd.Timedelta(hours=1):
                out.append((k, tk, int(c.find("s3:Size", pi.NS).text)))
    return out


def frames():
    cw = camera_winters()
    print(f"{len(cw)} camera-winters on {cw.camera.nunique()} cameras")
    sel = []
    for r in cw.itertuples():
        keys = list_camera(r)
        d = pick_daily(keys, r.tz)
        d = d.assign(camera=r.camera, site=r.site, winter=r.winter, tz=r.tz)
        print(f"  {r.camera} {r.winter}: {len(keys)} frames listed, {len(d)} days")
        sel.append(d)
    sel = pd.concat(sel, ignore_index=True)
    s = requests.Session()
    s.headers["User-Agent"] = "student-river-ice-research/0.1"

    def get(key):
        dest = CROPS / key
        if dest.exists():
            return key, True
        for attempt in range(5):
            try:
                rr = s.get(pi.BUCKET + key, timeout=60)
                if rr.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(3 * (attempt + 1))
        else:
            return key, False
        raw = RAW / key
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(rr.content)
        crop, m = qc.measure(raw, qc.crop_px_for(key), qc.bottom_px_for(key))
        if crop is None:
            return key, False
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop[:, :, ::-1]).save(dest, quality=95)
        return key, True
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        ok = dict(ex.map(get, sel.key))
    sel["downloaded"] = sel.key.map(ok)
    qcf = []
    for k, dl in zip(sel.key, sel.downloaded):
        if not dl:
            qcf.append("download")
            continue
        _, m = qc.measure(RAW / k, qc.crop_px_for(k), qc.bottom_px_for(k))
        qcf.append(qc.flag(m))
    sel["qc"] = qcf
    sel["qc_pass"] = sel.qc == ""
    sel.drop(columns=["d13"]).to_csv(P / "frames.csv", index=False)
    print(f"{len(sel)} frames, {sel.qc_pass.sum()} pass QC, {time.time() - t0:.0f} s")


def embed():
    import torch
    import phase2_models as pm
    torch.set_num_threads(10)
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
    # check: re-embed 20 stored dev crops
    z = np.load(ROOT / "data" / "processed" / "phase2_local_v2" / "out" / "emb_dinov2_vits14.npz", allow_pickle=True)
    idx = np.random.default_rng(0).choice(len(z["keys"]), 20, replace=False)
    with torch.no_grad():
        x = torch.stack([pm.EVAL_TF(Image.open(ROOT / "data" / "processed" / "images_crop100" / z["keys"][i]).convert("RGB")) for i in idx])
        e = m(x).numpy()
    st = z["emb"][idx].astype(np.float64)
    cos = (e * st).sum(1) / np.linalg.norm(e, axis=1) / np.linalg.norm(st, axis=1)
    print(f"check: cosine with stored embeddings min {cos.min():.6f}")
    if cos.min() < 0.999:
        sys.exit("STOP: re-embedding does not match the stored dev embeddings")
    f = pd.read_csv(P / "frames.csv")
    keys = f[f.qc_pass].key.tolist()
    out, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(keys), 16):
            x = torch.stack([pm.EVAL_TF(Image.open(CROPS / k).convert("RGB")) for k in keys[i:i + 16]])
            out.append(m(x).numpy())
            if i % 1600 == 0:
                print(f"  {i}/{len(keys)} {time.time() - t0:.0f} s", flush=True)
    np.savez(P / "emb_dinov2_vits14.npz", keys=np.array(keys, dtype=object), emb=np.concatenate(out).astype(np.float32))
    print(f"embedded {len(keys)} frames")


def usgs():
    f = camera_winters()
    rows = []
    for site in sorted(f.site.unique()):
        url = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/items"
        q = {"monitoring_location_id": site, "parameter_code": "00060", "statistic_id": "00003",
             "time": "2023-10-01/2026-05-31", "properties": "time,value,qualifier,approval_status",
             "f": "json", "limit": "10000"}
        js = h.get_json(url, params=q, pause=1.0)
        feats = js.get("features", [])
        for ft in feats:
            p = ft["properties"]
            rows.append({"site": site, "day": p["time"][:10], "value": p.get("value"),
                         "qualifier": str(p.get("qualifier")), "approval": p.get("approval_status")})
        print(f"  {site}: {len(feats)} days")
    d = pd.DataFrame(rows)
    d["ice"] = d.apply(ref_state, axis=1)
    d.to_csv(P / "usgs_daily.csv", index=False)
    print(d.qualifier.value_counts().head(15).to_string())


def ref_state(r):
    """Amendment 1: 1 ice, 0 not ice, NaN unknown."""
    q = r.qualifier.upper()
    if "EQUIP" in q or "UNAVAIL" in q:
        return np.nan
    if "ICE" in q:
        return 1.0
    month = int(r.day[5:7])
    if q in ("['ESTIMATED']", "['BACKWATER', 'ESTIMATED']") and (month >= 10 or month <= 5):
        return 1.0
    return 0.0


def v1_platt():
    """v1 refit on all dev (same as depth_verify check 2) + Platt map from dev OOF scores."""
    from sklearn.linear_model import LogisticRegression
    s = pd.read_csv(RES / "splits.csv")
    dev = s[s.split == "dev"].reset_index(drop=True)
    y = (dev.label == "ice").astype(int).to_numpy()
    z = np.load(ROOT / "data" / "processed" / "phase2_local_v2" / "out" / "emb_dinov2_vits14.npz", allow_pickle=True)
    lk = dict(zip(z["keys"], z["emb"]))
    Xd = np.stack([lk[k] for k in dev.image_key]).astype(np.float64)
    C = lr_cv.choose_C(Xd, y, dev.group.to_numpy())
    f = lr_cv.Features().fit(Xd)
    clf = lr_cv._fit(f.transform(Xd), y, C)
    e = pd.read_csv(RES / "error_analysis_predictions.csv")
    e = e[e.set == "dev (out-of-fold)"]
    pl = LogisticRegression(C=1e6).fit(ph_logit(e.p_v1.to_numpy())[:, None], e.y)
    return (lambda X: clf.decision_function(f.transform(X))), pl


def ph_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def score():
    f = pd.read_csv(P / "frames.csv")
    z = np.load(P / "emb_dinov2_vits14.npz", allow_pickle=True)
    dec, pl = v1_platt()
    raw_logit = dec(z["emb"].astype(np.float64))
    p_cal = pl.predict_proba(raw_logit[:, None])[:, 1]
    f = f.merge(pd.DataFrame({"key": z["keys"], "logit_raw": raw_logit, "p_cal": p_cal}), on="key", how="left")
    u = pd.read_csv(P / "usgs_daily.csv")
    s = pd.read_csv(RES / "splits.csv")
    visits = s[s.split == "test"].assign(day=lambda d: pd.to_datetime(d.visit_time_utc, utc=True))
    series, rows, sens = [], [], []
    settings = [("main", STAY, TEMPER, K)] + [(f"stay {x}", x, TEMPER, K) for x in (0.95, 0.99, 0.995)] + \
               [(f"temper {x}", STAY, x, K) for x in (0.25, 1.0)] + [(f"k {x}", STAY, TEMPER, x) for x in (3, 14)]
    for (cam, w), g in f.groupby(["camera", "winter"]):
        tz, site = g.tz.iloc[0], g.site.iloc[0]
        y0 = int(w[:4])
        days = pd.date_range(f"{y0}-10-15", f"{y0 + 1}-05-15", freq="D").date
        g = g.assign(day=pd.to_datetime(g.day).dt.date).set_index("day").reindex(days)
        p = np.where(g.qc_pass.fillna(False).astype(bool), g.p_cal, np.nan).astype(float)
        ref = u[u.site == site].assign(day=lambda d: pd.to_datetime(d.day).dt.date).set_index("day").reindex(days)
        r_ice = ref.ice.to_numpy(dtype=float)
        st = {"threshold": ph.threshold_state(p), "persist3": ph.persistence_state(p, k=3),
              "pelt": ph.pelt_state(ph_logit(np.clip(p, 1e-4, 1 - 1e-4)))}
        for name, stay, temper, k in settings:
            post, path = ph.hmm_posterior(p, prior=PRIOR, stay=stay, temper=temper, p0_ice=P0)
            if name == "main":
                st["hmm"] = (post >= .5).astype(int)
                hmm_post = post
            else:
                ev_ = ph.events((post >= .5).astype(int), k=k)
                sens.append({"camera": cam, "winter": w, "setting": name, **ev_})
        ok_ref = ~np.isnan(r_ice)
        ref_ev = ph.events(np.nan_to_num(r_ice).astype(int), k=K) if ok_ref.sum() > 100 else None
        for name, state in st.items():
            ev_ = ph.events(state, k=K)
            row = {"camera": cam, "site": site, "winter": w, "method": name, "obs_days": int((~np.isnan(p)).sum()),
                   "ref_days": int(ok_ref.sum()), **ev_}
            if ref_ev is not None:
                a, b = state[ok_ref], r_ice[ok_ref].astype(int)
                row.update(daily_ba=ba(b, a), daily_kappa=kappa(a, b), ref_on=ref_ev["ice_on"], ref_off=ref_ev["ice_off"],
                           ref_ice_days=ref_ev["ice_days"])
            rows.append(row)
        # visit-day check vs crew labels (reference 2)
        vv = visits[(visits.camera == cam) & (visits.winter == w)]
        for v in vv.itertuples():
            dloc = v.day.tz_convert(tz).date()
            if dloc in days:
                i = days.tolist().index(dloc)
                series.append({"camera": cam, "site": site, "group": v.group, "winter": w, "day": dloc,
                               "y": int(v.label == "ice"), "hmm": int(hmm_post[i] >= .5),
                               "frame": np.nan if np.isnan(p[i]) else int(p[i] >= .5)})
        np.savez(P / f"series_{cam}_{w}.npz", p=p, post=hmm_post, ref=r_ice)
    R = pd.DataFrame(rows)
    R.to_csv(RES / "depth_phenology_camera_winters.csv", index=False)
    pd.DataFrame(sens).to_csv(RES / "depth_phenology_sensitivity.csv", index=False)
    V = pd.DataFrame(series)
    V.to_csv(RES / "depth_phenology_visits.csv", index=False)
    summarize(R, V, pd.DataFrame(sens))


def ba(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    if len(set(y)) < 2:
        return np.nan
    return 0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())


def boot(df, stat, unit="site"):
    rng = np.random.default_rng(5)
    u = df[unit].unique()
    idx = {k: np.where(df[unit].to_numpy() == k)[0] for k in u}
    vals = []
    for _ in range(NB):
        pick = rng.choice(u, len(u), replace=True)
        v = stat(df.iloc[np.concatenate([idx[k] for k in pick])])
        if np.isfinite(v):
            vals.append(v)
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def summarize(R, V, S):
    L = []
    say = lambda s: (print(s), L.append(s))  # noqa: E731
    R = R[R.ref_days > 100] if "ref_days" in R else R
    say(f"camera-winters with >100 USGS reference days: {R[R.method == 'hmm'].shape[0]} on {R.site.nunique()} gages")
    say("\nDaily agreement with the USGS 'Ice' qualifier (mean over camera-winters with both classes):")
    for m in ["threshold", "persist3", "pelt", "hmm"]:
        r = R[R.method == m]
        say(f"  {m:9s}: BA {r.daily_ba.mean():.3f}, kappa {r.daily_kappa.mean():.3f}, ice runs per winter {r.n_runs.mean():.1f} "
            f"(USGS {R[R.method == m].ref_ice_days.gt(0).mean():.2f} of winters have ice)")
    W = R.pivot_table(index=["site", "camera", "winter"], columns="method", values="daily_ba").reset_index().dropna()
    lo, hi = boot(W, lambda d: (d.hmm - d.threshold).mean())
    say(f"  paired daily BA, HMM - threshold: {(W.hmm - W.threshold).mean():+.3f} [{lo:+.3f}, {hi:+.3f}] -> "
        f"{'HMM agrees better' if lo > 0 else 'not shown'}")

    say("\nIce-on / ice-off vs USGS (camera-winters where both have the event; error = method - USGS, days):")
    E = []
    for m in ["threshold", "persist3", "pelt", "hmm"]:
        r = R[R.method == m]
        for ev_, refc in (("ice_on", "ref_on"), ("ice_off", "ref_off")):
            b = r.dropna(subset=[ev_, refc])
            d = b[ev_] - b[refc]
            E.append(b.assign(method=m, event=ev_, err=d.to_numpy())[["site", "camera", "winter", "method", "event", "err"]])
            say(f"  {m:9s} {ev_:7s}: n {len(d):2d}, MAE {d.abs().mean():5.1f}, median signed {d.median():+5.1f}, "
                f"within 7 d {(d.abs() <= 7).mean():.2f}")
    E = pd.concat(E)
    E.to_csv(RES / "depth_phenology_dates.csv", index=False)
    P_ = E.pivot_table(index=["site", "camera", "winter", "event"], columns="method", values="err").reset_index()
    P_ = P_.dropna(subset=["hmm", "threshold"])
    dd = lambda d: (d.hmm.abs() - d.threshold.abs()).mean()  # noqa: E731
    lo, hi = boot(P_, dd)
    say(f"  paired date MAE, HMM - threshold (pooled on/off, n {len(P_)}): {dd(P_):+.1f} [{lo:+.1f}, {hi:+.1f}] -> "
        f"{'HMM beats threshold' if hi < 0 else 'not shown'}")
    off = E[(E.method == "hmm") & (E.event == "ice_off")]
    if len(off):
        lo, hi = boot(off, lambda d: (-d.err).mean())
        say(f"  pre-stated sign: USGS ice-off minus camera ice-off (HMM) mean {(-off.err).mean():+.1f} d [{lo:+.1f}, {hi:+.1f}] "
            f"(predicted positive)")
    on = E[(E.method == "hmm") & (E.event == "ice_on")]
    if len(on):
        lo, hi = boot(on, lambda d: (-d.err).mean())
        say(f"  USGS ice-on minus camera ice-on (HMM) mean {(-on.err).mean():+.1f} d [{lo:+.1f}, {hi:+.1f}] (descriptive)")
    h_ = R[R.method == "hmm"]
    agree = ((h_.ice_on.notna()) == (h_.ref_on.notna())).mean()
    say(f"  detection agreement (both or neither find a sustained ice period): {agree:.2f}")

    say("\nVisit days vs crew label (reference 2, locked-test visits):")
    v = V.dropna(subset=["frame"])
    say(f"  {len(V)} visits with a series; single noon frame BA {ba(v.y, v.frame):.3f} (n {len(v)}), "
        f"HMM posterior BA {ba(V.y, V.hmm):.3f} (n {len(V)}); on the same {len(v)} days HMM {ba(v.y, v.hmm):.3f}")
    say("\nSensitivity (mean ice-on / ice-off day index across camera-winters):")
    for sname, g in S.groupby("setting"):
        say(f"  {sname:12s}: ice-on {g.ice_on.mean():.1f}, ice-off {g.ice_off.mean():.1f}, runs {g.n_runs.mean():.1f}")
    m = R[R.method == "hmm"]
    say(f"  main        : ice-on {m.ice_on.mean():.1f}, ice-off {m.ice_off.mean():.1f}, runs {m.n_runs.mean():.1f}")
    (RES / "depth_phenology_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"frames": frames, "embed": embed, "usgs": usgs, "score": score}[sys.argv[1]]()
