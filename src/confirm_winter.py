# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""Confirmation on a winter that did not exist when the models were frozen (docs/winter_2026_27_protocol.md).

Run from the project folder, in this order, after 2027-05-31:
  python src/confirm_winter.py cameras   fresh NIMS camera list (same filters) -> data/external_2026_27/cameras.csv
  python src/confirm_winter.py data      visits, pairing, QC, crops (reuses external_winter.py) -> table.csv
  python src/confirm_winter.py camcheck  one photo per camera new to the project (no labels) -> camera_sheet_*.jpg
                                         then write results/external_2026_27_camera_review.csv (camera, keep 1/0)
  python src/confirm_winter.py sheets    (optional) blind sheets of every photo for a photo check
                                         -> data/external_2026_27/check/ ; write verdicts.csv (tile, verdict)
  python src/confirm_winter.py neighbours  d-1/d+1 noon frames for the review flag (Amendment 4; no labels)
                                         -> data/external_2026_27/neighbours/
  python src/confirm_winter.py score     ONCE: v1, v2, v3 (+ review flag) -> results/external_2026_27_*.csv
--winter YYYY-YY picks another winter (default 2026-27).
"""
import datetime as dt
import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import external_winter as ew  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
MODELS = {"v1": ROOT / "models" / "dinov2_probe.joblib", "v2": ROOT / "models" / "dinov2b_clsmean_probe.joblib",
          "v3": ROOT / "models" / "v3_dinov2b_clsmean_all.joblib"}


def setup(winter):
    ew.configure(winter)
    ew.CAMS = ew.EXT / "cameras.csv"
    end = pd.Timestamp(f"{int(winter[:4]) + 1}-04-30", tz="UTC")
    return end


def too_early(end):
    return pd.Timestamp.now(tz="UTC") < end + pd.Timedelta(days=31)


def cameras(winter):
    import fetch_cameras as fc
    import http_cache as h
    end = setup(winter)
    if too_early(end):   # a list fetched mid-winter would carry stale newest-photo dates and drop later visits
        sys.exit(f"Too early: fetch the camera list after {end + pd.Timedelta(days=31):%Y-%m-%d}.")
    raw = json.loads(h.get(fc.URL, use_cache=False))         # current newest-photo dates, not the cached ones
    keep = fc.select(pd.json_normalize(raw), last_winter_end=end + pd.Timedelta(hours=23, minutes=59))
    ew.EXT.mkdir(parents=True, exist_ok=True)
    keep["list_fetched_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    keep.to_csv(ew.CAMS, index=False)
    print(f"{len(keep)} cameras -> {ew.CAMS}")


def data(winter):
    end = setup(winter)
    if too_early(end):
        sys.exit(f"Too early: {winter} field records are not complete until about {end + pd.Timedelta(days=31):%Y-%m-%d}.")
    assert ew.CAMS.exists(), "run the 'cameras' step first"
    fetched = pd.to_datetime(pd.read_csv(ew.CAMS).list_fetched_utc.iloc[0], utc=True)
    assert fetched > end, f"camera list fetched {fetched:%Y-%m-%d}, before the winter ended: rerun the 'cameras' step"
    ew.data()


def neighbours(winter):
    """Amendment 4: neighbouring-day noon frames for every photo in table.csv (frozen rules, src/neighbour_frames.py)."""
    import neighbour_frames as nf
    end = setup(winter)
    if too_early(end):
        sys.exit("Too early: run after the 'data' step.")
    table = pd.read_csv(ew.EXT / "table.csv")
    cams = pd.concat([pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv"), pd.read_csv(ew.CAMS)]).drop_duplicates("camId")
    nf.fetch(table, cams, ew.EXT / "field_measurements_raw.csv", ew.EXT / "neighbours", use_cache=False)


def review_flag_rows(d, nb_dir, photos_out=None):
    """Amendment 4: flags ranked within this winter (src/review_flag.py), on all photos (USGS label), plus item 6 on
    clear photos if verdicts exist. Saves the per-photo flags so later winters can be pooled
    (python src/review_flag.py --pool <files>)."""
    import review_flag as rf
    nb_any = nb_pre = None
    fr_file = nb_dir / "frames.csv"
    if fr_file.exists():
        fr = pd.read_csv(fr_file)
        fr = fr[fr.qc_pass & fr.image_key.isin(set(d.image_key))].reset_index(drop=True)
        m = joblib.load(MODELS["v2"])
        p_w = m["clf"].predict_proba(m["features"].transform(embed([nb_dir / "crops" / k for k in fr.frame_key], "v2")))[:, 1]             if len(fr) else np.array([])
        nb_any = rf.neighbour_disagree(d.image_key, d.p_v2, fr, p_w, (-1, 1))
        nb_pre = rf.neighbour_disagree(d.image_key, d.p_v2, fr, p_w, (-1,))
    cols = [c for c in ("image_key", "group", "y", "river", "verdict", "month") if c in d]
    w = rf.winter_flags(d[cols].reset_index(drop=True), d.p_v2.to_numpy(), nb_any, nb_pre)
    if photos_out is not None:
        w.to_csv(photos_out, index=False)
    return pd.DataFrame(rf.amendment4([w]))


def camcheck(winter):
    setup(winter)
    ew.cameras()


def sheets(winter, seed=7):
    setup(winter)
    d = pd.read_csv(ew.EXT / "table.csv").sample(frac=1, random_state=seed).reset_index(drop=True)
    d["tile"] = range(len(d))
    chk = ew.EXT / "check"
    chk.mkdir(exist_ok=True)
    for i in range(0, len(d), 20):
        sheet = np.full((4 * 250, 5 * 420, 3), 255, np.uint8)
        for j, r in enumerate(d.iloc[i:i + 20].itertuples()):
            im = cv2.imdecode(np.fromfile(str(ew.CROPS / r.image_key), np.uint8), cv2.IMREAD_COLOR)
            t = cv2.resize(im, (410, 220))
            cv2.putText(t, str(r.tile), (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            sheet[(j // 5) * 250:(j // 5) * 250 + 220, (j % 5) * 420:(j % 5) * 420 + 410] = t
        cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(chk / f"sheet_{i // 20:02d}.jpg"))
    d[["tile", "image_key"]].to_csv(chk / "key.csv", index=False)
    print(f"{len(d)} photos -> {chk}; write {chk / 'verdicts.csv'} with columns tile, verdict (I/O/P/U)")


def embed(paths, version):
    import torch
    import phase2_models as pm
    from PIL import Image
    torch.set_num_threads(4)
    name = "dinov2_vits14" if version == "v1" else "dinov2_vitb14"
    m = (pm.backbone(name) if version == "v1" else torch.hub.load("facebookresearch/dinov2", name)).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 8):
            x = torch.stack([pm.EVAL_TF(Image.open(p).convert("RGB")) for p in paths[i:i + 8]])
            if version == "v1":
                out.append(m(x).numpy())
            else:
                o = m.forward_features(x)
                out.append(torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], 1).numpy())
    return np.concatenate(out)


def amendment3(gg, name, primary, n_boot=2000, seed=1):
    """Amendment 3 (2026-11-18, before any data): outcome in three parts, smallest detectable difference, exact tests
    on the discordant photos, and a paired log-loss difference. gg has y, A (v2 0/1), B (v1 0/1), p_v2, p_v1, group."""
    from scipy.stats import binomtest
    from sklearn.metrics import log_loss
    obs, lo, hi = ev.paired_site_bootstrap_diff(gg, "A", "B", n_boot=n_boot, seed=seed)
    outcome = "v2 better" if lo > 0 else ("no gain of 0.02 or more" if hi < 0.02 else "inconclusive")
    disc = gg.A != gg.B
    ice, opn = gg.y == 1, gg.y == 0
    mde = 2.8 * np.sqrt(0.25 * (disc[ice].mean() / ice.sum() + disc[opn].mean() / opn.sum()) * 1.1)
    right_a, right_b = (gg.A == gg.y) & disc, (gg.B == gg.y) & disc
    n_a, n_b = int(right_a.sum()), int(right_b.sum())
    p_mcn = binomtest(n_a, n_a + n_b).pvalue if n_a + n_b else np.nan
    net = (right_a.astype(int) - right_b.astype(int)).groupby(gg.group).sum()
    up, down = int((net > 0).sum()), int((net < 0).sum())
    p_sign = binomtest(up, up + down).pvalue if up + down else np.nan
    g2 = gg.reset_index(drop=True)
    w = np.where(g2.y == 1, 0.5 / ice.sum(), 0.5 / opn.sum())          # class-balanced, like balanced accuracy

    def ll(h, col):
        return log_loss(h.y, np.clip(h[col], 1e-6, 1 - 1e-6), sample_weight=w[h.index], labels=[0, 1])

    groups = {k: v.index.to_numpy() for k, v in g2.groupby("group")}
    keys, rng, diffs = np.array(list(groups)), np.random.default_rng(seed), []
    for _ in range(n_boot):
        h = g2.loc[np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])]
        if h.y.nunique() == 2:
            diffs.append(ll(h, "p_v2") - ll(h, "p_v1"))
    lld = ll(g2, "p_v2") - ll(g2, "p_v1")
    return [{"comparison": "v2 - v1 (Amendment 3 outcome)", "photos": name, "kind": "PRIMARY outcome" if primary else "secondary",
             "n": len(gg), "n_ice": int(ice.sum()), "diff": obs, "ci": f"[{lo:+.3f}, {hi:+.3f}]", "outcome": outcome,
             "mde80": mde, "discordant": int(disc.sum()), "v2_right_v1_wrong": n_a, "v1_right_v2_wrong": n_b,
             "exact_mcnemar_p": p_mcn, "group_sign_test": f"{up} groups favour v2, {down} favour v1, p={p_sign:.3f}"},
            {"comparison": "v2 - v1 balanced log loss (negative = v2 better)", "photos": name, "kind": "key secondary (Amendment 3)",
             "n": len(gg), "n_ice": int(ice.sum()), "diff": lld,
             "ci": f"[{np.percentile(diffs, 2.5):+.4f}, {np.percentile(diffs, 97.5):+.4f}]",
             "v2_better": bool(np.percentile(diffs, 97.5) < 0)}]


def score(winter):
    setup(winter)
    if ew.SENTINEL.exists():
        sys.exit(f"REFUSING: already scored ({ew.SENTINEL.read_text().splitlines()[0]})")
    d = pd.read_csv(ew.EXT / "table.csv")
    rev = pd.read_csv(RES / f"{ew.PREFIX}_camera_review.csv")
    d = d[~d.camera.isin(set(rev[rev.keep == 0].camera))].reset_index(drop=True)
    paths = [ew.CROPS / k for k in d.image_key]
    X1, Xb = embed(paths, "v1"), embed(paths, "v2")
    for k, path in MODELS.items():
        m = joblib.load(path)
        d[f"p_{k}"] = m["clf"].predict_proba(m["features"].transform(X1 if k == "v1" else Xb))[:, 1]
        d[f"pred_{k}"] = (d[f"p_{k}"] >= 0.5).astype(int)
    vfile = ew.EXT / "check" / "verdicts.csv"
    if vfile.exists():
        v = pd.read_csv(ew.EXT / "check" / "key.csv").merge(pd.read_csv(vfile), on="tile")
        d = d.merge(v[["image_key", "verdict"]], on="image_key", how="left")
    s = pd.read_csv(RES / "splits.csv")
    # river type: the table's own slice (dev / >10 km from every dev gage / near a dev gage), with locked-test
    # gages (also >10 km from dev) reported on their own
    d["river"] = np.where(d.site.isin(set(s[s.split == "test"].site)), "locked-test river",
                          d.slice.map({"C_seen_river": "dev river", "B_new_river": "river new to the project",
                                       "near_dev_not_dev": "near a dev river (< 10 km)"}))
    sets = {"all photos, USGS label": (d, "y")}
    if "verdict" in d:
        c = d[d.verdict.isin(["I", "O"])].assign(y_photo=lambda x: (x.verdict == "I").astype(int))
        sets["clear photos, photo truth"] = (c, "y_photo")
    for r in ("dev river", "locked-test river", "river new to the project", "near a dev river (< 10 km)"):
        sets[f"{r}, USGS label"] = (d[d.river == r], "y")
    rows = []
    for name, (g, truth) in sets.items():
        if len(g) == 0 or g[truth].nunique() < 2:
            rows.append({"photos": name, "n": len(g), "note": "one class only"})
            continue
        for k in MODELS:
            gg = g.assign(y=g[truth], pred=g[f"pred_{k}"])
            r = ev.summary(gg.y, gg.pred, g[f"p_{k}"])
            lo, hi = ev.site_bootstrap_ci(gg, "bal_acc", n_boot=2000, seed=1)
            rows.append({"photos": name, "model": k, "n": len(g), "n_ice": int(gg.y.sum()), "bal_acc": r["bal_acc"],
                         "ci": f"[{lo:.3f}, {hi:.3f}]", "roc_auc": r["roc_auc"]})
    res = pd.DataFrame(rows)
    pm_rows = []                                              # per month (descriptive, as the plan says)
    for k in MODELS:
        t = ev.per_month(d.assign(pred=d[f"pred_{k}"], p_ice=d[f"p_{k}"])).reset_index()
        t.insert(0, "model", k)
        pm_rows.append(t)
    pd.concat(pm_rows).to_csv(RES / f"{ew.PREFIX}_per_month.csv", index=False)
    prim = []
    for name in [n for n in ("all photos, USGS label", "clear photos, photo truth") if n in sets]:
        g, truth = sets[name]
        gg = g.assign(y=g[truth], A=g.pred_v2, B=g.pred_v1)
        obs, lo, hi = ev.paired_site_bootstrap_diff(gg, "A", "B", n_boot=2000, seed=1)
        prim.append({"comparison": "v2 - v1", "photos": name, "kind": "original rule (superseded by Amendment 3 outcome)",
                     "n": len(g), "n_ice": int(gg.y.sum()), "diff": obs, "ci": f"[{lo:+.3f}, {hi:+.3f}]",
                     "v2_better": bool(lo > 0), "too_small": bool(gg.y.sum() < 30)})
        # Amendment 2: fewer false "ice" calls (open-water recall) is a key secondary; ice recall shown beside it
        for metric, kind in (("recall_open", "key secondary (Amendment 2)"), ("recall_ice", "descriptive")):
            obs, lo, hi = ev.paired_site_bootstrap_diff(gg, "A", "B", metric=metric, n_boot=2000, seed=1)
            prim.append({"comparison": f"v2 - v1 {metric}", "photos": name, "kind": kind, "n": len(g),
                         "n_ice": int(gg.y.sum()), "diff": obs, "ci": f"[{lo:+.3f}, {hi:+.3f}]",
                         "v2_better": bool(lo > 0), "too_small": bool((gg.y == 0).sum() < 30) if metric == "recall_open"
                         else bool(gg.y.sum() < 30)})
        # Amendment 3: photo truth is primary when Connor's photo check exists; otherwise the USGS label is
        primary_set = "clear photos, photo truth" if "clear photos, photo truth" in sets else "all photos, USGS label"
        prim += amendment3(gg, name, primary=(name == primary_set))
    if "verdict" in d:   # Amendment 3: best score any image model could get against the USGS label
        oracle = np.where(d.verdict.isin(["I", "O"]), (d.verdict == "I").astype(int), d.y)
        prim.append({"comparison": "label ceiling (oracle right on every clear photo)", "photos": "all photos, USGS label",
                     "kind": "descriptive (Amendment 3)", "n": len(d), "n_ice": int(d.y.sum()),
                     "diff": ev.summary(d.y, oracle)["bal_acc"]})
    prim = pd.DataFrame(prim)
    flag_rows = review_flag_rows(d, ew.EXT / "neighbours", RES / f"{ew.PREFIX}_review_flag_photos.csv")  # Amendment 4
    flag_rows.to_csv(RES / f"{ew.PREFIX}_review_flag.csv", index=False)
    res.to_csv(RES / f"{ew.PREFIX}_results.csv", index=False)
    prim.to_csv(RES / f"{ew.PREFIX}_primary.csv", index=False)
    d.drop(columns=[c for c in ("mean_grey", "std_grey", "lap_var", "kb", "read_ok") if c in d]).to_csv(
        RES / f"{ew.PREFIX}_predictions.csv", index=False)
    ew.SENTINEL.write_text(f"scored {dt.datetime.now().isoformat(timespec='seconds')}\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print(prim.round(3).to_string(index=False))
    print(flag_rows.round(3).to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[1:]
    winter = args[args.index("--winter") + 1] if "--winter" in args else "2026-27"
    step = args[0] if args else ""
    steps = {"cameras": cameras, "data": data, "neighbours": neighbours, "camcheck": camcheck, "sheets": sheets,
             "score": score}
    if step not in steps:
        sys.exit(__doc__)
    steps[step](winter)
