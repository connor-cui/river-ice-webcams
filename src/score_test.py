# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Phase 3: score the LOCKED test set exactly once, following docs/phase3_protocol.md.

Two steps, so nothing is scored until every model's predictions exist:

  python src/score_test.py predict
      Fits every logistic-regression candidate on ALL dev images (same lr_cv procedure as dev CV,
      threshold 0.5) and writes test probabilities to results/phase3_test_predictions_lr.csv.
      No labels are read for the test rows and no metric is computed.
      Also builds data/processed/colab_phase3_small.zip for the LP-FT runs on Colab: dev rows + test
      image keys WITHOUT labels (the test rows carry a dummy y = 0).

  python src/score_test.py score
      Needs the LR predictions and results/phase3_test_lpft_seed{0,1,2}.csv (from Colab).
      Runs ONCE: computes the pre-specified analysis and writes results/phase3_test_SCORED.txt.
      A second run refuses unless given --deviation "<reason>", which writes to a separate dated folder.
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import lr_cv  # noqa: E402
from baselines import month_onehot  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CROP = ROOT / "data" / "processed" / "images_crop100"          # same crops the dev package was built from
DEV_EMB = ROOT / "data" / "processed" / "phase2_local_v2" / "out"
TEST_EMB = ROOT / "data" / "processed" / "phase3_test" / "out"
PRED_LR = RES / "phase3_test_predictions_lr.csv"
SENTINEL = RES / "phase3_test_SCORED.txt"
SEEDS = (0, 1, 2)
FROZEN = {"results/splits.csv": "cccf191b02c536682cfbaa8f6bf4253d",
          "results/locked_groups.csv": "55e68f944de96e59ed49eb4ea2175154"}
PRIMARY = [("probe_dinov2_vits14", "month"), ("probe_dinov2_vits14", "fdd_net")]
SECONDARY = [("probe_dinov2_vits14", "lpft_resnet18_s0"), ("probe_dinov2_vits14", "probe_resnet18"),
             ("fusion_dinov2_vits14", "probe_dinov2_vits14"), ("fusion_dinov2_vits14", "fdd_net"),
             ("lpft_resnet18_s0", "probe_resnet18"), ("lpft_resnet18_s0", "month"),
             ("probe_resnet18", "month"), ("fdd_net", "month")]
N_BOOT, BOOT_SEED = 2000, 1


def md5(path):
    """MD5 of the file with CRLF line endings, whatever the checkout uses (git stores these CSVs with LF;
    the frozen values were taken on Windows with CRLF). Same value on Windows, Linux, Mac and Colab."""
    b = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.md5(b).hexdigest()


def check_frozen():
    for rel, h in FROZEN.items():
        assert md5(ROOT / rel) == h, f"{rel} changed since the protocol was frozen"


def tables(with_test_labels):
    s = pd.read_csv(RES / "splits.csv")
    v = pd.read_csv(ROOT / "data" / "interim" / "visit_fdd.csv")[["image_key", "afdd_net", "afdd_cum"]]
    v = v.drop_duplicates("image_key")
    dev = s[s.split == "dev"].merge(v, on="image_key", how="left").reset_index(drop=True)
    test = s[s.split == "test"].merge(v, on="image_key", how="left").reset_index(drop=True)
    dev["y"] = (dev.label == "ice").astype(int)
    if with_test_labels:
        test["y"] = (test.label == "ice").astype(int)
    else:
        test = test.drop(columns=["label"])
    return dev, test


# ------------------------------------------------------------------ step 1: predictions
def embeddings(dev, test, name):
    z = np.load(DEV_EMB / f"emb_{name}.npz", allow_pickle=True)
    lk = dict(zip(z["keys"], z["emb"]))
    Xd = np.stack([lk[k] for k in dev.image_key])
    import phase2_models as pm
    import torch
    torch.set_num_threads(4)
    TEST_EMB.mkdir(parents=True, exist_ok=True)
    Xt = pm.embed(test.assign(y=0), CROP, name, TEST_EMB, batch=16)
    return Xd, Xt


def fit_predict(dev, Xd, Xt, Ed=None, Et=None, pca_dim=None):
    """Same procedure as one dev CV training fold, with ALL dev rows as the training fold."""
    use = np.ones(len(dev), bool) if Ed is None else ~np.isnan(Ed).any(axis=1)
    y, g = dev.y.to_numpy()[use], dev.group.to_numpy()[use]
    Edu = None if Ed is None else Ed[use]
    C = lr_cv.choose_C(Xd[use], y, g, Edu, pca_dim)
    f = lr_cv.Features(pca_dim).fit(Xd[use], Edu)
    clf = lr_cv._fit(f.transform(Xd[use], Edu), y, C)
    p = np.full(len(Xt), np.nan)
    ok = np.ones(len(Xt), bool) if Et is None else ~np.isnan(Et).any(axis=1)
    p[ok] = clf.predict_proba(f.transform(Xt[ok], None if Et is None else Et[ok]))[:, 1]
    return p, C


def predict():
    check_frozen()
    if SENTINEL.exists():
        sys.exit("REFUSING: the test set was already scored; re-predicting would overwrite the scored predictions.")
    dev, test = tables(with_test_labels=False)
    print(f"dev {len(dev)} images; test {len(test)} images (labels not loaded)")
    out = test[["image_key", "site", "group", "month", "mm_eval"]].copy()
    chosen = {}
    one = np.zeros((len(dev), 1)), np.zeros((len(test), 1))
    sq = lambda t, c: np.sqrt(t[[c]].to_numpy(dtype=float))  # noqa: E731
    out["p_month"], chosen["month"] = fit_predict(dev, month_onehot(dev.month), month_onehot(test.month))
    out["p_fdd_net"], chosen["fdd_net"] = fit_predict(dev, *one, sq(dev, "afdd_net"), sq(test, "afdd_net"))
    out["p_fdd_cum"], chosen["fdd_cum"] = fit_predict(dev, *one, sq(dev, "afdd_cum"), sq(test, "afdd_cum"))
    for name in ["resnet18", "dinov2_vits14"]:
        Xd, Xt = embeddings(dev, test, name)
        out[f"p_probe_{name}"], chosen[f"probe_{name}"] = fit_predict(dev, Xd, Xt)
        out[f"p_fusion_{name}"], chosen[f"fusion_{name}"] = fit_predict(
            dev, Xd, Xt, sq(dev, "afdd_net"), sq(test, "afdd_net"), pca_dim=32)
    out.to_csv(PRED_LR, index=False)
    print("chosen C:", chosen)
    print(f"wrote {PRED_LR} ({len(out)} rows; no metrics computed)")
    build_colab_package(dev, test)


def build_colab_package(dev, test):
    """Dev rows (with labels) + test keys with a dummy y = 0 and fold = 99, so Colab never sees test labels."""
    sys.path.insert(0, str(ROOT / "src"))
    from qc_images import BOTTOM_OVERRIDES, CROP_OVERRIDES, CROP_PX
    t = test[["image_key", "site", "group", "camera", "month", "winter"]].copy()
    pkg = ROOT / "data" / "processed" / "colab_phase3_small.zip"
    with zipfile.ZipFile(pkg, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("splits_dev.csv", dev.drop(columns=["afdd_net", "afdd_cum", "y"]).to_csv(index=False))
        z.writestr("test_keys_nolabels.csv", t.to_csv(index=False))
        z.writestr("crop_config.json", json.dumps({"default": CROP_PX, "overrides": CROP_OVERRIDES,
                                                   "bottom": BOTTOM_OVERRIDES}))
        for f in ("eval_utils.py", "lr_cv.py", "phase2_models.py"):
            z.write(ROOT / "src" / f, f)
    print(f"wrote {pkg} ({pkg.stat().st_size / 1e3:.0f} KB; test rows carry no labels)")


# ------------------------------------------------------------------ step 2: scoring (once)
def boot_diff(df, a, b):
    """Paired group bootstrap of bal_acc(a) - bal_acc(b): observed, 95% CI, two-sided p, resamples dropped."""
    rng = np.random.default_rng(BOOT_SEED)
    sites, ca = ev._site_counts(df, a)
    _, cb = ev._site_counts(df, b)
    idx = rng.choice(len(sites), size=(N_BOOT, len(sites)), replace=True)
    d = ev._boot_bal_acc(ca, idx) - ev._boot_bal_acc(cb, idx)
    dropped = int(np.isnan(d).sum())
    d = d[~np.isnan(d)]
    obs = ev.summary(df.y, df[a])["bal_acc"] - ev.summary(df.y, df[b])["bal_acc"]
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return obs, np.percentile(d, 2.5), np.percentile(d, 97.5), p, dropped


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def score(deviation=None):
    check_frozen()
    if SENTINEL.exists() and not deviation:
        sys.exit(f"REFUSING: the locked test set was already scored ({SENTINEL.read_text().splitlines()[0]}). "
                 "Re-scoring needs --deviation \"<reason>\" and writes to a separate folder.")
    out_dir = RES if not deviation else RES / f"phase3_test_deviation_{dt.date.today()}"
    out_dir.mkdir(exist_ok=True)
    _, test = tables(with_test_labels=True)
    pr = pd.read_csv(PRED_LR)
    lp_files = [RES / f"phase3_test_lpft_seed{s}.csv" for s in SEEDS]
    for f in [PRED_LR, *lp_files]:
        assert f.exists(), f"missing {f}"
    t = test.merge(pr.drop(columns=["site", "group", "month", "mm_eval"]), on="image_key", validate="1:1")
    for s, f in zip(SEEDS, lp_files):
        lp = pd.read_csv(f)[["image_key", f"p_lpft_resnet18_s{s}"]]
        t = t.merge(lp, on="image_key", validate="1:1")
    assert len(t) == len(test) == 209
    models = [c[2:] for c in t.columns if c.startswith("p_")]
    for m in models:
        t[f"pred_{m}"] = np.where(t[f"p_{m}"].isna(), np.nan, (t[f"p_{m}"] >= 0.5).astype(float))

    # --- headline table: every model, three subsets
    rows = []
    subsets = {"all test": t, "month-matched": t[t.mm_eval], "Jan-Feb": t[t.month.isin([1, 2])]}
    for m in models:
        for name, g in subsets.items():
            g = g[g[f"p_{m}"].notna()].copy()
            g["pred"] = g[f"pred_{m}"].astype(int)
            r = ev.summary(g.y, g.pred, g[f"p_{m}"])
            lo, hi = ev.site_bootstrap_ci(g, "bal_acc", n_boot=N_BOOT, seed=BOOT_SEED)
            r.update({"model": m, "subset": name, "bal_acc_ci": f"[{lo:.3f}, {hi:.3f}]",
                      "n_sites": g.site.nunique(), "n_sites_with_ice": g[g.y == 1].site.nunique()})
            rows.append(r)
    res = pd.DataFrame(rows)[["model", "subset", "n", "ice_prev", "n_sites", "n_sites_with_ice", "bal_acc",
                              "bal_acc_ci", "macro_f1", "roc_auc", "pr_auc", "recall_ice", "recall_open"]]

    # --- paired comparisons: 2 primary (Holm) + secondary (descriptive)
    prow = []
    for kind, pairs in [("primary", PRIMARY), ("secondary", SECONDARY)]:
        for a, b in pairs:
            for name, g in subsets.items():
                if kind == "primary" and name != "all test":
                    continue
                g = g[g[f"p_{a}"].notna() & g[f"p_{b}"].notna()]
                obs, lo, hi, p, dropped = boot_diff(g.assign(A=g[f"pred_{a}"].astype(int),
                                                             B=g[f"pred_{b}"].astype(int)), "A", "B")
                prow.append({"kind": kind, "a": a, "b": b, "subset": name, "n": len(g), "diff_bal_acc": obs,
                             "ci": f"[{lo:+.3f}, {hi:+.3f}]", "p_boot": p, "boot_dropped": dropped})
    paired = pd.DataFrame(prow)
    prim = paired.kind == "primary"
    paired.loc[prim, "p_holm"] = holm(paired.loc[prim, "p_boot"].to_numpy())
    paired.loc[prim, "holds_on_new_rivers"] = (paired.loc[prim, "p_holm"] < 0.05) & (paired.loc[prim, "diff_bal_acc"] > 0)
    paired.loc[~prim, "p_boot"] = np.nan          # secondary: CIs only, no significance claims

    # --- LP-FT seeds, per month, per site
    lps = res[res.model.str.startswith("lpft")].groupby("subset").bal_acc.agg(["mean", "min", "max"]).reset_index()
    pm_rows = []
    for m in models:
        g = t[t[f"p_{m}"].notna()].assign(pred=lambda x: x[f"pred_{m}"].astype(int), p_ice=lambda x: x[f"p_{m}"])
        pmt = ev.per_month(g).reset_index()        # keep the month column (fix 2026-11-17)
        pmt.insert(0, "model", m)
        pm_rows.append(pmt)
    per_month = pd.concat(pm_rows)
    per_site = (t.assign(correct=lambda x: x.pred_probe_dinov2_vits14 == x.y)
                .groupby(["site", "camera"]).agg(n=("y", "size"), n_ice=("y", "sum"), acc_dinov2=("correct", "mean"))
                .reset_index())

    res.to_csv(out_dir / "phase3_test_results.csv", index=False)
    paired.to_csv(out_dir / "phase3_test_paired.csv", index=False)
    lps.to_csv(out_dir / "phase3_test_lpft_seeds.csv", index=False)
    per_month.to_csv(out_dir / "phase3_test_per_month.csv", index=False)
    per_site.to_csv(out_dir / "phase3_test_per_site.csv", index=False)
    t[["image_key", "site", "group", "month", "mm_eval", "y"] + [f"p_{m}" for m in models]].to_csv(
        out_dir / "phase3_test_predictions_all.csv", index=False)
    stamp = [f"scored {dt.datetime.now().isoformat(timespec='seconds')}" + (f" DEVIATION: {deviation}" if deviation else ""),
             *[f"{k} md5 {md5(ROOT / k)}" for k in FROZEN],
             f"{PRED_LR.name} md5 {md5(PRED_LR)}", *[f"{f.name} md5 {md5(f)}" for f in lp_files]]
    (SENTINEL if not deviation else out_dir / "STAMP.txt").write_text("\n".join(stamp) + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print(paired.round(3).to_string(index=False))
    print(lps.round(3).to_string(index=False))
    print("\n".join(stamp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["predict", "package", "score"])
    ap.add_argument("--deviation", default=None)
    a = ap.parse_args()
    if a.step == "package":                # rebuild only the label-free Colab package (allowed after scoring)
        check_frozen()
        build_colab_package(*tables(with_test_labels=False))
    elif a.step == "predict":
        predict()
    else:
        score(a.deviation)
    return 0


if __name__ == "__main__":
    sys.exit(main())
