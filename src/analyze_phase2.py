# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Phase 2 analysis (dev folds only; the locked test set is not touched).

Inputs: results/oof_baselines.csv (month, FDD), results/oof_probe_local.csv (laptop probes + fusion),
        results/colab_phase2_v3/oof_lpft_seed{0,1,2}.csv (Colab LP-FT seeds).
- comparison table on all dev / month-matched / Jan-Feb, with balanced accuracy + group-bootstrap CI,
  macro-F1, ROC-AUC, PR-AUC, per-class recall;
- LP-FT: 3 seeds -> mean and SD of balanced accuracy across seeds; paired comparisons use SEED 0 only
  (a single fit, like every other model; round-2 review: a seed ensemble would get an unfair advantage);
- paired comparisons are fixed in this file BEFORE the final run, but they were chosen after the first-round
  (v1) results had been seen, so they are not pre-registered. Each uses the images both models score:
  every model vs month; fusion vs its own probe; fusion vs FDD alone (does the image add to physics?);
  LP-FT vs ResNet-18 probe; DINOv2 probe vs LP-FT; FDD vs month.
- pooled confusion matrix (all dev) for every model.
  Reported: observed difference + 95% group-bootstrap CI (2000 resamples). 30+ intervals are shown, so a
  single interval that barely excludes 0 is weak evidence.
Outputs (in --out, default results/): phase2_comparison.csv, phase2_paired.csv, phase2_lpft_seeds.csv,
phase2_per_month.csv, phase2_confusion.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # works under `python -I` too
import eval_utils as ev  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SUBSETS = ("all dev", "month-matched", "Jan-Feb")
PAIRS = [
    ("fdd_net", "month"), ("probe_resnet18", "month"), ("lpft_resnet18", "month"),
    ("probe_dinov2_vits14", "month"), ("fusion_dinov2_vits14", "month"), ("fusion_resnet18", "month"),
    ("fusion_resnet18", "probe_resnet18"), ("fusion_dinov2_vits14", "probe_dinov2_vits14"),
    ("fusion_dinov2_vits14", "fdd_net"), ("fusion_resnet18", "fdd_net"),
    ("lpft_resnet18", "probe_resnet18"), ("probe_dinov2_vits14", "lpft_resnet18"),
]


def subsets(d):
    return {"all dev": d, "month-matched": d[d.mm_eval], "Jan-Feb": d[d.month.isin([1, 2])]}


def load(oof_paths):
    """Merge the baseline predictions with one or more image-model prediction files (laptop probes,
    Colab LP-FT seeds); every file must cover exactly the same dev images."""
    base = pd.read_csv(ROOT / "results" / "oof_baselines.csv")
    d = base
    for path in oof_paths:
        img = pd.read_csv(path)
        keep = ["image_key"] + [c for c in img.columns if c.startswith("p_") and c not in d.columns]
        assert set(img.image_key) == set(base.image_key) and img.image_key.is_unique, \
            f"{path} covers different images than the baselines"
        d = d.merge(img[keep], on="image_key", how="inner")
    assert len(d) == len(base)
    seeds = sorted(c for c in d.columns if c.startswith("p_lpft_resnet18_s"))
    if seeds:
        d["p_lpft_resnet18"] = d[seeds[0]]   # seed 0 = the single pre-specified fit used in comparisons
    return d, seeds


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", nargs="+", default=[str(ROOT / "results" / "oof_probe_local.csv")] +
                    [str(ROOT / "results" / "colab_phase2_v3" / f"oof_lpft_seed{s}.csv") for s in (0, 1, 2)],
                    help="out-of-fold prediction files: laptop probes + Colab LP-FT seeds")
    ap.add_argument("--out", default=str(ROOT / "results"), help="folder for the result tables")
    a = ap.parse_args()
    global ROOT_OUT
    ROOT_OUT = Path(a.out)
    d, seeds = load(a.oof)
    models = [c[2:] for c in d.columns if c.startswith("p_") and not c.startswith("p_lpft_resnet18_s")]
    rows = []
    for m in models:
        for name, g in subsets(d).items():
            g = g[g[f"p_{m}"].notna()].copy()
            g["pred"] = (g[f"p_{m}"] >= 0.5).astype(int)
            r = ev.summary(g.y, g.pred, g[f"p_{m}"])
            lo, hi = ev.site_bootstrap_ci(g, "bal_acc", n_boot=2000, seed=1)
            r.update({"model": m, "subset": name, "bal_acc_ci": f"[{lo:.3f}, {hi:.3f}]"})
            rows.append(r)
    res = pd.DataFrame(rows)[["model", "subset", "n", "bal_acc", "bal_acc_ci", "macro_f1", "roc_auc", "pr_auc",
                              "recall_ice", "recall_open"]]
    res.to_csv(ROOT_OUT / "phase2_comparison.csv", index=False)
    pd.set_option("display.width", 170)
    print(res.pivot(index="model", columns="subset", values="bal_acc")[list(SUBSETS)]
          .round(3).sort_values("all dev").to_string())

    if seeds:   # LP-FT seed spread
        srow = []
        for c in seeds:
            for name, g in subsets(d).items():
                srow.append({"seed": c[-1], "subset": name,
                             "bal_acc": ev.summary(g.y, (g[c] >= 0.5).astype(int))["bal_acc"]})
        s = pd.DataFrame(srow)
        s.to_csv(ROOT_OUT / "phase2_lpft_seeds.csv", index=False)
        print("\nLP-FT balanced accuracy across seeds (mean +/- SD):")
        print(s.groupby("subset").bal_acc.agg(["mean", "std"]).reindex(list(SUBSETS)).round(3).to_string())

    prow = []
    for a, b in PAIRS:
        if f"p_{a}" not in d or f"p_{b}" not in d:
            continue
        for name, g in subsets(d).items():
            g = g[g[f"p_{a}"].notna() & g[f"p_{b}"].notna()].copy()
            g["pa"], g["pb"] = (g[f"p_{a}"] >= 0.5).astype(int), (g[f"p_{b}"] >= 0.5).astype(int)
            obs, lo, hi = ev.paired_site_bootstrap_diff(g, "pa", "pb", n_boot=2000, seed=2)
            prow.append({"model": a, "vs": b, "subset": name, "n": len(g), "diff": round(obs, 3),
                         "ci": f"[{lo:+.3f}, {hi:+.3f}]", "ci_excludes_0": bool(lo > 0 or hi < 0)})
    pr = pd.DataFrame(prow)
    pr.to_csv(ROOT_OUT / "phase2_paired.csv", index=False)
    print("\nPre-specified paired comparisons (observed difference, 95% group-bootstrap CI):")
    print(pr.to_string(index=False))

    cm = []
    for m in models:
        g = d[d[f"p_{m}"].notna()]
        pred = g[f"p_{m}"] >= 0.5
        cm.append({"model": m, "ice_as_ice": int(((g.y == 1) & pred).sum()), "ice_as_open": int(((g.y == 1) & ~pred).sum()),
                   "open_as_ice": int(((g.y == 0) & pred).sum()), "open_as_open": int(((g.y == 0) & ~pred).sum())})
    cm = pd.DataFrame(cm)
    cm.to_csv(ROOT_OUT / "phase2_confusion.csv", index=False)
    print("\nPooled confusion matrices (all dev):")
    print(cm.to_string(index=False))

    # per-month results for EVERY model (no post-hoc "best" choice); n_ice shows how thin small months are
    pm_rows = []
    for m in models:
        g = d[d[f"p_{m}"].notna()].copy()
        g["pred"], g["p_ice"] = (g[f"p_{m}"] >= 0.5).astype(int), g[f"p_{m}"]
        t = ev.per_month(g).reset_index()
        t["n_ice"] = g.groupby("month").y.sum().reindex(t.month).to_numpy()
        t.insert(0, "model", m)
        pm_rows.append(t)
    pmt = pd.concat(pm_rows)
    pmt.to_csv(ROOT_OUT / "phase2_per_month.csv", index=False)
    # printed example only; every model's per-month table is in phase2_per_month.csv. (DINOv2 was chosen
    # for printing after the first-round results showed it best, i.e. NOT pre-specified.)
    primary = "probe_dinov2_vits14"
    if primary in pmt.model.values:
        print(f"\n{primary} per month (all models in phase2_per_month.csv):")
        print(pmt[pmt.model == primary][["month", "n", "n_ice", "bal_acc", "roc_auc", "recall_ice", "recall_open"]]
              .round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

