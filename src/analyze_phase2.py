# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Phase 2 analysis of the Colab out-of-fold predictions (results/colab_phase2/oof_phase2.csv).

- comparison table on all dev / month-matched / Jan-Feb (same images for every model;
  fusion models are compared on the images that have AFDD)
- paired site bootstrap of balanced-accuracy differences: each model vs month-only, and vs the best
- per-month balanced accuracy for the best image model
Outputs: results/phase2_comparison.csv, results/phase2_paired.csv
"""
import sys
from pathlib import Path

import pandas as pd

import eval_utils as ev

ROOT = Path(__file__).resolve().parent.parent


def main():
    oof = pd.read_csv(ROOT / "results" / "colab_phase2" / "oof_phase2.csv")
    month = pd.read_csv(ROOT / "results" / "oof_baselines.csv")[["image_key", "p_month"]]
    fdd = pd.read_csv(ROOT / "results" / "oof_fdd.csv")[["image_key", "p_fdd_net"]]
    d = oof.merge(month, on="image_key", how="left").merge(fdd, on="image_key", how="left")
    models = ["month", "fdd_net"] + [c[2:] for c in oof.columns if c.startswith("p_")]
    for m in models:
        d[f"pred_{m}"] = (d[f"p_{m}"] >= 0.5).astype("Int64").where(d[f"p_{m}"].notna())

    subsets = {"all dev": d, "month-matched": d[d.mm_eval], "Jan-Feb": d[d.month.isin([1, 2])]}
    rows = []
    for m in models:
        for name, g in subsets.items():
            g = g[g[f"p_{m}"].notna()].rename(columns={f"pred_{m}": "pred", f"p_{m}": "p_ice"})
            g["pred"] = g["pred"].astype(int)
            r = ev.summary(g.y, g.pred, g.p_ice)
            lo, hi = ev.site_bootstrap_ci(g, "bal_acc", n_boot=1000, seed=1)
            r.update({"model": m, "subset": name, "bal_acc_ci": f"[{lo:.2f}, {hi:.2f}]"})
            rows.append(r)
    res = pd.DataFrame(rows)[["model", "subset", "n", "bal_acc", "bal_acc_ci", "roc_auc", "recall_ice", "recall_open"]]
    res.to_csv(ROOT / "results" / "phase2_comparison.csv", index=False)
    pd.set_option("display.width", 160)
    print(res.pivot(index="model", columns="subset", values="bal_acc")
          [["all dev", "month-matched", "Jan-Feb"]].round(3).sort_values("all dev").to_string())

    # paired comparisons on images where both models have predictions (all have except fdd/fusion)
    best = res[res.subset == "all dev"].sort_values("bal_acc").model.iloc[-1]
    pairs = [(m, "month") for m in models if m != "month"] + [(m, best) for m in models if m not in (best, "month")]
    prow = []
    for a, b in pairs:
        for name, g in subsets.items():
            g = g[g[f"p_{a}"].notna() & g[f"p_{b}"].notna()].copy()
            g["pa"], g["pb"] = g[f"pred_{a}"].astype(int), g[f"pred_{b}"].astype(int)
            mean, lo, hi = ev.paired_site_bootstrap_diff(g, "pa", "pb", n_boot=1000, seed=2)
            prow.append({"model": a, "vs": b, "subset": name, "diff": round(mean, 3),
                         "ci": f"[{lo:+.3f}, {hi:+.3f}]", "excludes_0": lo > 0 or hi < 0})
    pr = pd.DataFrame(prow)
    pr.to_csv(ROOT / "results" / "phase2_paired.csv", index=False)
    print(f"\nPaired balanced-accuracy differences (best = {best}):")
    print(pr.to_string(index=False))

    g = d[d[f"p_{best}"].notna()].rename(columns={f"pred_{best}": "pred", f"p_{best}": "p_ice"})
    g["pred"] = g["pred"].astype(int)  # fusion models have no prediction where AFDD is missing
    print(f"\n{best} per month:")
    print(ev.per_month(g)[["n", "ice_prev", "bal_acc", "roc_auc", "recall_ice", "recall_open"]].round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
