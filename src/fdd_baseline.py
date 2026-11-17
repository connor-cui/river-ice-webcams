# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""SUPERSEDED (refinement round 1): use baselines.py, which runs month + FDD through the shared lr_cv code.
Kept for the record only. It CANNOT reproduce the first-round file results/fdd_baseline_dev.csv (that came from
the v1 splits, n = 1,204); it reads today's splits. To protect the old files it refuses to run unless given
--rerun, and then writes *_rerun.csv files instead (fix 2026-11-17).

Phase 2: FDD-only physics baseline vs month-only, on the 5 site-grouped DEV folds.

Only images that have AFDD are used, and every model is scored on exactly these images.
Models (logistic regression, class weights recomputed per training fold, threshold 0.5):
  month       one-hot month
  fdd_net     sqrt(AFDD_net)   <- primary physics baseline (Stefan: thickness ~ sqrt(AFDD))
  fdd_cum     sqrt(AFDD_cum)   <- secondary version
Outputs: results/fdd_baseline_dev.csv, results/oof_fdd.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
from baselines import month_onehot  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

FEATURES = {
    "month": lambda d: month_onehot(d.month),
    "fdd_net": lambda d: np.sqrt(d[["afdd_net"]].values),
    "fdd_cum": lambda d: np.sqrt(d[["afdd_cum"]].values),
}


def main():
    if "--rerun" not in sys.argv:
        sys.exit("fdd_baseline.py is superseded by baselines.py (see README). Use --rerun to run it anyway; "
                 "it then writes results/*_rerun.csv and never touches the first-round files.")
    s = pd.read_csv(ROOT / "results" / "splits.csv")
    v = pd.read_csv(ROOT / "data" / "interim" / "visit_fdd.csv")
    d = s[s.split == "dev"].merge(v[["image_key", "afdd_net", "afdd_cum"]], on="image_key", how="left")
    n0 = len(d)
    d = d.dropna(subset=["afdd_net"]).reset_index(drop=True)
    print(f"Dev images with AFDD: {len(d)}/{n0}")
    d["y"] = (d.label == "ice").astype(int)

    for name, feat in FEATURES.items():
        d[f"p_{name}"], d[f"pred_{name}"] = 0.0, 0
        for k in sorted(d.fold.unique()):
            tr, te = d[d.fold != k], d[d.fold == k]
            clf = LogisticRegression(class_weight=ev.class_weights(tr.y)).fit(feat(tr), tr.y)
            p = clf.predict_proba(feat(te))[:, 1]
            d.loc[te.index, f"p_{name}"] = p
            d.loc[te.index, f"pred_{name}"] = (p >= 0.5).astype(int)

    rows = []
    subsets = [("all dev", d), ("month-matched", d[d.mm_eval]), ("Jan-Feb", d[d.month.isin([1, 2])])]
    for name in FEATURES:
        for sub, g in subsets:
            gg = g.rename(columns={f"pred_{name}": "pred", f"p_{name}": "p_ice"})
            r = ev.summary(gg.y, gg.pred, gg.p_ice)
            lo, hi = ev.site_bootstrap_ci(gg, "bal_acc", n_boot=1000, seed=1)
            r.update({"model": name, "subset": sub, "bal_acc_ci": f"[{lo:.2f}, {hi:.2f}]"})
            rows.append(r)
    res = pd.DataFrame(rows)[["model", "subset", "n", "ice_prev", "bal_acc", "bal_acc_ci",
                              "roc_auc", "macro_f1", "recall_ice", "recall_open"]]
    pd.set_option("display.width", 160)
    print(res.round(3).to_string(index=False))

    print("\nPaired site bootstrap, balanced accuracy difference (fdd_net - month):")
    for sub, g in subsets:
        mean, lo, hi = ev.paired_site_bootstrap_diff(g, "pred_fdd_net", "pred_month", n_boot=1000, seed=2)
        print(f"  {sub:14s} {mean:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")

    print("\nfdd_net per month (out-of-fold):")
    pm = ev.per_month(d.rename(columns={"pred_fdd_net": "pred", "p_fdd_net": "p_ice"}))
    print(pm[["n", "ice_prev", "bal_acc", "roc_auc", "recall_ice", "recall_open"]].round(2).to_string())

    res.to_csv(ROOT / "results" / "fdd_baseline_dev_rerun.csv", index=False)
    d[["image_key", "site", "month", "fold", "mm_eval", "y"] + [c for c in d.columns if c.startswith(("p_", "pred_"))]
      ].to_csv(ROOT / "results" / "oof_fdd_rerun.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
