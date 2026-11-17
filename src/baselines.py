# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Floors every model must beat, on the 5 site-grouped DEV folds only (locked test untouched).

- majority: always predict "open"
- month_only: logistic regression on one-hot month, class weights recomputed per training fold.
  This measures how much the season shortcut is worth on its own.
Out-of-fold predictions -> results/oof_baselines.csv; summary -> results/baselines_dev.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import eval_utils as ev

ROOT = Path(__file__).resolve().parent.parent
MONTHS = [11, 12, 1, 2, 3, 4]


def month_onehot(months):
    return np.array([[int(m == k) for k in MONTHS] for m in months])


def main():
    s = pd.read_csv(ROOT / "results" / "splits.csv")
    dev = s[s.split == "dev"].copy()
    dev["y"] = (dev.label == "ice").astype(int)
    dev["pred_majority"], dev["p_majority"] = 0, 0.0
    dev["pred_month"], dev["p_month"] = 0, 0.0

    for k in sorted(dev.fold.unique()):
        tr, te = dev[dev.fold != k], dev[dev.fold == k]
        clf = LogisticRegression(class_weight=ev.class_weights(tr.y))
        clf.fit(month_onehot(tr.month), tr.y)
        p = clf.predict_proba(month_onehot(te.month))[:, 1]
        dev.loc[te.index, "p_month"] = p
        dev.loc[te.index, "pred_month"] = (p >= 0.5).astype(int)

    rows = []
    for name in ("majority", "month"):
        d = dev.rename(columns={f"pred_{name}": "pred", f"p_{name}": "p_ice"})
        for subset, g in [("all dev", d), ("month-matched", d[d.mm_eval]),
                          ("Jan-Feb", d[d.month.isin([1, 2])])]:
            r = ev.summary(g.y, g.pred, g.p_ice)
            lo, hi = ev.site_bootstrap_ci(g, "bal_acc", n_boot=1000, seed=1)
            r.update({"model": name, "subset": subset, "bal_acc_ci": f"[{lo:.2f}, {hi:.2f}]"})
            rows.append(r)
    res = pd.DataFrame(rows)[["model", "subset", "n", "ice_prev", "bal_acc", "bal_acc_ci",
                              "macro_f1", "roc_auc", "recall_ice", "recall_open"]]
    pd.set_option("display.width", 160)
    print(res.round(3).to_string(index=False))
    print("\nMonth-only model, per month (dev, out-of-fold):")
    pm = ev.per_month(dev.rename(columns={"pred_month": "pred", "p_month": "p_ice"}))
    print(pm[["n", "ice_prev", "recall_ice", "recall_open"]].round(2).to_string())

    res.to_csv(ROOT / "results" / "baselines_dev.csv", index=False)
    dev[["image_key", "site", "month", "fold", "mm_eval", "y", "p_month", "pred_month"]].to_csv(
        ROOT / "results" / "oof_baselines.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
