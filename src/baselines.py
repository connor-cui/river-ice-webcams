# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Non-image baselines on the 5 locked, group-wise dev folds (locked test untouched).

All use lr_cv (same tuning budget as the image probes):
  month     one-hot month                  -> how much the season shortcut is worth on its own
  fdd_net   sqrt(AFDD_net)  (primary physics baseline; Stefan: ice thickness ~ sqrt(AFDD))
  fdd_cum   sqrt(AFDD_cum)  (secondary version)
FDD models are scored only on images that have AFDD.
Outputs: results/oof_baselines.csv (p_* columns), results/baselines_dev.csv
(supersedes fdd_baseline.py, refinement round 1)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # works with python -I too (2026-11-17)
import eval_utils as ev  # noqa: E402
import lr_cv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MONTHS = [11, 12, 1, 2, 3, 4]


def month_onehot(months):
    return np.array([[int(m == k) for k in MONTHS] for m in months], dtype=float)


def load_dev():
    s = pd.read_csv(ROOT / "results" / "splits.csv")
    v = pd.read_csv(ROOT / "data" / "interim" / "visit_fdd.csv")[["image_key", "afdd_net", "afdd_cum"]]
    d = s[s.split == "dev"].merge(v, on="image_key", how="left").reset_index(drop=True)
    d["y"] = (d.label == "ice").astype(int)
    return d


def score_table(d, models):
    rows = []
    subsets = {"all dev": d, "month-matched": d[d.mm_eval], "Jan-Feb": d[d.month.isin([1, 2])]}
    for m in models:
        for name, g in subsets.items():
            g = g[g[f"p_{m}"].notna()].copy()
            g["pred"] = (g[f"p_{m}"] >= 0.5).astype(int)
            r = ev.summary(g.y, g.pred, g[f"p_{m}"])
            lo, hi = ev.site_bootstrap_ci(g, "bal_acc", n_boot=2000, seed=1)
            r.update({"model": m, "subset": name, "bal_acc_ci": f"[{lo:.3f}, {hi:.3f}]"})
            rows.append(r)
    return pd.DataFrame(rows)[["model", "subset", "n", "ice_prev", "bal_acc", "bal_acc_ci", "macro_f1",
                               "roc_auc", "pr_auc", "recall_ice", "recall_open"]]


def main():
    d = load_dev()
    print(f"Dev images: {len(d)}; with AFDD: {d.afdd_net.notna().sum()}")
    feats = {"month": month_onehot(d.month)}
    X_dummy = np.zeros((len(d), 1))
    d["p_month"], info_m = lr_cv.lr_oof(d, feats["month"])
    d["p_fdd_net"], info_n = lr_cv.lr_oof(d, X_dummy, E=np.sqrt(d[["afdd_net"]].to_numpy(dtype=float)))
    d["p_fdd_cum"], info_c = lr_cv.lr_oof(d, X_dummy, E=np.sqrt(d[["afdd_cum"]].to_numpy(dtype=float)))
    print("Chosen C per fold:", {"month": [i["C"] for i in info_m], "fdd_net": [i["C"] for i in info_n]})
    print("fdd_net coefficient per fold (standardised sqrt AFDD):", [round(i["last_coef"], 2) for i in info_n])

    res = score_table(d, ["month", "fdd_net", "fdd_cum"])
    pd.set_option("display.width", 170)
    print(res.round(3).to_string(index=False))
    res.to_csv(ROOT / "results" / "baselines_dev.csv", index=False)
    d[["image_key", "site", "group", "month", "fold", "mm_eval", "y", "p_month", "p_fdd_net", "p_fdd_cum"]].to_csv(
        ROOT / "results" / "oof_baselines.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
