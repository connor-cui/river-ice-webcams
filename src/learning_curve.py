# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""Learning curve on DEV data only: would more labelled sites still help, or has the model hit a ceiling?

For each of the 5 site-grouped dev folds, train on a random fraction of the OTHER folds' gage groups (the same
recipe as everywhere else: lr_cv, C chosen by inner grouped CV, class-balanced) and predict the held-out fold. Repeated
over 3 seeds. Fractions are of training GROUPS, since new sites are what the project is about. v1 = DINOv2-S CLS,
v2 = DINOv2-B [CLS, mean patch]. No locked-test, 2022-23 or fresh photo is read.

  python src/learning_curve.py   -> results/learning_curve_dev.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import improve_lib as il  # noqa: E402
import lr_cv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FRACS = (0.125, 0.25, 0.5, 0.75, 1.0)
SEEDS = (0, 1, 2)
EMB = {"v1 DINOv2-S CLS": "emb_vits14_cls.npz", "v2 DINOv2-B CLS+mean": "emb_vitb14_clsmean.npz"}


def main():
    d = il.dev_table()
    rows = []
    for name, f in EMB.items():
        X = il.load_emb(ROOT / "data" / "improve" / f, d.image_key).astype(np.float32)
        for frac in FRACS:
            for seed in (SEEDS if frac < 1 else (0,)):
                rng = np.random.default_rng(seed)
                p = np.full(len(d), np.nan)
                n_groups = []
                for k in range(5):
                    tr_groups = np.array(sorted(d.group[d.fold != k].unique()))
                    keep = set(rng.choice(tr_groups, max(2, int(round(frac * len(tr_groups)))), replace=False))
                    tr = np.where((d.fold != k) & d.group.isin(keep))[0]
                    te = np.where(d.fold == k)[0]
                    y, g = d.y.to_numpy()[tr], d.group.to_numpy()[tr]
                    if len(set(y)) < 2:
                        continue
                    C = lr_cv.choose_C(X[tr], y, g)
                    ft = lr_cv.Features().fit(X[tr])
                    clf = lr_cv._fit(ft.transform(X[tr]), y, C)
                    p[te] = clf.predict_proba(ft.transform(X[te]))[:, 1]
                    n_groups.append(len(keep))
                ok = ~np.isnan(p)
                s = ev.summary(d.y[ok], (p[ok] >= 0.5).astype(int), p[ok])
                rows.append({"model": name, "frac_train_groups": frac, "seed": seed,
                             "mean_train_groups": float(np.mean(n_groups)), "bal_acc": s["bal_acc"],
                             "roc_auc": s["roc_auc"], "log_loss": log_loss(d.y[ok], np.clip(p[ok], 1e-6, 1 - 1e-6)),
                             "n_scored": int(ok.sum())})
                print(rows[-1], flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "results" / "learning_curve_dev.csv", index=False)
    print(r.groupby(["model", "frac_train_groups"])[["mean_train_groups", "bal_acc", "roc_auc", "log_loss"]]
          .mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
