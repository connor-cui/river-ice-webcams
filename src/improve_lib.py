# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Shared helpers for the improvement experiments (DEV images only; the locked test is never read here).

Every candidate is judged the same way as the current model:
- the 5 locked site-grouped dev folds (plus optional REPEATS: extra group-wise fold assignments with other seeds,
  to see how much a gain depends on one particular split);
- logistic regression with C chosen by inner grouped CV (lr_cv), class weights, threshold 0.5;
- balanced accuracy with a 95% group-bootstrap CI, and the paired difference to the current model
  (DINOv2-small CLS probe) on the same images.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import lr_cv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EMB = ROOT / "data" / "processed" / "phase2_local_v2" / "out"


def dev_table():
    s = pd.read_csv(ROOT / "results" / "splits.csv")
    d = s[s.split == "dev"].reset_index(drop=True)
    d["y"] = (d.label == "ice").astype(int)
    v = pd.read_csv(ROOT / "data" / "interim" / "visit_fdd.csv")[["image_key", "afdd_net"]].drop_duplicates("image_key")
    return d.merge(v, on="image_key", how="left")


def load_emb(path, keys):
    z = np.load(path, allow_pickle=True)
    lk = dict(zip(z["keys"], z["emb"]))
    return np.stack([lk[k] for k in keys])


def repeat_folds(d, seeds=(1, 2)):
    """Extra fold columns: StratifiedGroupKFold by gage group, stratified by label, other seeds."""
    out = {}
    for s in seeds:
        f = np.zeros(len(d), int)
        for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(d, d.y, d.group)):
            f[te] = k
        out[f"fold_r{s}"] = f
    return out


def oof(d, X, E=None, pca_dim=None, fold_col="fold"):
    dd = d.assign(fold=d[fold_col]) if fold_col != "fold" else d
    p, _ = lr_cv.lr_oof(dd, X, E=E, pca_dim=pca_dim)
    return p


def score(d, p, ref=None, name=""):
    """Balanced accuracy + CI; if ref (reference probabilities) is given, paired difference + CI."""
    ok = ~np.isnan(p) if ref is None else ~(np.isnan(p) | np.isnan(ref))
    g = d[ok].assign(pred=(p[ok] >= 0.5).astype(int))
    b = ev.summary(g.y, g.pred, p[ok])
    lo, hi = ev.site_bootstrap_ci(g, "bal_acc", n_boot=2000, seed=1)
    row = {"candidate": name, "n": int(ok.sum()), "bal_acc": b["bal_acc"], "ci": f"[{lo:.3f}, {hi:.3f}]",
           "roc_auc": b["roc_auc"], "mm_bal_acc": np.nan}
    mm = g[g.mm_eval]
    if len(mm) and mm.y.nunique() == 2:
        row["mm_bal_acc"] = ev.summary(mm.y, mm.pred)["bal_acc"]
    if ref is not None:
        g = g.assign(A=g.pred, B=(ref[ok] >= 0.5).astype(int))
        obs, dlo, dhi = ev.paired_site_bootstrap_diff(g, "A", "B", n_boot=2000, seed=1)
        row.update({"diff_vs_current": obs, "diff_ci": f"[{dlo:+.3f}, {dhi:+.3f}]", "diff_lo": dlo})
    return row
