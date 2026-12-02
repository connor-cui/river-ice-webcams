# AI-assisted (Claude), 2026-12-02, see ai_log.md
"""Diagnostics for every method in the method round, from saved out-of-fold predictions (data/unlab/oof/*.npz).
Checklist from reports/Diagnostic metrics for ice classifier.md. Dev only (selection data).

For each method and each fold assignment it computes, then averages over the 3 assignments:
  threshold-dependent : accuracy, balanced accuracy (= macro recall), weighted recall (= accuracy), sensitivity,
                        specificity, precision (PPV), NPV, F1 (ice), macro F1, MCC, Cohen's kappa, Youden J
  threshold-free      : AUROC, PR-AUC (average precision; baseline = prevalence), KS separation
  probability quality : Brier and its Murphy decomposition (reliability, resolution, uncertainty), log loss,
                        ECE (equal-mass and equal-width, 10 bins), calibration intercept and slope (logistic
                        recalibration on the logit), mean predicted ice share vs true prevalence
  threshold           : BA-optimal threshold per fold assignment, its spread, BA at that threshold (= ranking
                        quality without the cut), BA lost to the 0.5 cut
  groups              : per-gage error SD, worst-decile gage error, between-gage variation ratio (round H)
  slices              : BA / error by season (Nov-Dec, Jan-Feb, Mar-Apr), sensitivity and specificity by season,
                        error by Claude's photo verdict where one exists (I/O agree, contradicts label, partial,
                        unusable; dev verdicts cover a biased 14%)
  vs v1               : error overlap (both wrong / only new / only v1), McNemar exact p (photo level), and the
                        paired gage-bootstrap CI for ΔBA and ΔAUROC (locked folds)
  python methods_diag.py  -> results/methods_diagnostics.csv, results/methods_diagnostics_slices.csv,
                             results/methods_diagnostics.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, cohen_kappa_score, f1_score, log_loss, matthews_corrcoef,
                             roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import methods_eval as me  # noqa: E402

FOLDS = ("fold", "fold_r1", "fold_r2")


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def brier_decomp(y, p, bins=10):
    """Murphy decomposition on equal-mass bins: Brier ~ reliability - resolution + uncertainty."""
    o = np.argsort(p)
    rel = res = 0.0
    ybar = y.mean()
    for b in np.array_split(o, bins):
        nk = len(b)
        rel += nk * (p[b].mean() - y[b].mean()) ** 2
        res += nk * (y[b].mean() - ybar) ** 2
    n = len(y)
    return rel / n, res / n, ybar * (1 - ybar)


def ece_width(y, p, bins=10):
    e, n = 0.0, len(p)
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo)
        if m.any():
            e += m.sum() / n * abs(y[m].mean() - p[m].mean())
    return e


def full_metrics(y, p, thr=0.5):
    y, p = np.asarray(y).astype(int), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    pred = (p >= thr).astype(int)
    tp, tn = ((pred == 1) & (y == 1)).sum(), ((pred == 0) & (y == 0)).sum()
    fp, fn = ((pred == 1) & (y == 0)).sum(), ((pred == 0) & (y == 1)).sum()
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    rel, res, unc = brier_decomp(y, p)
    cal = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
    ths = np.unique(np.round(p, 3))
    bas = [0.5 * (((p >= t) & (y == 1)).sum() / y.sum() + ((p < t) & (y == 0)).sum() / (1 - y).sum()) for t in ths]
    j = int(np.argmax(bas))
    return {"accuracy": (tp + tn) / len(y), "ba": 0.5 * (sens + spec), "weighted_recall": (tp + tn) / len(y),
            "sensitivity": sens, "specificity": spec, "precision": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1),
            "f1": f1_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"), "mcc": matthews_corrcoef(y, pred),
            "kappa": cohen_kappa_score(y, pred), "pabak": 2 * (tp + tn) / len(y) - 1,
            "pos_agreement": 2 * tp / max(2 * tp + fp + fn, 1), "neg_agreement": 2 * tn / max(2 * tn + fp + fn, 1),
            "youden_j": sens + spec - 1,
            "auroc": roc_auc_score(y, p), "prauc": average_precision_score(y, p), "prauc_baseline": y.mean(),
            "ks": ks_2samp(p[y == 1], p[y == 0]).statistic,
            "brier": np.mean((p - y) ** 2), "brier_reliability": rel, "brier_resolution": res, "brier_uncertainty": unc,
            "logloss": log_loss(y, p), "ece_mass": me.ece(y, p), "ece_width": ece_width(y, p),
            "cal_intercept": float(cal.intercept_[0]), "cal_slope": float(cal.coef_[0][0]),
            "pred_ice_share": pred.mean(), "mean_p": p.mean(), "true_prev": y.mean(),
            "best_thr": float(ths[j]), "ba_at_best_thr": float(bas[j]), "ba_lost_to_cut": float(bas[j]) - 0.5 * (sens + spec)}


def group_stats(dev, p):
    """Per-gage spread (gages with >= 5 photos), WILDS-style 10th-percentile gage accuracy, and the ANOVA estimate of
    the intraclass correlation of errors within gages (observed scale; 0 = errors not clustered by gage)."""
    e = ((p >= .5).astype(int) != dev.y).astype(float)
    df = pd.DataFrame({"g": dev.group, "e": e})
    g = df.groupby("g").e.agg(["mean", "size"])
    gg = g[g["size"] >= 5]
    k, n = len(g), len(df)
    n0 = (n - (g["size"] ** 2).sum() / n) / (k - 1)
    msb = (g["size"] * (g["mean"] - df.e.mean()) ** 2).sum() / (k - 1)
    msw = ((df.e - df.g.map(g["mean"])) ** 2).sum() / (n - k)
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    return {"gage_err_sd": gg["mean"].std(), "worst_decile_gage_err": gg["mean"].quantile(0.9),
            "p10_gage_accuracy": 1 - gg["mean"].quantile(0.9), "error_icc": icc}


def slices(dev, p, verdict):
    pred = (p >= .5).astype(int)
    season = np.select([dev.month.isin([11, 12]), dev.month.isin([1, 2])], ["Nov-Dec", "Jan-Feb"], "Mar-Apr")
    rows = []
    for s in ("Nov-Dec", "Jan-Feb", "Mar-Apr"):
        m = season == s
        y = dev.y[m].to_numpy()
        rows.append({"slice": f"season {s}", "n": int(m.sum()), "error": float((pred[m] != y).mean()),
                     "sensitivity": float((pred[m][y == 1] == 1).mean()) if (y == 1).any() else np.nan,
                     "specificity": float((pred[m][y == 0] == 0).mean()) if (y == 0).any() else np.nan})
    v = dev.image_key.map(verdict)
    kinds = {"photo agrees with label": ((v == "I") & (dev.y == 1)) | ((v == "O") & (dev.y == 0)),
             "photo contradicts label": ((v == "O") & (dev.y == 1)) | ((v == "I") & (dev.y == 0)),
             "partial ice": v == "P", "unusable": v == "U"}
    for k, m in kinds.items():
        m = m.to_numpy()
        if m.any():
            rows.append({"slice": f"verdict: {k}", "n": int(m.sum()),
                         "error": float((pred[m] != dev.y.to_numpy()[m]).mean())})
    return rows


def md(df, index=False):
    """Markdown table without the tabulate package."""
    d = df.reset_index() if index else df
    nl = chr(10)
    head = "| " + " | ".join(map(str, d.columns)) + " |" + nl + "|" + "---|" * len(d.columns) + nl
    return head + "".join("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" + nl for r in d.values)


def main():
    dev, _ = me.table()
    verdict = pd.read_csv(me.RES / "photo_verdicts.csv").drop_duplicates("image_key").set_index("image_key").verdict
    files = sorted((me.U / "oof").glob("*.npz"))
    oof = {}
    for f in files:
        z = np.load(f, allow_pickle=True)
        idx = pd.Series(np.arange(len(z["image_key"])), index=z["image_key"]).reindex(dev.image_key).to_numpy()
        oof[str(z["name"])] = {fc: z[fc][idx] for fc in FOLDS if fc in z.files}
    base = oof.get("v1")
    rows, srows = [], []
    for name, ps in oof.items():
        ms = [full_metrics(dev.y, ps[fc]) for fc in ps]
        r = {"method": name, "n_fold_runs": len(ms), **{k: float(np.mean([m[k] for m in ms])) for k in ms[0]}}
        r["best_thr_spread"] = float(np.ptp([m["best_thr"] for m in ms]))
        r.update(group_stats(dev, ps["fold"]))
        if base is not None and name != "v1":
            a, b = (ps["fold"] >= .5) != dev.y, (base["fold"] >= .5) != dev.y
            r.update(both_wrong=int((a & b).sum()), only_new_wrong=int((a & ~b).sum()), only_v1_wrong=int((~a & b).sum()))
            k = int((a & ~b).sum()) + int((~a & b).sum())
            r["mcnemar_p"] = binomtest(int((a & ~b).sum()), k, 0.5).pvalue if k else 1.0
            n11, n00 = int((a & b).sum()), int((~a & ~b).sum())
            n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
            r["q_stat"] = (n11 * n00 - n10 * n01) / max(n11 * n00 + n10 * n01, 1)   # Kuncheva-Whitaker error Q
            r["d_ba_lo"], r["d_ba_hi"] = me.paired_boot(dev, ps["fold"], base["fold"], "ba")
            r["d_auroc_lo"], r["d_auroc_hi"] = me.paired_boot(dev, ps["fold"], base["fold"], "auroc")
        rows.append(r)
        for s in slices(dev, ps["fold"], verdict):
            srows.append({"method": name, **s})
    D = pd.DataFrame(rows)
    D.to_csv(me.RES / "methods_diagnostics.csv", index=False)
    S = pd.DataFrame(srows)
    S.to_csv(me.RES / "methods_diagnostics_slices.csv", index=False)
    cols = ["method", "ba", "accuracy", "auroc", "prauc", "precision", "sensitivity", "specificity", "npv", "f1",
            "macro_f1", "mcc", "kappa", "brier", "brier_reliability", "brier_resolution", "logloss", "ece_mass",
            "cal_intercept", "cal_slope", "pred_ice_share", "best_thr", "ba_at_best_thr", "ba_lost_to_cut",
            "pabak", "gage_err_sd", "p10_gage_accuracy", "error_icc", "only_new_wrong", "only_v1_wrong", "q_stat",
            "mcnemar_p"]
    with open(me.RES / "methods_diagnostics.md", "w", encoding="utf-8") as fh:
        fh.write("# Method diagnostics (dev, mean over 3 fold assignments)\n\n")
        fh.write(md(D[[c for c in cols if c in D]].round(4)))
        fh.write("\n\n## Slices (locked folds)\n\n")
        fh.write(md(S.pivot_table(index="method", columns="slice", values="error").round(3), index=True))
        fh.write("\n")
    print(D[[c for c in cols if c in D]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
