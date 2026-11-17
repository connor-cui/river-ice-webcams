# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Shared scoring so every model (month-only, FDD, CNN, fusion) is judged the same way.

Positive class = ice. Inputs are arrays y_true (1 = ice), p_ice (probability), y_pred (0/1).
- summary(): balanced accuracy, macro-F1, ROC-AUC, ice/open recall, n, ice prevalence
- per_month(): the same metrics month by month (Jan-Feb is the fair test of "sees ice")
- site_bootstrap_ci(): resample whole gage GROUPS (gages within 10 km merged; plain gages if there is no
  group column), not images, because photos from one camera are correlated
- class_weights(): balanced weights for one training fold (recompute per fold)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, recall_score,
                             roc_auc_score)


def summary(y_true, y_pred, p_ice=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {
        "n": len(y_true),
        "ice_prev": round(float(y_true.mean()), 3) if len(y_true) else np.nan,
        "bal_acc": balanced_accuracy_score(y_true, y_pred) if len(set(y_true)) == 2 else np.nan,
        # undefined (NaN, not 0) when a class is absent, e.g. a month with no ice (fix 2026-11-17)
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0) if len(set(y_true)) == 2 else np.nan,
        "recall_ice": recall_score(y_true, y_pred, pos_label=1, zero_division=0) if (y_true == 1).any() else np.nan,
        "recall_open": recall_score(y_true, y_pred, pos_label=0, zero_division=0) if (y_true == 0).any() else np.nan,
    }
    two = p_ice is not None and len(set(y_true)) == 2
    out["roc_auc"] = roc_auc_score(y_true, p_ice) if two else np.nan
    out["pr_auc"] = average_precision_score(y_true, p_ice) if two else np.nan   # ice = positive class
    return out


def _unit(df):
    """Resampling unit: gage GROUP (neighbouring gages merged) when available, else gage."""
    return "group" if "group" in df.columns else "site"


def per_month(df, pred_col="pred", prob_col="p_ice"):
    """df needs columns y (1=ice), month, pred_col, prob_col."""
    rows = []
    for mth, g in df.groupby("month"):
        s = summary(g["y"], g[pred_col], g[prob_col])
        s["month"] = mth
        rows.append(s)
    order = {11: 0, 12: 1, 1: 2, 2: 3, 3: 4, 4: 5}
    return pd.DataFrame(rows).sort_values("month", key=lambda c: c.map(order)).set_index("month")


def _site_counts(df, pred_col):
    """Per-gage counts (correct ice, n ice, correct open, n open) for fast balanced accuracy."""
    y, p = df["y"].to_numpy(), df[pred_col].to_numpy()
    c = pd.DataFrame({"unit": df[_unit(df)].to_numpy(), "tp": (y == 1) & (p == 1), "pos": y == 1,
                      "tn": (y == 0) & (p == 0), "neg": y == 0}).groupby("unit", sort=True).sum()
    return c.index.to_numpy(), c[["tp", "pos", "tn", "neg"]].to_numpy(dtype=float)


def _boot_bal_acc(counts, idx):
    """Balanced accuracy for each bootstrap row of gage indices (NaN if a class is absent)."""
    s = counts[idx].sum(axis=1)          # (n_boot, 4)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * (s[:, 0] / s[:, 1] + s[:, 2] / s[:, 3])


def site_bootstrap_ci(df, metric="bal_acc", n_boot=1000, seed=0, pred_col="pred", prob_col="p_ice"):
    """95% CI for a pooled metric by resampling whole gages with replacement.
    Balanced accuracy uses summed per-gage counts (identical result, ~100x faster)."""
    rng = np.random.default_rng(seed)
    if metric == "bal_acc":
        sites, counts = _site_counts(df, pred_col)
        idx = rng.choice(len(sites), size=(n_boot, len(sites)), replace=True)
        vals = _boot_bal_acc(counts, idx)
        vals = vals[~np.isnan(vals)]
        return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
    groups = {s: g for s, g in df.groupby(_unit(df))}
    sites = np.array(list(groups))
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(sites, size=len(sites), replace=True)
        b = pd.concat([groups[s] for s in pick])
        v = summary(b["y"], b[pred_col], b[prob_col])[metric]
        if not np.isnan(v):
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_site_bootstrap_diff(df, col_a, col_b, metric="bal_acc", n_boot=1000, seed=0):
    """CI for metric(model A) - metric(model B) on the SAME resampled gages (pred columns).
    Only metrics computed from predictions (bal_acc, macro_f1, recalls); ROC-AUC/PR-AUC need probabilities."""
    if metric in ("roc_auc", "pr_auc"):
        raise ValueError("paired_site_bootstrap_diff takes 0/1 prediction columns; AUC metrics need probabilities")
    rng = np.random.default_rng(seed)
    if metric == "bal_acc":
        sites, ca = _site_counts(df, col_a)
        _, cb = _site_counts(df, col_b)              # same groupby order -> same gage rows
        idx = rng.choice(len(sites), size=(n_boot, len(sites)), replace=True)
        d = _boot_bal_acc(ca, idx) - _boot_bal_acc(cb, idx)
        d = d[~np.isnan(d)]
        observed = summary(df["y"], df[col_a])[metric] - summary(df["y"], df[col_b])[metric]
        return float(observed), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    groups = {s: g for s, g in df.groupby(_unit(df))}
    sites = np.array(list(groups))
    diffs = []
    for _ in range(n_boot):
        b = pd.concat([groups[s] for s in rng.choice(sites, size=len(sites), replace=True)])
        if b["y"].nunique() < 2:
            continue
        diffs.append(summary(b["y"], b[col_a])[metric] - summary(b["y"], b[col_b])[metric])
    observed = summary(df["y"], df[col_a])[metric] - summary(df["y"], df[col_b])[metric]
    return float(observed), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def class_weights(y):
    """Balanced weights {0: w_open, 1: w_ice} = n / (2 * n_class), for one training fold."""
    y = np.asarray(y)
    n, n_ice = len(y), int(y.sum())
    return {0: n / (2 * (n - n_ice)), 1: n / (2 * n_ice)}
