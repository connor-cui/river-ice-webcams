# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Shared logistic-regression cross-validation for EVERY non-neural model (month, FDD, probes, fusion).

Same treatment for all models (refinement round 1, same tuning budget):
- outer loop = the 5 locked, site-grouped dev folds;
- inside each training fold: C chosen from CS by balanced accuracy on an inner 3-fold split grouped by
  gage GROUP; the scaler (and PCA for fusion) is refit inside every inner fold, so inner-validation rows
  never shape the features they are scored on;
- class weights recomputed per training fold, threshold 0.5 (class-weighted models are balanced at 0.5;
  see notebook decision);
- returns out-of-fold probabilities plus, per fold, the chosen C and the coefficient of the last column
  (used to check that the AFDD coefficient in the fusion model is not zero).
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import eval_utils as ev

CS = [0.001, 0.01, 0.1, 1.0, 10.0]


class Features:
    """Fit-on-train transform: standardise X_main (optionally PCA), then append standardised X_extra."""

    def __init__(self, pca_dim=None, seed=0):
        self.pca_dim, self.seed = pca_dim, seed

    def fit(self, X, E=None):
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        self.pca = None
        if self.pca_dim:
            self.pca = PCA(n_components=min(self.pca_dim, len(X) - 1, X.shape[1]), random_state=self.seed).fit(Z)
        self.esc = StandardScaler().fit(E) if E is not None else None
        return self

    def transform(self, X, E=None):
        Z = self.sc.transform(X)
        if self.pca is not None:
            Z = self.pca.transform(Z)
        if E is not None:
            Z = np.hstack([Z, self.esc.transform(E)])
        return Z


def _fit(X, y, C):
    return LogisticRegression(C=C, class_weight=ev.class_weights(y), max_iter=5000).fit(X, y)


def choose_C(X, y, groups, E=None, pca_dim=None, seed=0):
    best, best_c = -1.0, 1.0
    gkf = GroupKFold(n_splits=3)
    for C in CS:
        scores = []
        for tr, va in gkf.split(X, y, groups):
            if len(set(y[tr])) < 2 or len(set(y[va])) < 2:
                continue
            f = Features(pca_dim, seed).fit(X[tr], None if E is None else E[tr])
            p = _fit(f.transform(X[tr], None if E is None else E[tr]), y[tr], C).predict(
                f.transform(X[va], None if E is None else E[va]))
            scores.append(ev.summary(y[va], p)["bal_acc"])
        if scores and np.mean(scores) > best:
            best, best_c = float(np.mean(scores)), C
    return best_c


def lr_oof(d, X, E=None, pca_dim=None, seed=0):
    """Out-of-fold P(ice) for every row of d (dev rows with columns fold, y, group).
    Rows where E has NaN are skipped (NaN probability). Returns (p, fold_info list)."""
    y, groups = d["y"].to_numpy(), d["group"].to_numpy()
    use = np.ones(len(d), bool) if E is None else ~np.isnan(E).any(axis=1)
    p = np.full(len(d), np.nan)
    info = []
    for k in sorted(d["fold"].unique()):
        tr = np.where((d["fold"].to_numpy() != k) & use)[0]
        te = np.where((d["fold"].to_numpy() == k) & use)[0]
        Etr = None if E is None else E[tr]
        Ete = None if E is None else E[te]
        C = choose_C(X[tr], y[tr], groups[tr], Etr, pca_dim, seed)
        f = Features(pca_dim, seed).fit(X[tr], Etr)
        clf = _fit(f.transform(X[tr], Etr), y[tr], C)
        p[te] = clf.predict_proba(f.transform(X[te], Ete))[:, 1]
        info.append({"fold": int(k), "C": C, "last_coef": float(clf.coef_[0, -1])})
    return p, info
