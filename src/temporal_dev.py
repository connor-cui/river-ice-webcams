# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""Scores the temporal-context experiment on DEV only, exactly as docs/temporal_protocol.md fixes it (committed
before any frame was fetched).

For each fold: fit v2's recipe on the labelled frames of the other folds, then predict the held-out fold's labelled
frames and their window frames. Candidates: S (labelled frame), T1 (median over labelled + d-1 + d+1), T-pre (mean
of labelled + d-1), P7 (placebo: median over labelled + d-7 + d+7). Photos without a QC-passing window frame keep S.

  python src/temporal_dev.py   -> results/temporal_dev_results.csv, _changes.csv, _decision.txt, _predictions.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import improve_lib as il  # noqa: E402
import lr_cv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
T = ROOT / "data" / "temporal"
CANDS = {"T1": (-1, 1), "T-pre": (-1,), "P7": (-7, 7)}


def fold_predictions(d, X, frames, W, fold_col):
    """P(ice) for each labelled photo (S) and each window frame, out of fold."""
    p_s = np.full(len(d), np.nan)
    p_w = pd.Series(np.nan, index=frames.index)
    y, g, fold = d.y.to_numpy(), d.group.to_numpy(), d[fold_col].to_numpy()
    for k in sorted(set(fold)):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        C = lr_cv.choose_C(X[tr], y[tr], g[tr])
        f = lr_cv.Features().fit(X[tr])
        clf = lr_cv._fit(f.transform(X[tr]), y[tr], C)
        p_s[te] = clf.predict_proba(f.transform(X[te]))[:, 1]
        rows = frames.index[frames.image_key.isin(set(d.image_key.iloc[te]))]
        if len(rows):
            p_w.loc[rows] = clf.predict_proba(f.transform(W[frames.index.get_indexer(rows)]))[:, 1]
    return p_s, p_w


def combine(d, p_s, frames, p_w, offsets, how):
    fr = frames.assign(p=p_w)[frames.day_offset.isin(offsets)]
    extra = fr.groupby("image_key").p.apply(list)
    out = []
    for key, ps in zip(d.image_key, p_s):
        vals = [ps] + extra.get(key, [])
        out.append(float(np.median(vals) if how == "median" else np.mean(vals)))
    return np.array(out)


def bal_logloss(y, p):
    w = np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum())
    return log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), sample_weight=w, labels=[0, 1])


def compare(d, p_new, p_ref, n_boot=2000, seed=1):
    gg = d.assign(A=(p_new >= .5).astype(int), B=(p_ref >= .5).astype(int))
    obs, lo, hi = ev.paired_site_bootstrap_diff(gg, "A", "B", n_boot=n_boot, seed=seed)
    disc = gg.A != gg.B
    fix, brk = ((gg.A == gg.y) & disc), ((gg.B == gg.y) & disc)
    p_mcn = binomtest(int(fix.sum()), int(disc.sum())).pvalue if disc.any() else np.nan
    net = (fix.astype(int) - brk.astype(int)).groupby(gg.group).sum()
    up, down = int((net > 0).sum()), int((net < 0).sum())
    p_sign = binomtest(up, up + down).pvalue if up + down else np.nan
    rng, groups = np.random.default_rng(seed), {k: v.index.to_numpy() for k, v in gg.reset_index(drop=True).groupby("group")}
    keys, y, lld = np.array(list(groups)), gg.y.to_numpy(), []
    for _ in range(n_boot):
        ii = np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])
        if len(set(y[ii])) == 2:
            lld.append(bal_logloss(y[ii], p_new[ii]) - bal_logloss(y[ii], p_ref[ii]))
    return {"diff_bal_acc": obs, "ci_lo": lo, "ci_hi": hi, "fixed": int(fix.sum()), "broken": int(brk.sum()),
            "exact_mcnemar_p": p_mcn, "groups_for": up, "groups_against": down, "group_sign_p": p_sign,
            "diff_bal_logloss": bal_logloss(y, p_new) - bal_logloss(y, p_ref),
            "logloss_ci": f"[{np.percentile(lld, 2.5):+.4f}, {np.percentile(lld, 97.5):+.4f}]"}, fix, brk


def main():
    d = il.dev_table()
    for c, v in il.repeat_folds(d).items():
        d[c] = v
    X = il.load_emb(ROOT / "data" / "improve" / "emb_vitb14_clsmean.npz", d.image_key).astype(np.float32)
    frames = pd.read_csv(T / "frames.csv")
    frames = frames[frames.qc_pass & frames.image_key.isin(set(d.image_key))].reset_index(drop=True)
    W = il.load_emb(T / "emb_vitb14_clsmean.npz", frames.frame_key).astype(np.float32)
    ref = pd.read_csv(RES / "error_analysis_predictions.csv")
    ref = ref[ref.set == "dev (out-of-fold)"].set_index("image_key").p_c3
    v = pd.read_csv(RES / "photo_verdicts.csv").drop_duplicates("image_key").set_index("image_key").verdict
    rows, decision, keep = [], {}, None
    for fold_col in ("fold", "fold_r1", "fold_r2"):
        p_s, p_w = fold_predictions(d, X, frames, W, fold_col)
        if fold_col == "fold":   # S must reproduce the stored v2 out-of-fold predictions
            assert np.allclose(p_s, ref.loc[d.image_key].to_numpy(), atol=1e-6), "S does not reproduce stored v2"
        for name, offs in CANDS.items():
            p_t = combine(d, p_s, frames, p_w, offs, "mean" if name == "T-pre" else "median")
            r, fix, brk = compare(d, p_t, p_s)
            rows.append({"folds": fold_col, "candidate": name, "role": "PRIMARY" if name == "T1" else "descriptive",
                         "n": len(d), "photos_with_window": int(d.image_key.isin(set(
                             frames[frames.day_offset.isin(offs)].image_key)).sum()), **r})
            if fold_col == "fold":
                ch = d.assign(fixed=fix.to_numpy(), broken=brk.to_numpy(), verdict=d.image_key.map(v).fillna("none"))
                t = ch[ch.fixed | ch.broken].groupby(["verdict", "month"])[["fixed", "broken"]].sum().reset_index()
                t.insert(0, "candidate", name)
                keep = t if keep is None else pd.concat([keep, t])
                if name == "T1":
                    pred = d[["image_key", "group", "month", "y"]].assign(p_S=p_s, p_T1=p_t)
    res = pd.DataFrame(rows)
    res.to_csv(RES / "temporal_dev_results.csv", index=False)
    keep.to_csv(RES / "temporal_dev_changes.csv", index=False)
    pred.to_csv(RES / "temporal_dev_predictions.csv", index=False)
    m = res[(res.folds == "fold") & (res.candidate == "T1")].iloc[0]
    runs = res[res.candidate == "T1"].diff_bal_acc
    cond = {"CI above 0": m.ci_lo > 0, "gain >= +0.005": m.diff_bal_acc >= 0.005,
            "group sign test p < 0.05": m.group_sign_p < 0.05, "positive in all 3 fold runs": bool((runs > 0).all())}
    verdict = ("ADOPT T1 (dev-only)" if all(cond.values()) else
               "no gain" if m.ci_hi < 0.01 else "inconclusive")
    text = "\n".join([f"{k}: {v}" for k, v in cond.items()] + [f"DECISION: {verdict}"])
    (RES / "temporal_dev_decision.txt").write_text(text + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(res.round(4).to_string(index=False))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
