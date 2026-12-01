# AI-assisted (Claude), 2026-12-01, see ai_log.md
"""Depth round H (docs/depth_protocol.md, frozen before running): does v1's accuracy differ between rivers?
Writes results/depth_sites.csv and results/depth_sites_summary.txt."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RNG = np.random.default_rng(20261201)


def ba(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return 0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())


def logit_cluster(X, y, groups, iters=50):
    """Unpenalised logistic regression by Newton steps; cluster-robust (sandwich) covariance by gage."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-X @ b))
    Hi = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    sc = X * (y - p)[:, None]
    meat = sum(np.outer(v, v) for v in pd.DataFrame(sc).groupby(groups).sum().to_numpy())
    G = len(np.unique(groups))
    V = Hi @ meat @ Hi * G / (G - 1)
    return b, np.sqrt(np.diag(V))


def main():
    e = pd.read_csv(RES / "error_analysis_predictions.csv")
    v = pd.read_csv(RES / "photo_verdicts.csv").drop_duplicates("image_key")[["image_key", "verdict"]]
    e = e.merge(v, on="image_key", how="left")
    e["err"] = ((e.p_v1 >= .5).astype(int) != e.y).astype(int)
    L, rows = [], []
    say = lambda s: (print(s), L.append(s))  # noqa: E731
    say(f"photos {len(e)}, gage groups {e.group.nunique()}, errors {e.err.sum()} ({e.err.mean():.3f})")

    # H1 between-gage variation, permutation within label class x set
    big = e.group.map(e.group.value_counts()) >= 5
    sub = e[big].reset_index(drop=True)
    gi = sub.group.astype("category").cat.codes.to_numpy()
    strata = (sub.y.astype(str) + "|" + sub.set).to_numpy()
    sidx = [np.where(strata == s)[0] for s in np.unique(strata)]
    err = sub.err.to_numpy()

    def stat(x):
        return np.var(np.bincount(gi, x) / np.bincount(gi), ddof=1)
    obs = stat(err)
    null = []
    for _ in range(5000):
        x = err.copy()
        for ix in sidx:
            x[ix] = RNG.permutation(x[ix])
        null.append(stat(x))
    null = np.array(null)
    p = (1 + (null >= obs).sum()) / (1 + len(null))
    sd_between = np.sqrt(max(obs - null.mean(), 0))
    say(f"H1: {sub.group.nunique()} gages with >= 5 photos ({len(sub)} photos). Variance of gage error rate {obs:.4f} vs "
        f"null mean {null.mean():.4f} (ratio {obs / null.mean():.2f}); permutation p = {p:.4f} -> "
        + ("accuracy differs between rivers more than chance" if p < .05 else "not shown"))
    say(f"    between-gage SD of error rate (method of moments) {sd_between:.3f}; overall error {sub.err.mean():.3f}")
    rows.append({"part": "H1", "obs": obs, "null_mean": null.mean(), "p": p, "sd_between": sd_between})

    # H2 logistic regression with gage-clustered SEs
    d = e.assign(month_g=pd.cut(e.month.where(e.month > 6, e.month + 12), [10, 12, 14, 16], labels=["NovDec", "JanFeb", "MarApr"]),
                 hour_g=pd.cut(e.local_hour, [-1, 11, 14, 24], labels=["am", "midday", "pm"]),
                 state_g=np.where(e.state.isin(["WI", "MN"]), e.state, "other"),
                 label=np.where(e.y == 1, "ice", "open"),
                 set_g=e.set.map({"dev (out-of-fold)": "dev", "locked test": "test", "winter 2022-23": "w2223"}))
    d = d.dropna(subset=["month_g", "hour_g"])
    terms = {"label": ("open", ["ice"]), "month_g": ("JanFeb", ["NovDec", "MarApr"]), "hour_g": ("midday", ["am", "pm"]),
             "set_g": ("dev", ["test", "w2223"]), "state_g": ("WI", ["MN", "other"])}
    cols, names = [np.ones(len(d))], ["intercept"]
    for c, (ref, levels) in terms.items():
        for lv in levels:
            cols.append((d[c].astype(str) == lv).astype(float).to_numpy())
            names.append(f"{c}: {lv} vs {ref}")
    X = np.column_stack(cols)
    coef, se = logit_cluster(X, d.err.to_numpy().astype(float), d.group.to_numpy())
    say(f"H2 (exploratory; n {len(d)}, gage-clustered SEs): odds ratios for an error")
    for nm, c_, s_ in list(zip(names, coef, se))[1:]:
        o, lo, hi = np.exp(c_), np.exp(c_ - 1.96 * s_), np.exp(c_ + 1.96 * s_)
        say(f"    {nm:28s} OR {o:5.2f} [{lo:.2f}, {hi:.2f}]")
        rows.append({"part": "H2", "term": nm, "or": o, "lo": lo, "hi": hi})

    # H3 BA by state
    say("H3 BA by state (>= 50 photos):")
    for st, g in e.groupby("state"):
        if len(g) < 50 or g.y.nunique() < 2:
            continue
        gs = g.group.unique()
        idx = {k: np.where(g.group.to_numpy() == k)[0] for k in gs}
        bs = []
        for _ in range(2000):
            s = g.iloc[np.concatenate([idx[k] for k in RNG.choice(gs, len(gs), replace=True)])]
            if s.y.nunique() == 2:
                bs.append(ba(s.y, s.p_v1 >= .5))
        b = ba(g.y, g.p_v1 >= .5)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        say(f"    {st}: n {len(g)}, gages {len(gs)}, ice {int(g.y.sum())}, BA {b:.3f} [{lo:.3f}, {hi:.3f}]")
        rows.append({"part": "H3", "term": st, "n": len(g), "ba": b, "lo": lo, "hi": hi})

    # H4 worst gages
    gg = e.groupby("group").agg(n=("err", "size"), errors=("err", "sum"), state=("state", "first"),
                                camera=("camera", "first")).sort_values("errors", ascending=False)
    top = gg[gg.errors >= 3]
    say(f"H4: {len(top)} gages with >= 3 errors hold {int(top.errors.sum())} of {int(e.err.sum())} errors "
        f"({top.n.sum()} photos, {top.n.sum() / len(e):.0%} of all)")
    for g_, r in top.iterrows():
        ee = e[(e.group == g_) & (e.err == 1)]
        vc = ee.verdict.map({"I": "photo ice", "O": "photo open", "P": "partial", "U": "unusable"}).fillna("no verdict")
        lab = ee.y.map({1: "label ice", 0: "label open"})
        say(f"    {r.camera} ({r.state}): {int(r.errors)}/{int(r.n)} wrong; " +
            ", ".join(f"{k}: {n}" for k, n in (lab + " / " + vc).value_counts().items()))
        rows.append({"part": "H4", "term": r.camera, "n": int(r.n), "errors": int(r.errors)})
    pd.DataFrame(rows).to_csv(RES / "depth_sites.csv", index=False)
    (RES / "depth_sites_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
