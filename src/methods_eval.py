# AI-assisted (Claude), 2026-12-02, see ai_log.md
"""Shared evaluation harness for the method round (docs/methods_plan.md).

A method is an object with fit(train_rows, ctx) and predict(rows, ctx) -> P(ice). It sees only rows (image_key, camera,
site, winter, image_time_utc, y for training rows) and the context (labelled embeddings, unlabelled frames).

Selection uses DEV ONLY: the 5 locked site-grouped folds plus 2 repeat fold seeds (StratifiedGroupKFold by gage
group). Held-out sets (locked test, winter 2022-23) are scored only by `final()`, once per frozen candidate.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
U = ROOT / "data" / "unlab"
NB = 2000


class Ctx:
    """Embeddings: lab_cls (DINOv2-S CLS, 384, v1's features), lab_clsmean (S CLS+mean patch, 768);
    unlabelled frames: un (DataFrame key, camera, winter, day, kind) with un_emb (768, S CLS+mean)."""

    def __init__(self, unlabelled=True):
        def load(p):
            z = np.load(p, allow_pickle=True)
            return dict(zip(z["keys"], z["emb"].astype(np.float32)))
        self.lab_cls = load(ROOT / "data" / "processed" / "phase2_local_v2" / "out" / "emb_dinov2_vits14.npz")
        self.lab_cls.update(load(ROOT / "data" / "processed" / "phase3_test" / "out" / "emb_dinov2_vits14.npz"))
        for k, v in load(ROOT / "data" / "improve" / "emb_vits14_cls.npz").items():   # winter 2022-23 (Colab, cos >= 0.9995)
            self.lab_cls.setdefault(k, v)
        self.lab_clsmean = load(ROOT / "data" / "improve" / "emb_vits14_clsmean.npz")
        self.un, self.un_emb = None, {}
        if unlabelled and (U / "emb_s_clsmean.npz").exists():
            self.un_emb = load(U / "emb_s_clsmean.npz")
            parts = []
            for kind in ("anchors", "daily"):
                if (U / f"{kind}.csv").exists():
                    t = pd.read_csv(U / f"{kind}.csv")
                    parts.append(t[t.qc_pass & t.key.isin(self.un_emb)].assign(kind=kind))
            self.un = pd.concat(parts, ignore_index=True) if parts else None

    def X(self, rows, kind="cls"):
        src = self.lab_cls if kind == "cls" else self.lab_clsmean
        return np.stack([src[k] for k in rows.image_key])


def table():
    e = pd.read_csv(RES / "error_analysis_predictions.csv")
    keep = ["image_key", "set", "fold", "site", "group", "camera", "state", "winter", "month", "image_time_utc", "y",
            "p_v1", "local_hour"]
    d = e[keep].copy()
    d["dev"] = d.set == "dev (out-of-fold)"
    dev = d[d.dev].reset_index(drop=True)
    for s in (1, 2):
        f = np.zeros(len(dev), int)
        for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(dev, dev.y, dev.group)):
            f[te] = k
        dev[f"fold_r{s}"] = f
    return dev, d[~d.dev].reset_index(drop=True)


def oof(method_factory, dev, ctx, fold_col="fold"):
    p = np.full(len(dev), np.nan)
    for k in sorted(dev[fold_col].unique()):
        tr, te = dev[dev[fold_col] != k], dev[dev[fold_col] == k]
        m = method_factory()
        m.fit(tr.reset_index(drop=True), ctx)
        p[te.index] = m.predict(te.reset_index(drop=True), ctx)
    return p


def ece(y, p, bins=10):
    o = np.argsort(p)
    return float(sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in np.array_split(o, bins)))


def metrics(y, p, thr=0.5):
    y, p = np.asarray(y), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    pred = (p >= thr).astype(int)
    sens, spec = recall_score(y, pred), recall_score(1 - y, 1 - pred)
    return {"ba": 0.5 * (sens + spec), "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
            "precision": precision_score(y, pred, zero_division=0), "recall": sens, "specificity": spec,
            "f1": f1_score(y, pred), "mcc": matthews_corrcoef(y, pred), "brier": brier_score_loss(y, p),
            "logloss": log_loss(y, p), "ece": ece(y, p)}


def paired_boot(rows, pa, pb, stat="ba", seed=1):
    """Gage-group bootstrap of metric(A) - metric(B) on the same rows."""
    rng = np.random.default_rng(seed)
    g = rows.group.to_numpy()
    u = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in u}
    y = rows.y.to_numpy()
    vals = []
    for _ in range(NB):
        r = np.concatenate([idx[k] for k in rng.choice(u, len(u), replace=True)])
        if len(set(y[r])) < 2:
            continue
        vals.append(metrics(y[r], pa[r])[stat] - metrics(y[r], pb[r])[stat])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def save_oof(name, dev, ps):
    """Keep every method's out-of-fold P(ice) for the diagnostics (src/methods_diag.py)."""
    import re
    d = U / "oof"
    d.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")[:60]
    np.savez(d / f"{slug}.npz", image_key=dev.image_key.to_numpy(), name=name, **{k: v for k, v in ps.items()})


def dev_report(name, method_factory, dev, ctx, base=None, folds=("fold", "fold_r1", "fold_r2")):
    """Mean metrics over the fold assignments; paired BA/AUROC differences vs base (dict fold_col -> p) per run."""
    out, ps = {}, {}
    for fc in folds:
        p = oof(method_factory, dev, ctx, fc)
        ps[fc] = p
        m = metrics(dev.y, p)
        for k, v in m.items():
            out.setdefault(k, []).append(v)
        if base is not None:
            out.setdefault("d_ba", []).append(m["ba"] - metrics(dev.y, base[fc])["ba"])
            out.setdefault("d_auroc", []).append(m["auroc"] - metrics(dev.y, base[fc])["auroc"])
    row = {"method": name, **{k: float(np.mean(v)) for k, v in out.items()}}
    save_oof(name, dev, ps)
    if base is not None:
        row["d_ba_min"] = float(np.min(out["d_ba"]))
        row["d_ba_lo"], row["d_ba_hi"] = paired_boot(dev, ps["fold"], base["fold"], "ba")
        row["d_auroc_lo"], row["d_auroc_hi"] = paired_boot(dev, ps["fold"], base["fold"], "auroc")
    return row, ps
