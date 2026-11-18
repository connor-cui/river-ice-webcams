# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""Every common metric for v1 vs v2 on every evaluation set (EXPLORATORY, not pre-registered).

Asked after the improvement round: "has accuracy improved, how about other metrics?". Balanced accuracy was the
pre-registered metric; the others here were chosen afterwards and many are compared at once, so read the CIs as
descriptive, not as tests. The sets were already scored (locked test and 2022-23 twice), so nothing here is a fresh
look. v2's held-out probabilities are recomputed from models/dinov2b_clsmean_probe.joblib and the stored embeddings;
the script asserts they reproduce the stored balanced accuracy and ROC AUC in results/improve_confirm_results.csv.

Truth: "USGS" = the field-visit label; "photo" = Claude's blind photo verdict, clear I/O photos only.
CIs: paired bootstrap over gage groups (10 km), B = 2,000, seed 1. Threshold 0.5.

  python src/all_metrics.py   -> results/v1_v2_all_metrics.csv
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve_lib as il  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def metrics(y, p):
    q = (p >= 0.5).astype(int)
    tp, fp = ((q == 1) & (y == 1)).sum(), ((q == 1) & (y == 0)).sum()
    ri, ro = tp / (y == 1).sum(), ((q == 0) & (y == 0)).sum() / (y == 0).sum()
    pr = tp / (tp + fp) if tp + fp else np.nan
    return {"accuracy": (q == y).mean(), "balanced accuracy": (ri + ro) / 2, "ROC AUC": roc_auc_score(y, p),
            "PR AUC (ice)": average_precision_score(y, p), "ice recall": ri, "open recall": ro,
            "ice precision": pr, "F1 (ice)": 2 * pr * ri / (pr + ri),
            "Brier (lower is better)": brier_score_loss(y, p),
            "log loss (lower is better)": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "errors": int((q != y).sum())}


def boot(g, n_boot=2000, seed=1):
    rng = np.random.default_rng(seed)
    gs = g.group.unique()
    idx = {k: np.where(g.group.values == k)[0] for k in gs}
    out = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[k] for k in rng.choice(gs, len(gs))])
        y = g.y.values[ii]
        if len(set(y)) < 2:
            continue
        a, b = metrics(y, g.p_v1.values[ii]), metrics(y, g.p_v2.values[ii])
        out.append({k: b[k] - a[k] for k in a})
    return pd.DataFrame(out).quantile([0.025, 0.975])


def load():
    e = pd.read_csv(RES / "error_analysis_predictions.csv").rename(columns={"p_c3": "p_v2"})
    dev, held = e[e.set == "dev (out-of-fold)"].copy(), e[e.set != "dev (out-of-fold)"].copy()
    m = joblib.load(ROOT / "models" / "dinov2b_clsmean_probe.joblib")
    X = il.load_emb(ROOT / "data" / "improve" / "emb_vitb14_clsmean.npz", held.image_key).astype(np.float32)
    held["p_v2"] = m["clf"].predict_proba(m["features"].transform(X))[:, 1]
    ref = pd.read_csv(RES / "improve_confirm_results.csv")
    for s, name in [("locked test", "locked test (reused)"), ("winter 2022-23", "winter 2022-23 (reused)")]:
        r = ref[(ref.set == name) & ref.model.str.startswith("C3")].iloc[0]
        g = held[held.set == s]
        mm = metrics(g.y.values, g.p_v2.values)
        assert abs(mm["balanced accuracy"] - r.bal_acc) < 1e-9 and abs(mm["ROC AUC"] - r.roc_auc) < 1e-9, s
    f = pd.read_csv(RES / "fresh_predictions.csv").assign(set="fresh")
    cols = ["image_key", "group", "y", "p_v1", "p_v2", "set"]
    return dev, held[cols], f[cols]


def main():
    dev, held, fresh = load()
    v = pd.read_csv(RES / "photo_verdicts.csv").drop_duplicates("image_key")[["image_key", "verdict"]]
    sets = [("dev CV (model selection data)", dev), ("locked test", held[held.set == "locked test"]),
            ("winter 2022-23", held[held.set == "winter 2022-23"]), ("fresh", fresh),
            ("all held-out pooled", pd.concat([held, fresh]))]
    rows = []
    for name, g in sets:
        for truth in ("USGS", "photo"):
            if name.startswith("dev") and truth == "photo":     # dev photos were only sampled, not all checked
                continue
            x = g[["image_key", "group", "y", "p_v1", "p_v2"]].reset_index(drop=True)
            if truth == "photo":
                x = x.merge(v, on="image_key")
                x = x[x.verdict.isin(["I", "O"])].reset_index(drop=True)
                x["y"] = (x.verdict == "I").astype(int)
            a, b, ci = metrics(x.y.values, x.p_v1.values), metrics(x.y.values, x.p_v2.values), boot(x)
            for k in a:
                rows.append({"set": name, "truth": truth, "n": len(x), "n_ice": int(x.y.sum()), "metric": k,
                             "v1": a[k], "v2": b[k], "diff_v2_minus_v1": b[k] - a[k],
                             "ci_lo": ci[k].iloc[0], "ci_hi": ci[k].iloc[1]})
    r = pd.DataFrame(rows)
    r["note"] = "exploratory: metrics chosen after scoring; sets already looked at; not a test"
    r.to_csv(RES / "v1_v2_all_metrics.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 300)
    print(r.drop(columns="note").round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
