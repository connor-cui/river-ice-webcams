# AI-assisted (Claude), 2026-11-30, see ai_log.md
"""Depth round F (docs/depth_protocol.md): zero-shot SigLIP baseline vs v1, a comparison only.

Needs data/zeroshot/zeroshot_text.npz from notebooks/zeroshot_text.ipynb (Colab) and the stored SigLIP image features
data/improve/emb_siglip.npz. Writes results/depth_zeroshot.csv and results/depth_zeroshot_summary.txt.
  python depth_zeroshot.py [--text PATH] [--out DIR]     (--out for dry runs on fake text vectors)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
NB = 2000
RNG = np.random.default_rng(20261130)


def ba(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return 0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())


def boot(df, stat):
    g = df.group.to_numpy()
    u = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in u}
    v = []
    for _ in range(NB):
        rows = np.concatenate([idx[k] for k in RNG.choice(u, len(u), replace=True)])
        s = df.iloc[rows]
        if s.y.nunique() == 2:
            v.append(stat(s))
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=str(ROOT / "data" / "zeroshot" / "zeroshot_text.npz"))
    ap.add_argument("--out", default=str(RES))
    a = ap.parse_args()
    out = Path(a.out)
    t = np.load(a.text, allow_pickle=True)
    te = t["text_emb"].astype(np.float64)
    te /= np.linalg.norm(te, axis=1, keepdims=True)
    n_ice = int(t["n_ice"])
    cls = np.stack([te[:n_ice].mean(0), te[n_ice:].mean(0)])
    cls /= np.linalg.norm(cls, axis=1, keepdims=True)

    z = np.load(ROOT / "data" / "improve" / "emb_siglip.npz", allow_pickle=True)
    emb = dict(zip(z["keys"], z["emb"]))
    d = pd.read_csv(RES / "error_analysis_predictions.csv")
    X = np.stack([emb[k] for k in d.image_key]).astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    sims = X @ cls.T
    d["s"] = sims[:, 0] - sims[:, 1]
    d["zs"] = (d.s >= 0).astype(int)
    d["v1"] = (d.p_v1 >= 0.5).astype(int)
    dev = d[d.set == "dev (out-of-fold)"]
    grid = np.unique(dev.s)
    thr = float(max(grid, key=lambda c: ba(dev.y, dev.s >= c)))
    d["zs_dev"] = (d.s >= thr).astype(int)

    lines = [f"model {t['model_id']}; check cosine min {np.min(t['check_cos']):.5f}",
             f"secondary threshold on s (max dev BA): {thr:+.4f}"]
    rows = []
    sets = {"dev": d[d.set == "dev (out-of-fold)"], "locked test": d[d.set == "locked test"],
            "held-out pooled": d[d.set != "dev (out-of-fold)"]}
    for nm, s in sets.items():
        r = {"set": nm, "n": len(s), "ba_v1": ba(s.y, s.v1), "ba_zs": ba(s.y, s.zs), "ba_zs_devthr": ba(s.y, s.zs_dev),
             "auroc_v1": roc_auc_score(s.y, s.p_v1), "auroc_zs": roc_auc_score(s.y, s.s),
             "zs_ice_share": s.zs.mean()}
        if nm != "dev":
            r["diff_lo"], r["diff_hi"] = boot(s, lambda q: ba(q.y, q.v1) - ba(q.y, q.zs))
            r["diff2_lo"], r["diff2_hi"] = boot(s, lambda q: ba(q.y, q.v1) - ba(q.y, q.zs_dev))
            r["zs_lo"], r["zs_hi"] = boot(s, lambda q: ba(q.y, q.zs))
        rows.append(r)
        lines.append(f"{nm:16s} n {len(s):4d}: BA v1 {r['ba_v1']:.3f}, zero-shot {r['ba_zs']:.3f}"
                     + (f" [{r['zs_lo']:.3f}, {r['zs_hi']:.3f}]" if nm != "dev" else "")
                     + f", zero-shot dev-threshold {r['ba_zs_devthr']:.3f}; AUROC v1 {r['auroc_v1']:.3f}, "
                     f"zero-shot {r['auroc_zs']:.3f}; zero-shot calls ice on {r['zs_ice_share']:.0%}")
        if nm != "dev":
            lines.append(f"{'':16s} v1 - zero-shot BA {r['ba_v1'] - r['ba_zs']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}];"
                         f" v1 - dev-threshold zero-shot {r['ba_v1'] - r['ba_zs_devthr']:+.3f} "
                         f"[{r['diff2_lo']:+.3f}, {r['diff2_hi']:+.3f}]")
    ho = rows[-1]
    lines.append("rule (held-out pooled v1 - zero-shot CI lower bound > 0): "
                 + ("training on USGS labels adds value over zero-shot" if ho["diff_lo"] > 0 else "not shown"))
    lines.append("context: SigLIP linear probe trained on dev labels, dev BA 0.938 (notebook.md, improvement round)")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "depth_zeroshot.csv", index=False)
    (out / "depth_zeroshot_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
