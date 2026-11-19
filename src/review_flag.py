# AI-assisted (Claude), 2026-11-19, see ai_log.md
"""Part B of docs/weather_and_review_flag_protocol.md: a "review" flag. DEV NUMBERS ARE DEVELOPMENT ONLY (dev was
already looked at for margin and neighbour disagreement); the test is winter 2026-27 (protocol Amendment 4).

Rules, fixed now (the functions below are the ones 2026-27 uses):
  M      doubt = |p - 0.5|                                   (smaller = more doubtful)
  MN     photos with a d-1 or d+1 noon frame on the other side of 0.5 rank ahead of all others; then by M
  MN-pre as MN with d-1 only (real-time variant, descriptive)
Budget: flag the 8% most doubtful photos (ceil), chosen from the scores only, never the labels.

  python src/review_flag.py   -> results/review_flag_dev.csv, _dev_curve.csv, review_flag_threshold.txt
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve_lib as il  # noqa: E402
import temporal_dev as td  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BUDGET = 0.08


def doubt(p, disagree=None):
    """Sort key: smaller = flag first. disagree (bool array) moves those photos ahead of all others."""
    m = np.abs(np.asarray(p, float) - 0.5)
    return m if disagree is None else m - np.asarray(disagree, bool) * 1.0


def flag(key, budget=BUDGET):
    n = math.ceil(budget * len(key))
    out = np.zeros(len(key), bool)
    out[np.argsort(key, kind="stable")[:n]] = True
    return out


def neighbour_disagree(image_keys, p_photo, frames, p_frames, offsets):
    """True where any window frame (day_offset in offsets) is on the other side of 0.5 from the photo."""
    f = frames.assign(p=np.asarray(p_frames))[frames.day_offset.isin(offsets)]
    side = dict(zip(image_keys, np.asarray(p_photo) >= .5))
    f = f.assign(flip=(f.p >= .5) != f.image_key.map(side))
    return np.array([bool(x) for x in pd.Series(image_keys).map(f.groupby("image_key").flip.any()).fillna(False)])


def caught_ci(d, wrong, flagged, n_boot=2000, seed=1):
    """Share of errors that are flagged, with a gage-group bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"group": d.group.to_numpy(), "w": wrong, "f": flagged & wrong})
    agg = g.groupby("group")[["w", "f"]].sum()
    vals = []
    for _ in range(n_boot):
        s = agg.iloc[rng.integers(0, len(agg), len(agg))].sum()
        if s.w:
            vals.append(s.f / s.w)
    return agg.f.sum() / agg.w.sum(), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def augrc(key, wrong):
    """Area under the generalised risk-coverage curve (Traub et al. 2024): mean over coverages of the share of ALL
    photos that are kept AND wrong. Lower is better."""
    w = np.asarray(wrong, float)[np.argsort(-np.asarray(key), kind="stable")]   # most confident first
    return float(np.mean(np.cumsum(w) / len(w)))


def paired_capture(d, wrong, fa, fb, n_boot=2000, seed=1):
    """Capture(A) - capture(B) at the same budget: gage-group bootstrap CI, exact McNemar on errors only one flags."""
    g = pd.DataFrame({"group": d.group.to_numpy(), "w": wrong, "a": fa & wrong, "b": fb & wrong}).groupby("group").sum()
    rng, vals = np.random.default_rng(seed), []
    for _ in range(n_boot):
        s = g.iloc[rng.integers(0, len(g), len(g))].sum()
        if s.w:
            vals.append((s.a - s.b) / s.w)
    only_a, only_b = int((fa & ~fb & wrong).sum()), int((fb & ~fa & wrong).sum())
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else np.nan
    return (g.a.sum() - g.b.sum()) / g.w.sum(), np.percentile(vals, 2.5), np.percentile(vals, 97.5), only_a, only_b, p


def main():
    d = il.dev_table()
    X = il.load_emb(ROOT / "data" / "improve" / "emb_vitb14_clsmean.npz", d.image_key).astype(np.float32)
    frames = pd.read_csv(td.T / "frames.csv")
    frames = frames[frames.qc_pass & frames.image_key.isin(set(d.image_key))].reset_index(drop=True)
    W = il.load_emb(td.T / "emb_vitb14_clsmean.npz", frames.frame_key).astype(np.float32)
    p, p_w = td.fold_predictions(d, X, frames, W, "fold")
    v = pd.read_csv(ROOT / "results" / "photo_verdicts.csv").drop_duplicates("image_key").set_index("image_key").verdict
    wrong = (p >= .5).astype(int) != d.y.to_numpy()
    keys = {"M": doubt(p),
            "MN": doubt(p, neighbour_disagree(d.image_key, p, frames, p_w, (-1, 1))),
            "MN-pre": doubt(p, neighbour_disagree(d.image_key, p, frames, p_w, (-1,)))}
    rows, curve, flags = [], [], {}
    has_nb = d.image_key.isin(set(frames[frames.day_offset.isin((-1, 1))].image_key)).to_numpy()
    for name, key in keys.items():
        f = flags[name] = flag(key)
        share, lo, hi = caught_ci(d, wrong, f)
        ver = d.image_key[f & wrong].map(v).fillna("none").value_counts().to_dict()
        rows.append({"rule": name, "role": "development (dev already seen)", "photos": len(d), "flagged": int(f.sum()),
                     "errors": int(wrong.sum()), "errors_flagged": int((f & wrong).sum()),
                     "share_of_errors_flagged": share, "ci": f"[{lo:.3f}, {hi:.3f}]",
                     "error_rate_flagged": (f & wrong).sum() / f.sum(),
                     "error_rate_unflagged": (~f & wrong).sum() / (~f).sum(),
                     "failure_auroc": roc_auc_score(wrong, -key), "augrc": augrc(key, wrong),
                     "flagged_error_verdicts": str(ver),
                     "flagged_correct_verdicts": str(d.image_key[f & ~wrong].map(v).fillna("none").value_counts().to_dict())})
        order = np.argsort(key, kind="stable")
        for cov in np.arange(0.70, 1.0001, 0.01):            # keep the cov most confident photos
            keep = np.zeros(len(d), bool)
            keep[order[len(d) - int(round(cov * len(d))):]] = True
            curve.append({"rule": name, "coverage": round(cov, 2), "error_rate_kept": wrong[keep].mean()})
    diff, lo, hi, oa, ob, pm = paired_capture(d, wrong, flags["MN"], flags["M"])
    rows.append({"rule": "MN - M", "role": "development (dev already seen)", "share_of_errors_flagged": diff,
                 "ci": f"[{lo:+.3f}, {hi:+.3f}]", "errors_flagged": f"only MN {oa}, only M {ob}, exact McNemar p = {pm:.3f}"})
    m_thr = float(np.sort(keys["M"])[math.ceil(BUDGET * len(d)) - 1])
    rows.append({"rule": "info", "role": f"dev margin threshold for 8% (|p - 0.5| <= {m_thr:.4f}); photos with a d-1 or "
                 f"d+1 frame: {int(has_nb.sum())} of {len(d)}"})
    (ROOT / "results" / "review_flag_threshold.txt").write_text(
        f"M flags |p - 0.5| <= {m_thr:.6f} (8% of the 1,350 dev photos, v2 out of fold; label-free)\n", encoding="utf-8")
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "review_flag_dev.csv", index=False)
    pd.DataFrame(curve).to_csv(ROOT / "results" / "review_flag_dev_curve.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
