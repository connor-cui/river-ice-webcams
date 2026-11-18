# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Improvement experiments on DEV data only, following docs/improvement_protocol.md (frozen before running).

  python improve_dev.py package   -> data/processed/improve_pkg.zip (image keys of dev/test/2022-23 originals + extra
                                     frames, NO labels; crop rules; code) for notebooks/improve_embed_run.py on Colab
  python improve_dev.py run       -> reads data/improve/emb_*.npz (from Colab) and applies the frozen decision rule
                                     -> results/improve_dev_stage1.csv, results/improve_dev_stage2.csv,
                                        results/improve_dev_decision.txt
Test / 2022-23 rows are in the embedding files (computed blind, no labels), but this script only ever reads DEV rows.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import improve_lib as il  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EMBD = ROOT / "data" / "improve"
RES = ROOT / "results"
N_CMP, ALPHA, MIN_GAIN, N_BOOT = 9, 0.05, 0.010, 4000
FOLD_COLS = ("fold", "fold_r1", "fold_r2")


# ------------------------------------------------------------------ package for Colab
def package():
    from qc_images import BOTTOM_OVERRIDES, CROP_OVERRIDES, CROP_PX
    s = pd.read_csv(RES / "splits.csv")[["image_key"]]
    e = pd.read_csv(ROOT / "data" / "external_2022_23" / "table.csv")[["image_key"]]
    ff = ROOT / "data" / "extra_frames" / "frames.csv"
    with_extra = "--with-extra" in sys.argv and ff.exists()
    if with_extra:                           # stage 2 package: the extra crew-free frames only
        f = pd.read_csv(ff)
        keys = f[f.qc_pass][["extra_key"]].rename(columns={"extra_key": "image_key"}).drop_duplicates()
    else:                                    # stage 1 package: original labelled photos only
        keys = pd.concat([s, e]).drop_duplicates()
    keys = keys.reset_index(drop=True)
    extra = keys if with_extra else keys.iloc[:0]
    pkg = ROOT / "data" / "processed" / ("improve_pkg_extra.zip" if with_extra else "improve_pkg.zip")
    with zipfile.ZipFile(pkg, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("keys.csv", keys.to_csv(index=False))          # keys only: no labels, no splits
        z.writestr("crop_config.json", json.dumps({"default": CROP_PX, "overrides": CROP_OVERRIDES,
                                                   "bottom": BOTTOM_OVERRIDES}))
        for fn in ("phase2_models.py", "eval_utils.py", "lr_cv.py"):
            z.write(ROOT / "src" / fn, fn)
    print(f"{pkg}: {len(keys)} image keys (originals + {len(extra)} extra frames), no labels")


# ------------------------------------------------------------------ decision rule pieces
def paired_lower_bound(d, p_cand, p_ref):
    """One-sided Bonferroni lower bound of the paired group-bootstrap difference in balanced accuracy."""
    g = d.assign(A=(p_cand >= 0.5).astype(int), B=(p_ref >= 0.5).astype(int))
    _, ca = ev._site_counts(g, "A")
    _, cb = ev._site_counts(g, "B")
    idx = np.random.default_rng(1).choice(len(ca), size=(N_BOOT, len(ca)), replace=True)
    diff = ev._boot_bal_acc(ca, idx) - ev._boot_bal_acc(cb, idx)
    diff = diff[~np.isnan(diff)]
    return float(np.percentile(diff, 100 * ALPHA / N_CMP))


def bal(d, p):
    return ev.summary(d.y, (p >= 0.5).astype(int))["bal_acc"]


def evaluate(d, name, p_runs, ref_runs):
    """p_runs / ref_runs: {fold_col: out-of-fold probabilities}. Applies the frozen rule."""
    gains = [bal(d, p_runs[c]) - bal(d, ref_runs[c]) for c in FOLD_COLS]
    lb = paired_lower_bound(d, p_runs["fold"], ref_runs["fold"])
    row = il.score(d, p_runs["fold"], ref_runs["fold"], name)
    row.update({"gain_locked": gains[0], "gain_r1": gains[1], "gain_r2": gains[2], "mean_gain": float(np.mean(gains)),
                "bonferroni_lb": lb,
                "passes": bool(lb > 0 and np.mean(gains) >= MIN_GAIN and min(gains) > 0)})
    return row


def runs_logreg(d, X, folds):
    return {c: il.oof(d.assign(**folds), X, fold_col=c) for c in FOLD_COLS}


def emb(name, keys):
    return il.load_emb(EMBD / f"emb_{name}.npz", keys).astype(np.float32)


def multi_frame_runs(d, folds, name):
    """M2: train each fold model on ORIGINAL frames only; median P(ice) over original + extra frames."""
    import lr_cv
    f = pd.read_csv(ROOT / "data" / "extra_frames" / "frames.csv")
    f = f[f.qc_pass & f.image_key.isin(set(d.image_key))]
    z = np.load(EMBD / f"emb_{name}.npz", allow_pickle=True)
    lk = dict(zip(z["keys"], z["emb"].astype(np.float32)))
    X = np.stack([lk[k] for k in d.image_key])
    y, g = d.y.to_numpy(), d.group.to_numpy()
    out = {}
    for c in FOLD_COLS:
        fc = folds[c] if c != "fold" else d.fold.to_numpy()
        p = np.full(len(d), np.nan)
        for k in sorted(set(fc)):
            tr, te = fc != k, np.where(fc == k)[0]
            C = lr_cv.choose_C(X[tr], y[tr], g[tr])
            feat = lr_cv.Features().fit(X[tr])
            clf = lr_cv._fit(feat.transform(X[tr]), y[tr], C)
            for i in te:
                key = d.image_key.iat[i]
                ks = [key] + f[f.image_key == key].extra_key.tolist()
                p[i] = float(np.median(clf.predict_proba(feat.transform(np.stack([lk[k] for k in ks])))[:, 1]))
        out[c] = p
    return out


def run():
    d = il.dev_table()
    folds = il.repeat_folds(d)
    folds["fold"] = d.fold.to_numpy()
    keys = d.image_key
    # sanity: Colab's S/CLS must match the laptop's current-model embeddings closely
    lap = il.load_emb(il.EMB / "emb_dinov2_vits14.npz", keys)
    col = emb("vits14_cls", keys)
    cos = (lap * col).sum(1) / (np.linalg.norm(lap, axis=1) * np.linalg.norm(col, axis=1))
    print(f"Colab vs laptop DINOv2-S CLS embeddings: min cosine {cos.min():.4f}")

    ref = runs_logreg(d, col, folds)                                   # B0 computed the same way as candidates
    print(f"B0 (Colab S/CLS) dev balanced accuracy, locked folds: {bal(d, ref['fold']):.3f}")
    cands = {"C1 DINOv2-S CLS+mean": "vits14_clsmean", "C2 DINOv2-B CLS": "vitb14_cls",
             "C3 DINOv2-B CLS+mean": "vitb14_clsmean", "C4 DINOv2-L CLS": "vitl14_cls",
             "C5 DINOv2-L CLS+mean": "vitl14_clsmean", "C6 SigLIP So400m": "siglip"}
    rows, runs = [], {}
    for name, f in cands.items():
        if not (EMBD / f"emb_{f}.npz").exists():
            rows.append({"candidate": name, "note": "embedding missing (Colab job failed)"})
            continue
        runs[name] = runs_logreg(d, emb(f, keys), folds)
        rows.append(evaluate(d, name, runs[name], ref))
        print(rows[-1]["candidate"], round(rows[-1]["bal_acc"], 3), "gain", round(rows[-1]["mean_gain"], 3),
              "LB", round(rows[-1]["bonferroni_lb"], 3), "PASS" if rows[-1]["passes"] else "")
    if "C5 DINOv2-L CLS+mean" in runs and "C6 SigLIP So400m" in runs:
        runs["C7 ensemble C5+C6"] = {c: (runs["C5 DINOv2-L CLS+mean"][c] + runs["C6 SigLIP So400m"][c]) / 2
                                    for c in FOLD_COLS}
        rows.append(evaluate(d, "C7 ensemble C5+C6", runs["C7 ensemble C5+C6"], ref))
    s1 = pd.DataFrame(rows)
    s1.to_csv(RES / "improve_dev_stage1.csv", index=False)
    passing = s1[s1.get("passes", False) == True]  # noqa: E712
    cost = {n: i for i, n in enumerate(["C1 DINOv2-S CLS+mean", "C2 DINOv2-B CLS", "C3 DINOv2-B CLS+mean",
                                        "C4 DINOv2-L CLS", "C5 DINOv2-L CLS+mean", "C6 SigLIP So400m",
                                        "C7 ensemble C5+C6"])}
    if len(passing):
        best = passing.mean_gain.max()
        near = passing[passing.mean_gain >= best - 0.005].copy()
        near["cost"] = near.candidate.map(cost)
        W = near.sort_values("cost").candidate.iloc[0]
    else:
        W = "B0 DINOv2-S CLS"
    print("Stage-1 winner:", W)

    # stage 2 on W (flip TTA and multi-frame are defined for single-backbone DINOv2 winners or B0)
    base_file = {"B0 DINOv2-S CLS": "vits14_cls", **cands}.get(W)
    ref2 = runs.get(W, ref) if W != "B0 DINOv2-S CLS" else ref
    rows2 = []
    if base_file and base_file.startswith("vit"):
        flip = base_file + "_flip" if base_file.endswith(("cls", "clsmean")) else None
        if flip and (EMBD / f"emb_{flip}.npz").exists():
            r = runs_logreg(d, emb(flip, keys), folds)
            rows2.append(evaluate(d, f"M1 {W} + flip TTA", r, ref2))
        r = multi_frame_runs(d, folds, base_file)
        rows2.append(evaluate(d, f"M2 {W} + multi-frame median", r, ref2))
    elif W.startswith("C7"):
        rows2.append({"candidate": "stage 2", "note": "not defined for the ensemble winner (protocol: single backbone)"})
    s2 = pd.DataFrame(rows2)
    s2.to_csv(RES / "improve_dev_stage2.csv", index=False)
    final = W
    if len(s2) and "passes" in s2 and s2.passes.any():
        final = s2[s2.passes].sort_values("mean_gain", ascending=False).candidate.iloc[0]
    msg = f"Adopted model (dev-only rule): {final}"
    (RES / "improve_dev_decision.txt").write_text(msg + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(s1.round(3).to_string(index=False))
    print(s2.round(3).to_string(index=False))
    print(msg)


if __name__ == "__main__":
    {"package": package, "run": run}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
