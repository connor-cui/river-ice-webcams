# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Analyse the Phase 3 shortcut tests (dev images only) and apply the decision rule fixed in
docs/phase3_protocol.md section 6 BEFORE these results existed.

Inputs: results/phase3_shortcut/ (unzipped phase3_shortcut_outputs.zip from notebooks/phase3_shortcut_run.py)
        results/phase3_mask_review.csv   (eye check: camera, accept 1/0, note) -- sites with accept=0 are dropped
Run with --all-masks for the sensitivity check (no eye check; outputs get the suffix _allmasks).
Output: results/phase3_shortcut_summary.csv, results/phase3_shortcut_swaps.csv, results/phase3_shortcut_gradcam.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SC = ROOT / "results" / "phase3_shortcut"
MODELS = ("dinov2_vits14", "resnet18")
FILLS = ("grey", "blur", "tile")


def group_boot_mean(df, col, n_boot=2000, seed=1):
    """95% CI of the mean of a 0/1 column, resampling whole gage groups."""
    g = df.groupby("group")[col].agg(["sum", "size"])
    s, n = g["sum"].to_numpy(), g["size"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), size=(n_boot, len(g)))
    m = s[idx].sum(1) / n[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def bal_ci(df, pcol):
    d = df.assign(pred=(df[pcol] >= 0.5).astype(int))
    b = ev.summary(d.y, d.pred)["bal_acc"]
    lo, hi = ev.site_bootstrap_ci(d, "bal_acc", n_boot=2000, seed=1)
    return b, lo, hi


def main():
    all_masks = "--all-masks" in sys.argv          # sensitivity check: skip the eye check, use every mask
    suffix = "_allmasks" if all_masks else ""
    rev = pd.read_csv(ROOT / "results" / "phase3_mask_review.csv")
    keep = set(rev.camera) if all_masks else set(rev[rev.accept == 1].camera)
    # Sensitivity (review 2026-11-17): cameras whose frames changed size, so the mask is stretched onto some
    # frames. Among accepted cameras only Wolf River is badly affected (3 of its 9 dev frames are 440 px tall
    # vs a 305 px mask); four others have one frame 2 px taller than the mask, which is negligible and kept.
    if "--drop-misaligned" in sys.argv:
        keep -= {"WI_Wolf_River_at_New_London", "WI_Underwood_Creek_at_Wauwatosa_ABOVE_WATER_FISH_CAMERA"}
        suffix += "_nomisaligned"
    orig = pd.read_csv(SC / "original_predictions.csv")
    V = pd.read_csv(SC / "variants_predictions.csv")
    V = V[V.camera.isin(keep)].copy()
    o = orig[orig.camera.isin(keep)].copy()
    print(f"Mask eye check: {len(keep)} of {len(rev)} site masks accepted; "
          f"{o.image_key.nunique()} dev images ({int(o.y.sum())} ice) at accepted sites")

    rows, swap_rows = [], []
    for m in MODELS:
        b, lo, hi = bal_ci(o, f"p_orig_{m}")
        rows.append({"model": m, "test": "original image", "fill": "-", "n": len(o), "value": b,
                     "ci": f"[{lo:.3f}, {hi:.3f}]", "metric": "balanced accuracy"})
        for kind in ("water_only", "background_only"):
            for f in FILLS:
                d = V[V.variant == f"{kind}_{f}"].rename(columns={"y_water": "y"})
                b, lo, hi = bal_ci(d, f"p_{m}")
                rows.append({"model": m, "test": kind, "fill": f, "n": len(d), "value": b,
                             "ci": f"[{lo:.3f}, {hi:.3f}]", "metric": "balanced accuracy"})
        for kind in ("swap_cross", "swap_same"):
            d = V[V.variant == kind].copy()
            d["follows_water"] = ((d[f"p_{m}"] >= 0.5).astype(int) == d.y_water).astype(int)
            parts = [("all", d)]
            if kind == "swap_cross":
                parts += [("ice water on open banks", d[d.y_water == 1]),
                          ("open water on ice banks", d[d.y_water == 0])]
            for name, s in parts:
                lo, hi = group_boot_mean(s, "follows_water")
                r = {"model": m, "test": kind, "fill": name, "n": len(s), "value": s.follows_water.mean(),
                     "ci": f"[{lo:.3f}, {hi:.3f}]",
                     "metric": "follows-water rate" if kind == "swap_cross" else "accuracy (same-class control)"}
                rows.append(r)
                swap_rows.append(r)
        # balanced follows-water: average of the two directions (so class balance does not drive it)
        cr = [r for r in rows if r["model"] == m and r["test"] == "swap_cross" and r["fill"] != "all"]
        rows.append({"model": m, "test": "swap_cross", "fill": "balanced (mean of both directions)",
                     "n": sum(r["n"] for r in cr), "value": float(np.mean([r["value"] for r in cr])), "ci": "",
                     "metric": "follows-water rate"})

    # probes trained on grey-fill variants vs the month-only baseline on the same images
    mo = pd.read_csv(ROOT / "results" / "oof_baselines.csv")[["image_key", "p_month"]]
    for m in MODELS:
        for kind in ("background_only_grey", "water_only_grey"):
            p = pd.read_csv(SC / f"probe_{m}_{kind}.csv").merge(o[["image_key", "y", "group", "mm_eval"]], on="image_key")
            for sub, d in (("all", p), ("month-matched", p[p.mm_eval])):
                b, lo, hi = bal_ci(d, "p")
                rows.append({"model": m, "test": f"probe trained on {kind}", "fill": sub, "n": len(d), "value": b,
                             "ci": f"[{lo:.3f}, {hi:.3f}]", "metric": "balanced accuracy"})
    for sub, d in (("all", o), ("month-matched", o[o.mm_eval])):
        d = d.merge(mo, on="image_key")
        b, lo, hi = bal_ci(d, "p_month")
        rows.append({"model": "month only", "test": "month-only baseline (same images)", "fill": sub, "n": len(d),
                     "value": b, "ci": f"[{lo:.3f}, {hi:.3f}]", "metric": "balanced accuracy"})

    res = pd.DataFrame(rows)

    # Grad-CAM: share of attribution inside the water mask divided by the mask's area share
    gc = pd.read_csv(SC / "gradcam_energy.csv")
    gc = gc[gc.image_key.isin(o.image_key)].copy()
    gc["ratio"] = gc.energy_in_water / gc.mask_area
    gcs = (gc.groupby(["model", "y"]).agg(n=("ratio", "size"), median_ratio=("ratio", "median"),
                                          share_ratio_above_1=("ratio", lambda r: float((r > 1).mean())),
                                          median_mask_area=("mask_area", "median")).reset_index())
    gcs["class"] = gcs.y.map({1: "ice", 0: "open"})

    # decision rule (protocol section 6), DINOv2 probe
    def v(test, fill, m="dinov2_vits14"):
        return float(res[(res.model == m) & (res.test == test) & (res.fill == fill)].value.iloc[0])
    verdicts = {}
    for m in MODELS:
        w_gt_b = all(v("water_only", f, m) > v("background_only", f, m) for f in FILLS)
        b_gt_w = all(v("background_only", f, m) > v("water_only", f, m) for f in FILLS)
        follows = v("swap_cross", "all", m)
        control = v("swap_same", "all", m)
        if w_gt_b and follows > 0.5 and control > 0.80:
            verdicts[m] = "uses the water"
        elif b_gt_w and follows < 0.5:
            verdicts[m] = "background shortcut"
        else:
            verdicts[m] = "inconclusive"
        verdicts[m] += (f" (water>background under all fills: {w_gt_b}; follows-water {follows:.3f}; "
                        f"same-class control {control:.3f})")
    res = pd.concat([res, pd.DataFrame([{"model": m, "test": "DECISION (protocol section 6)", "fill": "-", "n": "",
                                         "value": np.nan, "ci": "", "metric": t} for m, t in verdicts.items()])])

    pd.set_option("display.width", 220, "display.max_colwidth", 90)
    print(res.round(3).to_string(index=False))
    print(gcs.round(3).to_string(index=False))
    res.to_csv(ROOT / "results" / f"phase3_shortcut_summary{suffix}.csv", index=False)
    pd.DataFrame(swap_rows).to_csv(ROOT / "results" / f"phase3_shortcut_swaps{suffix}.csv", index=False)
    gcs.to_csv(ROOT / "results" / f"phase3_shortcut_gradcam{suffix}.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
