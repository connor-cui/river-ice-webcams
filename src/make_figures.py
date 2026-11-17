# AI-assisted (Claude), 2026-11-17, see ai_log.md
"""Phase 4 figures (PNG, 200 dpi) in figures/. Each figure is drawn only if its input results exist.
Every figure carries a credit line for the data sources. Colours: fixed categorical order from a
colour-blind-checked palette (blue, orange, aqua first); text stays in neutral ink.

  fig_leakage.png       site-group vs site-winter vs random folds (dev)        <- results/phase3_leakage.csv
  fig_dev_vs_test.png   balanced accuracy, dev CV vs locked test, with CIs     <- phase2_comparison + phase3_test_results
  fig_shortcut.png      water-only vs background-only, and swap follow rates  <- results/phase3_shortcut_summary.csv
  fig_examples.png      example test images with labels and DINOv2 predictions <- phase3_test_predictions_all.csv
  fig_per_site.png      DINOv2 accuracy per test gage (+ results/phase3_test_confusion.csv) <- same predictions
Also needs: results/phase2_comparison.csv (README step 15) and data/processed/images_crop100/ (step 6).
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"     # palette slots 1, 2, 3, 7
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CREDIT = ("Data: USGS field measurements (api.waterdata.usgs.gov) and USGS NIMS webcam images (public domain); "
          "air temperature: Iowa Environmental Mesonet ASOS.")
NAMES = {"month": "Month only", "fdd_net": "FDD (net)", "fdd_cum": "FDD (cumulative)",
         "probe_resnet18": "ResNet-18 probe", "fusion_resnet18": "ResNet-18 + FDD",
         "lpft_resnet18_s0": "LP-FT ResNet-18", "probe_dinov2_vits14": "DINOv2 probe",
         "fusion_dinov2_vits14": "DINOv2 + FDD"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def ci(s):
    lo, hi = map(float, re.findall(r"[-+]?\d*\.\d+", s)[:2])
    return lo, hi


def finish(fig, ax, name, note=""):
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.01, -0.06, (note + "\n" if note else "") + CREDIT, fontsize=7, color=INK2, va="top")
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def bars(ax, groups, series, values, errs, colors, width=0.26):
    x = np.arange(len(groups))
    for i, (s, c) in enumerate(zip(series, colors)):
        off = (i - (len(series) - 1) / 2) * (width + 0.02)
        v = np.array(values[i], float)
        e = np.array(errs[i], float) if errs[i] is not None else None
        ax.bar(x + off, v, width, color=c, label=s, edgecolor="white", linewidth=1)
        if e is not None:
            ax.errorbar(x + off, v, yerr=e, fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
    ax.set_xticks(x, groups)


def fig_leakage():
    f = RES / "phase3_leakage.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    d = d[~d.split.str.startswith("gap")]
    models = list(dict.fromkeys(d.model))
    splits = ["site-group folds (locked)", "site-winter folds", "random image folds"]
    labels = ["Site-grouped (used)", "Site seen, other winters", "Random images"]
    vals, errs = [], []
    for s in splits:
        v, e = [], []
        for m in models:
            x = d[(d.model == m) & (d.split == s)]
            if s.startswith("site-group"):
                lo, hi = ci(x.ci.iloc[0]); b = x.bal_acc.iloc[0]
                v.append(b); e.append([[b - lo], [hi - b]])
            else:
                v.append(x.bal_acc.mean()); e.append([[x.bal_acc.mean() - x.bal_acc.min()], [x.bal_acc.max() - x.bal_acc.mean()]])
        vals.append(v); errs.append(np.hstack(e))
    fig, ax = plt.subplots(figsize=(8, 4))
    bars(ax, [m.replace(" (", "\n(") for m in models], labels, vals, errs, [S1, S2, S3])
    ax.set_ylim(0, 1.0); ax.set_ylabel("Balanced accuracy (dev)")
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.12))
    ax.set_title("How the cross-validation split changes the score", loc="left", pad=28)
    finish(fig, ax, "fig_leakage.png", "Error bars: site-grouped = 95% group-bootstrap CI; other splits = min-max over 5 random seeds. "
           "Dotted line = chance (0.5).")


def fig_dev_vs_test():
    a, b = RES / "phase2_comparison.csv", RES / "phase3_test_results.csv"
    if not (a.exists() and b.exists()):
        return
    dev = pd.read_csv(a); dev = dev[dev.subset == "all dev"]
    tst = pd.read_csv(b); tst = tst[tst.subset == "all test"]
    order = ["month", "fdd_net", "probe_resnet18", "lpft_resnet18_s0", "fusion_dinov2_vits14", "probe_dinov2_vits14"]
    dev_name = {"lpft_resnet18_s0": "lpft_resnet18"}   # dev row = LP-FT seed 0 (as in the paired tests)
    vals, errs = [[], []], [[], []]
    shown = []
    for m in order:
        dr = dev[dev.model == dev_name.get(m, m)]
        tr = tst[tst.model == m]
        if dr.empty or tr.empty:
            continue
        shown.append(m)
        for i, r in enumerate([dr.iloc[0], tr.iloc[0]]):
            lo, hi = ci(r.bal_acc_ci)
            vals[i].append(r.bal_acc); errs[i].append([[r.bal_acc - lo], [hi - r.bal_acc]])
    fig, ax = plt.subplots(figsize=(9, 4))
    bars(ax, [NAMES[m].replace(" ", "\n", 1) for m in shown], ["Dev (site-grouped CV)", "Locked test (new rivers)"],
         vals, [np.hstack(e) for e in errs], [S1, S2], width=0.36)
    ax.set_ylim(0, 1.0); ax.set_ylabel("Balanced accuracy")
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.12))
    ax.set_title("Dev cross-validation vs the locked test set (scored once)", loc="left", pad=28)
    finish(fig, ax, "fig_dev_vs_test.png", "Error bars: 95% CI, bootstrap over gage groups. Test: 209 images, 62 ice, 39 gages (FDD rows: 199 images with FDD).")


def fig_shortcut():
    f = RES / "phase3_shortcut_summary.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    groups, vals, errs = [], [[], [], []], [[], [], []]
    for m, lab in (("dinov2_vits14", "DINOv2"), ("resnet18", "ResNet-18")):
        for kind, kl in (("water_only", "water\nonly"), ("background_only", "background\nonly")):
            groups.append(f"{lab}\n{kl}")
            for i, fill in enumerate(("grey", "blur", "tile")):
                r = d[(d.model == m) & (d.test == kind) & (d.fill == fill)].iloc[0]
                lo, hi = ci(r.ci)
                vals[i].append(r.value); errs[i].append([[r.value - lo], [hi - r.value]])
    bars(ax, groups, ["grey fill", "blur fill", "tiled fill"], vals, [np.hstack(e) for e in errs], [S1, S2, S3], width=0.24)
    for m, x0 in (("dinov2_vits14", 0.5), ("resnet18", 2.5)):
        o = d[(d.model == m) & (d.test == "original image")].value.iloc[0]
        ax.hlines(o, x0 - 0.9, x0 + 0.9, color=INK, lw=1.2, ls="--")
    ax.set_ylim(0, 1.0); ax.set_ylabel("Balanced accuracy (dev, fold models)")
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.14))
    ax.set_title("Which part of the photo carries the answer?", loc="left", pad=30)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax = axes[1]
    sw = d[(d.test == "swap_cross") & d.fill.isin(["ice water on open banks", "open water on ice banks"])]
    groups, vals, errs = ["ice water on\nopen banks", "open water on\nice banks"], [[], []], [[], []]
    for i, m in enumerate(("dinov2_vits14", "resnet18")):
        for fill in ("ice water on open banks", "open water on ice banks"):
            r = sw[(sw.model == m) & (sw.fill == fill)].iloc[0]
            lo, hi = ci(r.ci)
            vals[i].append(r.value); errs[i].append([[r.value - lo], [hi - r.value]])
    bars(ax, groups, ["DINOv2", "ResNet-18"], vals, [np.hstack(e) for e in errs], [S1, S4], width=0.34)
    ax.set_ylim(0, 1.0); ax.set_ylabel("Share of predictions that follow the water")
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.14))
    ax.set_title("Same-site swaps", loc="left", pad=30)
    finish(fig, ax, "fig_shortcut.png", "Left: dashed line = score on the unmodified photos. Water masks: SegFormer-b0 (ADE20K), one per "
           "site from its open-water dates, checked by eye (by the AI). Error bars: 95% group-bootstrap CI.")


def fig_per_site_and_confusion():
    """Protocol section 3 promised a per-site dot plot and confusion matrices (added 2026-11-17, from the
    committed test predictions; no new scoring)."""
    f = RES / "phase3_test_predictions_all.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    rows = []
    for c in [c for c in d.columns if c.startswith("p_")]:
        g = d[d[c].notna()]
        pred = (g[c] >= 0.5).astype(int)
        rows.append({"model": c[2:], "n": len(g), "ice_called_ice": int(((g.y == 1) & (pred == 1)).sum()),
                     "ice_called_open": int(((g.y == 1) & (pred == 0)).sum()),
                     "open_called_ice": int(((g.y == 0) & (pred == 1)).sum()),
                     "open_called_open": int(((g.y == 0) & (pred == 0)).sum())})
    pd.DataFrame(rows).to_csv(RES / "phase3_test_confusion.csv", index=False)
    print("wrote", RES / "phase3_test_confusion.csv")
    s = (d.assign(ok=((d.p_probe_dinov2_vits14 >= 0.5).astype(int) == d.y))
         .groupby("site").agg(n=("y", "size"), n_ice=("y", "sum"), acc=("ok", "mean")).reset_index()
         .sort_values(["acc", "n"]).reset_index(drop=True))
    fig, ax = plt.subplots(figsize=(8, 4))
    has_ice = s.n_ice > 0
    for mask, col, lab in ((has_ice, S1, "gage with ice images"), (~has_ice, S2, "gage with open water only")):
        ax.scatter(np.where(mask)[0], s.acc[mask], s=18 + 12 * s.n[mask], color=col, label=lab,
                   edgecolor="white", linewidth=1, zorder=3)
    ax.set_ylim(-0.05, 1.05); ax.set_xticks([])
    ax.set_xlabel("Test gages (39), sorted by accuracy; dot size = number of test images")
    ax.set_ylabel("Share of the gage's test images right")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("DINOv2 probe on the locked test set, gage by gage", loc="left")
    finish(fig, ax, "fig_per_site.png", "Plain accuracy per gage (most gages have one class only). 209 images, 39 gages.")


def fig_examples():
    f = RES / "phase3_test_predictions_all.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    d["pred"] = (d.p_probe_dinov2_vits14 >= 0.5).astype(int)
    rng = np.random.default_rng(3)
    picks = []
    for y, p, title in ((1, 1, "Ice, predicted ice"), (0, 0, "Open, predicted open"),
                        (1, 0, "Ice, predicted open (miss)"), (0, 1, "Open, predicted ice (false alarm)")):
        s = d[(d.y == y) & (d.pred == p)]
        if len(s):
            picks.append((s.iloc[rng.integers(len(s))], title))
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.2))
    for ax, (r, title) in zip(axes.flat, picks):
        ax.imshow(Image.open(ROOT / "data" / "processed" / "images_crop100" / r.image_key).convert("RGB"))
        cam = r.image_key.split("/")[1]
        ax.set_title(f"{title}\nP(ice) = {r.p_probe_dinov2_vits14:.2f} | {cam.replace('_', ' ')[:48]}", fontsize=8, loc="left")
        ax.axis("off")
    for ax in list(axes.flat)[len(picks):]:
        ax.axis("off")
    fig.text(0.01, -0.02, "Locked test images (rivers never used in training); DINOv2 probe predictions. Overlay text cropped.\n"
             "Images: USGS National Imagery Management System (NIMS) webcams, public domain.", fontsize=7, color=INK2)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "fig_examples.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / "fig_examples.png")


if __name__ == "__main__":
    fig_leakage(); fig_dev_vs_test(); fig_shortcut(); fig_examples(); fig_per_site_and_confusion()
