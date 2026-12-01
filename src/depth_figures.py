# AI-assisted (Claude), 2026-12-01, see ai_log.md
"""Paper figures for the depth round, drawn only from verified result files (docs/depth_results.md).
  fig_depth_reliability   reliability diagram, held-out, raw v1 vs Platt (A1)
  fig_depth_risk_coverage selective error vs coverage, held-out, with the frozen Learn-then-Test point (A3)
  fig_depth_season        three camera-winters picked by rule (HMM BA at the 90th / 50th / 10th percentile):
                          daily calibrated P(ice), HMM state, uncalibrated threshold, USGS proxy (D, G)
  fig_depth_gages         per-gage error rate vs photos per gage with a binomial 95% funnel (H1)
Writes PNG (200 dpi) and PDF to figures/."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binom  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG, P = ROOT / "results", ROOT / "figures", ROOT / "data" / "phenology"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def load():
    e = pd.read_csv(RES / "error_analysis_predictions.csv")
    k = json.load(open(ROOT / "models" / "v1_uncertainty.json"))
    lg = np.log(np.clip(e.p_v1, 1e-6, 1 - 1e-6) / (1 - np.clip(e.p_v1, 1e-6, 1 - 1e-6)))
    e["p_cal"] = 1 / (1 + np.exp(-(k["platt_slope"] * lg + k["platt_intercept"])))
    return e, k


def reliability(e):
    ho = e[e.set != "dev (out-of-fold)"]
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=(0, (3, 3)), label="perfect")
    for col, c, nm in (("p_v1", ORANGE, "raw v1 (ECE 0.075)"), ("p_cal", BLUE, "Platt (ECE 0.026)")):
        o = np.argsort(ho[col].to_numpy())
        parts = np.array_split(o, 10)
        x = [ho[col].to_numpy()[b].mean() for b in parts]
        y = [ho.y.to_numpy()[b].mean() for b in parts]
        ax.plot(x, y, color=c, lw=2, marker="o", ms=5, mec="white", mew=1, label=nm)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted P(ice)", ylabel="Observed ice share",
           title="Calibration on held-out photos (n 465)")
    ax.title.set_fontsize(9)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "fig_depth_reliability")


def risk_coverage(e, k):
    ho = e[e.set != "dev (out-of-fold)"]
    m = np.abs(ho.p_v1.to_numpy() - .5)
    err = ((ho.p_v1 >= .5).astype(int) != ho.y).to_numpy()
    o = np.argsort(-m)
    cov = np.arange(1, len(o) + 1) / len(o)
    risk = np.cumsum(err[o]) / np.arange(1, len(o) + 1)
    acc = m >= k["ltt_margin"]
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.plot(cov[19:], risk[19:], color=BLUE, lw=2)
    ax.axhline(0.05, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(0.31, 0.052, "5% target", color=INK2, fontsize=8, va="bottom")
    ax.plot(acc.mean(), err[acc].mean(), "o", color=ORANGE, ms=8, mec="white", mew=1.5, zorder=5)
    ax.annotate(f"frozen threshold |p − 0.5| ≥ {k['ltt_margin']}\ncoverage {acc.mean():.0%}, error {err[acc].mean():.1%}",
                (acc.mean(), err[acc].mean()), xytext=(0.45, 0.075), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set(xlim=(0.3, 1.0), ylim=(0, 0.1), xlabel="Coverage (share of photos accepted)",
           ylabel="Error on accepted photos")
    ax.set_title("Review flag on held-out photos (n 465)", fontsize=9)
    save(fig, "fig_depth_risk_coverage")


def season(k):
    R = pd.read_csv(RES / "depth_phenology_camera_winters.csv")
    h = R[(R.method == "hmm") & (R.ref_days > 100) & R.daily_ba.notna()].sort_values("daily_ba").reset_index(drop=True)
    picks = [h.iloc[int(round(q * (len(h) - 1)))] for q in (0.9, 0.5, 0.1)]
    cut = 1 / (1 + np.exp(-k["platt_intercept"]))
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 5.6), sharex=False)
    for ax, (tag, r) in zip(axes, zip(("90th", "50th", "10th"), picks)):
        z = np.load(P / f"series_{r.camera}_{r.winter}.npz")
        y0 = int(r.winter[:4])
        days = pd.date_range(f"{y0}-10-15", f"{y0 + 1}-05-15", freq="D")[:len(z["p"])]
        q = pd.Series(z["p"]).ffill().bfill().to_numpy()
        bands = [("USGS proxy", z["ref"]), ("uncalibrated cut", (q >= cut).astype(float)),
                 ("HMM state", (z["post"] >= .5).astype(float))]
        for i, (nm, s) in enumerate(bands):
            yb = 1.08 + i * 0.12
            for d, v in zip(days, s):
                if np.isnan(v):
                    continue
                ax.add_patch(plt.Rectangle((d, yb), pd.Timedelta(days=1), 0.09, color=BLUE if v else "#d9e7f7", lw=0))
            ax.text(days[0] - pd.Timedelta(days=2), yb + 0.045, nm, ha="right", va="center", fontsize=7, color=INK2)
        ax.plot(days, z["p"], color=INK2, lw=0.9, marker="o", ms=1.6, label="daily calibrated P(ice)")
        ax.plot(days, z["post"], color=ORANGE, lw=1.6, label="HMM posterior")
        ax.set_ylim(-0.03, 1.47)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlim(days[0], days[-1])
        nm = r.camera.replace("_", " ")
        ax.set_title(f"{nm}, {r.winter}: HMM daily BA {r.daily_ba:.2f} ({tag} percentile of 59)", fontsize=8.5, loc="left")
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonthday=1))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    axes[0].legend(loc="upper right", bbox_to_anchor=(1.0, 0.62), fontsize=7)
    fig.text(0.01, 0.005, "Bands: blue = ice, pale = open, blank = missing. Camera-winters picked by rule, not by eye.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0.06, 0.02, 1, 1))
    save(fig, "fig_depth_season")
    return [(r.camera, r.winter, round(r.daily_ba, 3)) for r in picks]


def gages(e):
    e = e.assign(err=((e.p_v1 >= .5).astype(int) != e.y).astype(int))
    g = e.groupby("group").err.agg(["size", "mean"])
    g = g[g["size"] >= 5]
    p0 = e[e.group.isin(g.index)].err.mean()
    n = np.arange(5, g["size"].max() + 1)
    hi = binom.ppf(0.975, n, p0) / n
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.fill_between(n, 0, hi, color="#d9e7f7", lw=0, label="95% range if every gage were alike")
    ax.axhline(p0, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(n[-1], p0 + 0.012, f"all gages {p0:.1%}", ha="right", fontsize=7, color=INK2)
    out = g["mean"] > binom.ppf(0.975, g["size"], p0) / g["size"]
    ax.scatter(g["size"][~out], g["mean"][~out], s=14, color=BLUE, edgecolor="white", lw=0.6, zorder=3)
    ax.scatter(g["size"][out], g["mean"][out], s=22, color=ORANGE, edgecolor="white", lw=0.6, zorder=4,
               label=f"above the range ({int(out.sum())} gages)")
    ax.set_xscale("log")
    ax.set(xlabel="Photos per gage (log scale)", ylabel="Error rate at the gage", ylim=(-0.02, 0.75))
    ax.set_title(f"Errors by gage ({len(g)} gages with ≥ 5 photos)", fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    save(fig, "fig_depth_gages")
    return int(out.sum()), p0


def main():
    e, k = load()
    reliability(e)
    risk_coverage(e, k)
    print("season picks:", season(k))
    print("gages above funnel, base error:", gages(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
