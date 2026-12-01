# AI-assisted (Claude), 2026-12-01, see ai_log.md
"""Depth round G (docs/depth_protocol.md, frozen before running): robustness of the season-tracker result.
Reads data/phenology/series_*.npz (from depth_phenology_run.py score) and data/phenology/usgs_daily.csv.
Writes results/depth_robustness.csv and results/depth_robustness_summary.txt."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_phenology as ph  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
P, RES = ROOT / "data" / "phenology", ROOT / "results"
NB = 2000


def ba(y, pred):
    ok = ~np.isnan(y)
    y, pred = np.asarray(y)[ok].astype(int), np.asarray(pred)[ok]
    if len(set(y)) < 2:
        return np.nan
    return 0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())


def boot(df, stat, unit="site"):
    rng = np.random.default_rng(5)
    u = df[unit].unique()
    idx = {k: np.where(df[unit].to_numpy() == k)[0] for k in u}
    vals = [stat(df.iloc[np.concatenate([idx[k] for k in rng.choice(u, len(u), replace=True)])]) for _ in range(NB)]
    vals = [v for v in vals if np.isfinite(v)]
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def smoother(p, w=7):
    s = pd.Series(p).rolling(w, center=True, min_periods=1).median().ffill().bfill()
    return (s.to_numpy() >= 0.5).astype(int)


def main():
    R = pd.read_csv(RES / "depth_phenology_camera_winters.csv")
    keep = R[(R.method == "hmm") & (R.ref_days > 100) & R.daily_ba.notna()][["camera", "site", "winter"]]
    u = pd.read_csv(P / "usgs_daily.csv")
    L, rows = [], []
    say = lambda s: (print(s), L.append(s))  # noqa: E731
    S = {}
    for r in keep.itertuples():
        f = P / f"series_{r.camera}_{r.winter}.npz"
        z = np.load(f)
        y0 = int(r.winter[:4])
        days = pd.date_range(f"{y0}-10-15", f"{y0 + 1}-05-15", freq="D")
        q = u[u.site == r.site].assign(day=lambda d: pd.to_datetime(d.day)).set_index("day").reindex(days)
        qual = q.qualifier.fillna("").astype(str).str.upper()
        strict = np.where(qual.str.contains("ICE"), 1.0, np.where(z["ref"] == 0, 0.0, np.nan))
        S[(r.camera, r.winter)] = dict(site=r.site, p=z["p"], hmm=(z["post"] >= .5).astype(int),
                                       thr=ph.threshold_state(z["p"]), smooth=smoother(z["p"]), ref=z["ref"],
                                       strict=strict, month=days.month.to_numpy())
    say(f"camera-winters: {len(S)} on {keep.site.nunique()} gages")
    for (cam, w), s in S.items():
        others = [o["ref"] for (c2, w2), o in S.items() if w2 == w and o["site"] != s["site"]]
        plac = np.nanmean([ba(o, s["hmm"]) for o in others]) if others else np.nan
        mid = np.isin(s["month"], [12, 1, 2])
        rows.append({"camera": cam, "winter": w, "site": s["site"],
                     "hmm": ba(s["ref"], s["hmm"]), "thr": ba(s["ref"], s["thr"]), "smooth": ba(s["ref"], s["smooth"]),
                     "placebo": plac,
                     "strict_n_ice": int(np.nansum(s["strict"] == 1)), "strict_n_open": int(np.nansum(s["strict"] == 0)),
                     "strict_hmm": ba(s["strict"], s["hmm"]), "strict_thr": ba(s["strict"], s["thr"]),
                     "mid_gain": ba(np.where(mid, s["ref"], np.nan), s["hmm"]) - ba(np.where(mid, s["ref"], np.nan), s["thr"]),
                     "shoulder_gain": ba(np.where(~mid, s["ref"], np.nan), s["hmm"]) - ba(np.where(~mid, s["ref"], np.nan), s["thr"])})
    D = pd.DataFrame(rows)
    D.to_csv(RES / "depth_robustness.csv", index=False)

    g = D.hmm - D.thr
    lo, hi = boot(D, lambda d: (d.hmm - d.thr).mean())
    say(f"reference: D paired gain HMM - threshold {g.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] (should match D's +0.031)")
    say(f"G1 smoothing control: BA HMM {D.hmm.mean():.3f}, 7-day median {D.smooth.mean():.3f}, threshold {D.thr.mean():.3f}")
    lo, hi = boot(D, lambda d: (d.hmm - d.smooth).mean())
    say(f"   HMM - smoother {(D.hmm - D.smooth).mean():+.3f} [{lo:+.3f}, {hi:+.3f}] -> "
        + ("the HMM adds more than plain smoothing" if lo > 0 else "not shown: the D gain is a smoothing gain"))
    lo2, hi2 = boot(D, lambda d: (d.smooth - d.thr).mean())
    say(f"   smoother - threshold {(D.smooth - D.thr).mean():+.3f} [{lo2:+.3f}, {hi2:+.3f}] (descriptive)")
    Dp = D.dropna(subset=["placebo"])
    lo, hi = boot(Dp, lambda d: (d.hmm - d.placebo).mean())
    say(f"G2 placebo pairing: true gage BA {Dp.hmm.mean():.3f} vs other gages same winter {Dp.placebo.mean():.3f}; "
        f"difference {(Dp.hmm - Dp.placebo).mean():+.3f} [{lo:+.3f}, {hi:+.3f}] -> "
        + ("the camera tracks its own river" if lo > 0 else "not shown"))
    St = D[(D.strict_n_ice >= 10) & (D.strict_n_open >= 10)].dropna(subset=["strict_hmm", "strict_thr"])
    if len(St) >= 3:
        lo, hi = boot(St, lambda d: (d.strict_hmm - d.strict_thr).mean())
        say(f"G3 strict ICE-only reference: {len(St)} camera-winters on {St.site.nunique()} gages; BA HMM {St.strict_hmm.mean():.3f}, "
            f"threshold {St.strict_thr.mean():.3f}; difference {(St.strict_hmm - St.strict_thr).mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    else:
        say(f"G3 strict ICE-only reference: only {len(St)} camera-winters qualify; not reported")
    loo = [(D[D.site != s].hmm - D[D.site != s].thr).mean() for s in D.site.unique()]
    say(f"G4 leave-one-gage-out gain: min {min(loo):+.3f}, max {max(loo):+.3f} -> "
        + ("not driven by one gage" if min(loo) > 0 else "depends on single gages"))
    lo, hi = boot(D.dropna(subset=["mid_gain"]), lambda d: d.mid_gain.mean())
    lo2, hi2 = boot(D.dropna(subset=["shoulder_gain"]), lambda d: d.shoulder_gain.mean())
    say(f"G5 gain on Dec-Feb days {D.mid_gain.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] (n {D.mid_gain.notna().sum()}); "
        f"Oct-Nov + Mar-May {D.shoulder_gain.mean():+.3f} [{lo2:+.3f}, {hi2:+.3f}] (n {D.shoulder_gain.notna().sum()})")
    (RES / "depth_robustness_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
