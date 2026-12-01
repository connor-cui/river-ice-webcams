# AI-assisted (Claude), 2026-12-01, see ai_log.md
"""Post-hoc checks (NOT in the frozen plan; reported as post-hoc in docs/depth_results.md, sections A2 and G).
Makes every post-hoc number reproducible from the repo:
  1. conformal coverage on held-out photos whose gage (site) never appears in dev
  2. season tracker vs fairer cuts: uncalibrated 0.5 (calibrated 0.275) and the HMM's neutral point (calibrated = prior)
  3. tighter placebos for G2: same-state gages, nearest other gage, same camera in a different winter
Writes results/depth_posthoc.csv (per camera-winter) and results/depth_posthoc_summary.txt."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_phenology as ph  # noqa: E402
from depth_robustness import ba, boot, smoother  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
P, RES = ROOT / "data" / "phenology", ROOT / "results"


def coverage_unseen(say):
    e = pd.read_csv(RES / "error_analysis_predictions.csv")
    dev = e[e.set == "dev (out-of-fold)"]
    ho = e[(e.set != "dev (out-of-fold)") & ~e.site.isin(set(dev.site))]
    say(f"1. held-out photos on gages (site) never in dev: {len(ho)} ({ho.site.nunique()} gages); "
        f"2022-23 photos on dev gages: {int(((e.set == 'winter 2022-23') & e.site.isin(set(dev.site))).sum())}")
    for a in (0.05, 0.10):
        q = {}
        for c in (0, 1):
            s = np.sort(1 - np.where(c == 1, dev.p_v1, 1 - dev.p_v1)[dev.y == c])
            q[c] = s[min(len(s) - 1, int(np.ceil((len(s) + 1) * (1 - a))) - 1)]
        say(f"   alpha {a}: ice coverage {((1 - ho.p_v1) <= q[1])[ho.y == 1].mean():.3f} (n {int(ho.y.sum())}), "
            f"open {(ho.p_v1 <= q[0])[ho.y == 0].mean():.3f} (n {int((ho.y == 0).sum())})")


def main():
    L = []
    say = lambda s: (print(s), L.append(s))  # noqa: E731
    coverage_unseen(say)

    k = json.load(open(ROOT / "models" / "v1_uncertainty.json"))
    cut_raw = 1 / (1 + np.exp(-k["platt_intercept"]))
    cut_prior = k["hmm"]["prior"]
    R = pd.read_csv(RES / "depth_phenology_camera_winters.csv")
    keep = R[(R.method == "hmm") & (R.ref_days > 100) & R.daily_ba.notna()][["camera", "site", "winter"]]
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv").set_index("camId")
    S = {}
    for r in keep.itertuples():
        z = np.load(P / f"series_{r.camera}_{r.winter}.npz")
        S[(r.camera, r.winter)] = dict(site=r.site, p=z["p"], hmm=(z["post"] >= .5).astype(int), ref=z["ref"],
                                       state=cams.stateAbrv.get(r.camera), lat=cams.lat.get(r.camera),
                                       lon=cams.lng.get(r.camera))
    rows = []
    for (cam, w), s in S.items():
        q = pd.Series(s["p"]).ffill().bfill().to_numpy()
        med = pd.Series(s["p"]).rolling(7, center=True, min_periods=1).median().ffill().bfill().to_numpy()
        st = {"thr_cal": (q >= .5).astype(int), "thr_raw": (q >= cut_raw).astype(int), "thr_prior": (q >= cut_prior).astype(int),
              "smooth_raw": (med >= cut_raw).astype(int)}
        row = {"camera": cam, "winter": w, "site": s["site"], "hmm": ba(s["ref"], s["hmm"]), "runs_hmm": len(ph.runs(s["hmm"]))}
        for nm, x in st.items():
            row[nm] = ba(s["ref"], x)
            row["runs_" + nm] = len(ph.runs(x))
        row["sens_thr_cal"] = np.nanmean(np.where(s["ref"] == 1, st["thr_cal"] == 1, np.nan))
        row["spec_thr_cal"] = np.nanmean(np.where(s["ref"] == 0, st["thr_cal"] == 0, np.nan))
        same_w = [(c2, o) for (c2, w2), o in S.items() if w2 == w and o["site"] != s["site"]]
        row["placebo_all"] = np.nanmean([ba(o["ref"], s["hmm"]) for _, o in same_w]) if same_w else np.nan
        ss = [o for _, o in same_w if o["state"] == s["state"]]
        row["placebo_state"] = np.nanmean([ba(o["ref"], s["hmm"]) for o in ss]) if ss else np.nan
        if same_w:
            dist = [np.hypot((o["lat"] - s["lat"]) * 111, (o["lon"] - s["lon"]) * 111 * np.cos(np.radians(s["lat"])))
                    for _, o in same_w]
            j = int(np.argmin(dist))
            row["placebo_nearest"], row["nearest_km"] = ba(same_w[j][1]["ref"], s["hmm"]), dist[j]
        ow = [o for (c2, w2), o in S.items() if c2 == cam and w2 != w]
        n_ = lambda o: min(len(o["ref"]), len(s["hmm"]))  # noqa: E731  (leap years: align by days since 15 Oct)
        row["placebo_otherwinter"] = np.nanmean([ba(o["ref"][:n_(o)], s["hmm"][:n_(o)]) for o in ow]) if ow else np.nan
        rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(RES / "depth_posthoc.csv", index=False)
    say(f"2. season tracker, {len(D)} camera-winters on {D.site.nunique()} gages; cuts on calibrated p: "
        f"0.5, uncalibrated 0.5 = {cut_raw:.3f}, HMM neutral point (prior) = {cut_prior:.3f}")
    say(f"   calibrated-0.5 threshold: sensitivity {D.sens_thr_cal.mean():.3f}, specificity {D.spec_thr_cal.mean():.3f}")
    for nm in ["thr_cal", "thr_raw", "thr_prior", "smooth_raw", "hmm"]:
        say(f"   {nm:10s}: BA {D[nm].mean():.3f}, ice runs per winter {D['runs_' + nm].mean():.1f}")
    for nm in ["thr_raw", "thr_prior", "smooth_raw"]:
        lo, hi = boot(D, lambda d, nm=nm: (d.hmm - d[nm]).mean())
        say(f"   HMM - {nm}: {(D.hmm - D[nm]).mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    lo, hi = boot(D, lambda d: (d.runs_hmm - d.runs_smooth_raw).mean())
    say(f"   ice runs, HMM - smooth_raw: {(D.runs_hmm - D.runs_smooth_raw).mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
    say("3. placebo margins (own gage BA - placebo BA), HMM state:")
    for nm in ["placebo_all", "placebo_state", "placebo_nearest", "placebo_otherwinter"]:
        d = D.dropna(subset=[nm])
        lo, hi = boot(d, lambda x, nm=nm: (x.hmm - x[nm]).mean())
        extra = f", median distance {d.nearest_km.median():.0f} km" if nm == "placebo_nearest" else ""
        say(f"   {nm:20s}: n {len(d)}, {(d.hmm - d[nm]).mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{extra}")
    (RES / "depth_posthoc_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
