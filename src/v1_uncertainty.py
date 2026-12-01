# AI-assisted (Claude), 2026-11-30, see ai_log.md
"""Adopted depth-round methods for model v1 (docs/depth_results.md, docs/depth_protocol.md).

Only the pieces that passed their frozen rule AND have a clear reason to work are here:
  - Platt calibration (A1: held-out Brier -0.008 [-0.015, -0.001])
  - class-conditional conformal set at 95% (A2: held-out coverage ice 0.970, open 0.945)
  - Learn-then-Test review flag |p - 0.5| < 0.19 (A3: held-out selective error 0.035 at 92% coverage)
  - sticky HMM daily ice state over a camera's days (D/G: same daily accuracy as an
    uncalibrated-cut threshold, +0.007 n.s., with a steadier record: 1.1 ice runs per winter vs 1.9 for a
    7-day median and 5.5 unsmoothed)
Everything is fitted on dev out-of-fold v1 scores only (results/error_analysis_predictions.csv), exactly as in
depth_methods.py / depth_phenology_run.py. Valid for v1 only: v2/v3 scores were never calibrated or tested.
Not adopted (failed or untested rule): noise-robust retraining, confident-learning pruning, usability gate, HMM
season dates (no better than a plain threshold), patch maps.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PACK = ROOT / "models" / "v1_uncertainty.json"
ALPHA = 0.05
LTT_MARGIN = 0.19                      # frozen in depth round A3 (results/depth_summary.txt)
HMM = dict(prior=0.212, stay=0.98, temper=0.5, p0_ice=0.1)
K_RUN = 7


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def build():
    from sklearn.linear_model import LogisticRegression
    e = pd.read_csv(ROOT / "results" / "error_analysis_predictions.csv")
    d = e[e.set == "dev (out-of-fold)"]
    p, y = d.p_v1.to_numpy(), d.y.to_numpy()
    pl = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
    q = {}
    for c in (0, 1):
        s = np.sort(1 - np.where(c == 1, p, 1 - p)[y == c])
        n = len(s)
        q[c] = float(s[min(n - 1, int(np.ceil((n + 1) * (1 - ALPHA))) - 1)])
    pack = {"platt_slope": float(pl.coef_[0][0]), "platt_intercept": float(pl.intercept_[0]),
            "alpha": ALPHA, "q_open": q[0], "q_ice": q[1], "ltt_margin": LTT_MARGIN, "hmm": HMM, "k_run": K_RUN,
            "source": "dev out-of-fold p_v1; see docs/depth_results.md"}
    PACK.parent.mkdir(exist_ok=True)
    PACK.write_text(json.dumps(pack, indent=2))
    return pack


def load():
    return json.loads(PACK.read_text()) if PACK.exists() else build()


def calibrate(p, pack=None):
    k = pack or load()
    return 1 / (1 + np.exp(-(k["platt_slope"] * logit(p) + k["platt_intercept"])))


def answer_set(p, pack=None):
    """95% class-conditional conformal set from raw v1 P(ice): 'ice', 'open', 'ice or open' (or 'none')."""
    k = pack or load()
    ice, opn = (1 - p) <= k["q_ice"], p <= k["q_open"]
    return "ice or open" if ice and opn else "ice" if ice else "open" if opn else "none"


def review(p, pack=None):
    return abs(p - 0.5) < (pack or load())["ltt_margin"]


def season(times_utc, p_raw, tz):
    """Daily ice state for one camera: mean raw logit per local day (09:00-16:00, the try-it daylight window) -> Platt -> sticky HMM.
    Returns a DataFrame (day, n_photos, p_day, p_hmm, ice) and the ice-on / ice-off dates (runs >= 7 days)."""
    import depth_phenology as ph
    k = load()
    fr = pd.DataFrame({"time_utc": pd.to_datetime(times_utc, utc=True), "logit": logit(p_raw)})
    d = ph.daily_logits(fr, tz, day_hours=(9, 16))
    p_day = 1 / (1 + np.exp(-(k["platt_slope"] * d.logit.to_numpy() + k["platt_intercept"])))
    post, _ = ph.hmm_posterior(p_day, **k["hmm"])
    state = (post >= .5).astype(int)
    ev = ph.events(state, k=k["k_run"])
    days = list(d.index)
    out = pd.DataFrame({"day": days, "n_photos": d.n.to_numpy(), "p_day": p_day, "p_hmm": post, "ice": state})
    on = days[ev["ice_on"]] if ev["ice_on"] is not None else None
    off = days[ev["ice_off"]] if ev["ice_off"] is not None and ev["ice_off"] < len(days) else None
    return out, {"ice_on": on, "ice_off": off, "ice_runs": ev["n_runs"], "ice_days": ev["ice_days"]}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
