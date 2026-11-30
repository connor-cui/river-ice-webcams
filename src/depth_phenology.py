# AI-assisted (Claude), 2026-11-30, see ai_log.md
"""Part D of docs/depth_protocol.md: daily ice state and ice-on / ice-off dates from per-photo scores.

Pure functions (tested on synthetic data in tests/test_depth_phenology.py). Running them on real cameras needs
full-winter frames and DINOv2 weights, which are downloads that wait for Connor's OK; `usgs_ice_days` shows the
validation query against the USGS daily-value "Ice" qualifier but is not called by the tests.

Pipeline per camera-winter:
  daily_logits(frames)  -> one row per local day: mean logit of daylight frames, frame count (missing days kept)
  hmm_posterior(...)    -> sticky two-state HMM, forward-backward; emissions = calibrated p / prior, tempered
  events(state)         -> ice-on = first day of first run >= k ice days; ice-off = day after the last such run
  baselines: threshold, threshold + k-day persistence, PELT change points on the daily logit
"""
import numpy as np
import pandas as pd


def daily_logits(frames, tz, day_hours=(8, 16)):
    """frames: DataFrame with columns time_utc (datetime-like), logit. Returns index = every local date from the first
    to the last frame, columns logit (NaN if no daylight frame) and n."""
    t = pd.to_datetime(frames.time_utc, utc=True).dt.tz_convert(tz)
    f = frames.assign(local=t)
    f = f[(f.local.dt.hour >= day_hours[0]) & (f.local.dt.hour < day_hours[1])]
    g = f.groupby(f.local.dt.date).logit.agg(["mean", "size"]).rename(columns={"mean": "logit", "size": "n"})
    days = pd.date_range(min(g.index), max(g.index), freq="D").date
    return g.reindex(days).assign(n=lambda z: z.n.fillna(0).astype(int))


def hmm_posterior(p_day, prior=0.21, stay=0.98, temper=0.5, p0_ice=0.1):
    """Two-state HMM (0 open, 1 ice). p_day: calibrated daily P(ice), NaN = missing (no emission).
    Emission likelihood for state s is (p_s / prior_s) ** temper (scaled-likelihood trick, tempered because a day's
    frames are correlated). Returns P(ice) per day (forward-backward) and the Viterbi path."""
    p = np.asarray(p_day, float)
    n = len(p)
    A = np.array([[stay, 1 - stay], [1 - stay, stay]])
    E = np.ones((n, 2))
    ok = ~np.isnan(p)
    pc = np.clip(p[ok], 1e-4, 1 - 1e-4)
    E[ok, 1] = (pc / prior) ** temper
    E[ok, 0] = ((1 - pc) / (1 - prior)) ** temper
    a = np.zeros((n, 2))
    c = np.zeros(n)
    a[0] = np.array([1 - p0_ice, p0_ice]) * E[0]
    c[0] = a[0].sum()
    a[0] /= c[0]
    for t in range(1, n):
        a[t] = (a[t - 1] @ A) * E[t]
        c[t] = a[t].sum()
        a[t] /= c[t]
    b = np.ones((n, 2))
    for t in range(n - 2, -1, -1):
        b[t] = A @ (E[t + 1] * b[t + 1])
        b[t] /= b[t].sum()
    post = a * b
    post /= post.sum(axis=1, keepdims=True)
    # Viterbi
    la, le = np.log(A), np.log(E)
    v = np.log(np.array([1 - p0_ice, p0_ice])) + le[0]
    bp = np.zeros((n, 2), int)
    for t in range(1, n):
        s = v[:, None] + la
        bp[t] = s.argmax(axis=0)
        v = s.max(axis=0) + le[t]
    path = np.zeros(n, int)
    path[-1] = v.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    return post[:, 1], path


def runs(state):
    """(start, end_exclusive) of every run of 1s."""
    s = np.r_[0, np.asarray(state, int), 0]
    d = np.diff(s)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def events(state, k=7):
    """ice-on index, ice-off index (day after the last >= k run), number of ice runs (any length), total ice days."""
    st = np.asarray(state, int)
    long = [r for r in runs(st) if r[1] - r[0] >= k]
    on = long[0][0] if long else None
    off = long[-1][1] if long else None
    return {"ice_on": on, "ice_off": off, "n_runs": len(runs(st)), "ice_days": int(st.sum())}


def threshold_state(p_day, thr=0.5):
    p = pd.Series(np.asarray(p_day, float)).ffill().bfill().to_numpy()
    return (p >= thr).astype(int)


def persistence_state(p_day, k=3, thr=0.5):
    """Switch state only after k consecutive days on the other side of thr (missing days carry the last value)."""
    raw = threshold_state(p_day, thr)
    out, cur, streak = np.zeros_like(raw), raw[0], 0
    for i, r in enumerate(raw):
        streak = streak + 1 if r != cur else 0
        if streak >= k:
            cur, streak = r, 0
            out[max(0, i - k + 1):i + 1] = cur
        out[i] = cur
    return out


def pelt(x, penalty=None, min_size=14):
    """PELT with a Gaussian mean-change cost on the daily logit (NaNs interpolated). Returns change-point indices."""
    x = pd.Series(np.asarray(x, float)).interpolate(limit_direction="both").to_numpy()
    n = len(x)
    if penalty is None:
        penalty = 2 * np.log(n) * np.var(x) if np.var(x) > 0 else 1.0
    cs, cs2 = np.r_[0, np.cumsum(x)], np.r_[0, np.cumsum(x * x)]

    def cost(i, j):
        m = j - i
        return cs2[j] - cs2[i] - (cs[j] - cs[i]) ** 2 / m
    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    last = np.zeros(n + 1, int)
    cand = [0]
    for t in range(min_size, n + 1):
        vals = [(F[s] + cost(s, t) + penalty, s) for s in cand if t - s >= min_size]
        if vals:
            F[t], last[t] = min(vals)
        cand = [s for s in cand if t - s < min_size or F[s] + cost(s, t) <= F[t]] + [t - min_size + 1]
    cps, t = [], n
    while t > 0:
        s = last[t]
        if s > 0:
            cps.append(s)
        t = s
    return sorted(cps)


def pelt_state(x, thr_logit=0.0, **kw):
    """Segment means from PELT, then ice where the segment mean logit >= thr_logit."""
    xi = pd.Series(np.asarray(x, float)).interpolate(limit_direction="both").to_numpy()
    b = [0] + pelt(xi, **kw) + [len(xi)]
    out = np.zeros(len(xi), int)
    for i, j in zip(b[:-1], b[1:]):
        out[i:j] = int(xi[i:j].mean() >= thr_logit)
    return out


def usgs_ice_days(site, start, end):
    """Validation reference (not run in tests): days whose daily-mean discharge carries the 'Ice' qualifier.
    New OGC API (legacy WaterServices is being retired in 2027)."""
    import requests
    url = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/items"
    q = {"monitoring_location_id": site, "parameter_code": "00060", "statistic_id": "00003",
         "time": f"{start}/{end}", "properties": "time,value,qualifier,approval_status", "f": "json", "limit": 1000}
    r = requests.get(url, params=q, timeout=60)
    r.raise_for_status()
    rows = [f["properties"] for f in r.json().get("features", [])]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["ice"] = df.qualifier.astype(str).str.contains("Ice", case=False)
    return df
