# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Phase 2: accumulated freezing degree days (AFDD) for every QC-passed image's visit.

Rules (docs/plan.md, tightened in refinement round 1):
- daily mean T = (Tmax + Tmin)/2 in degC; season runs Oct 1 - Apr 30;
- gaps of <= 2 days are linearly filled;
- a station-winter is VALID only if, after that fill, Nov 1 - Mar 31 has no missing day and the whole
  season has <= 5% missing (remaining Oct/Apr gaps are interpolated). Missing days are never counted
  as zero frost.
- ONE station per gage-winter: the nearest valid one among up to 3 within 50 km (no per-visit switching);
- AFDD_cum = running sum of max(0, -T)  (never decreases)
  AFDD_net = running max(0, previous + (-T))  (thaw days subtract, floored at 0)
- each visit gets the values from the day before the visit's LOCAL date (camera time zone).
Output: data/interim/visit_fdd.csv (one row per QC-passed image in manifest_qc.csv)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data" / "interim"
WINTERS = {"2022-23": 2022, "2023-24": 2023, "2024-25": 2024, "2025-26": 2025}
MAX_GAP, MAX_MISSING = 2, 0.05


def season_series(daily, start_year):
    """Daily mean T for Oct 1 .. Apr 30, gaps <= 2 days filled. Returns (t, missing_raw, missing_after)."""
    idx = pd.date_range(f"{start_year}-10-01", f"{start_year + 1}-04-30", freq="D")
    t = daily.reindex(idx)
    missing = t.isna().mean()
    # fill only gaps of <= MAX_GAP days; pandas' limit= would partly fill longer gaps
    isna = t.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    short_gap = isna & (run_len <= MAX_GAP)
    filled = t.interpolate(limit_area="inside")
    t = t.where(~short_gap, filled)
    return t, missing, t.isna().mean()


def core_complete(t, start_year):
    """True if Nov 1 - Mar 31 has no missing day."""
    core = t[f"{start_year}-11-01":f"{start_year + 1}-03-31"]
    return not core.isna().any()


def afdd(t):
    """Return (cumulative, net) AFDD series from daily mean temperature t (degC, no NaN expected)."""
    frost = (-t).clip(lower=0)
    cum = frost.cumsum()
    net, s = [], 0.0
    for v in (-t).values:
        s = max(0.0, s + v)
        net.append(s)
    return cum, pd.Series(net, index=t.index)


def build_station_afdd(w):
    w = w.copy()
    w["tmean_c"] = ((w["max_temp_f"] + w["min_temp_f"]) / 2 - 32) * 5 / 9
    w["day"] = pd.to_datetime(w["day"])
    out, qc = {}, []
    for (net, stn), g in w.groupby(["network", "station"]):
        daily = g.set_index("day")["tmean_c"].sort_index()
        daily = daily[~daily.index.duplicated()]
        for winter, y in WINTERS.items():
            t, miss_raw, miss_after = season_series(daily, y)
            ok = (miss_after <= MAX_MISSING) and core_complete(t, y)
            qc.append({"network": net, "station": stn, "winter": winter, "missing_raw": round(miss_raw, 3),
                       "missing_after_fill": round(miss_after, 3), "valid": ok})
            if ok:
                t = t.interpolate(limit_direction="both")   # only Oct/Apr gaps can remain here
                cum, net_s = afdd(t)
                out[(net, stn, winter)] = pd.DataFrame({"tmean_c": t, "afdd_cum": cum, "afdd_net": net_s})
    return out, pd.DataFrame(qc)


def main():
    w = pd.read_csv(INTERIM / "weather_daily.csv")
    cand = pd.read_csv(INTERIM / "gage_stations.csv")
    cams = pd.read_csv(INTERIM / "cameras_cold.csv")
    m = pd.read_csv(ROOT / "data" / "processed" / "manifest_qc.csv")
    m = m[m.qc_pass].copy()
    tz = cams.set_index("camId")["tz"].to_dict()
    series, qc = build_station_afdd(w)
    qc.to_csv(INTERIM / "station_winter_qc.csv", index=False)
    print(f"Station-winters valid: {qc.valid.sum()}/{len(qc)}")

    # one station per gage-winter: nearest valid candidate
    chosen = {}
    for (site, winter), _ in m.groupby(["site", "winter"]):
        for c in cand[cand.site == site].sort_values("rank").itertuples():
            if (c.network, c.station, winter) in series:
                chosen[(site, winter)] = c
                break

    rows = []
    for r in m.itertuples():
        local = pd.Timestamp(r.visit_time_utc).tz_convert(tz.get(r.camera, "UTC"))
        prev_day = pd.Timestamp(local.date()) - pd.Timedelta(days=1)
        rec = {"image_key": r.image_key, "site": r.site, "winter": r.winter, "fdd_day": prev_day.date()}
        c = chosen.get((r.site, r.winter))
        if c is not None:
            s = series[(c.network, c.station, r.winter)]
            if prev_day in s.index:
                rec.update({"station": c.station, "network": c.network, "dist_km": c.dist_km,
                            "station_rank": c.rank, **s.loc[prev_day].round(2).to_dict()})
        rows.append(rec)
    v = pd.DataFrame(rows)
    # two same-day visits can pick the same crew-free frame; same day -> same AFDD, keep one row per image
    v = v.drop_duplicates("image_key")
    v.to_csv(INTERIM / "visit_fdd.csv", index=False)
    have = v["afdd_net"].notna()
    print(f"Images with AFDD: {have.sum()}/{len(v)}; nearest station not valid -> backup for "
          f"{(v.station_rank > 0).sum()} images")
    j = v.merge(m[["image_key", "label", "month"]], on="image_key")
    print("\nMedian AFDD_net (degC-days) by label and month:")
    print(j.pivot_table(index="label", columns="month", values="afdd_net", aggfunc="median")
          .reindex(columns=[11, 12, 1, 2, 3, 4]).round(0).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
