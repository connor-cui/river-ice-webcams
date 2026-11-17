# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Phase 2: daily air temperature for every gage from the nearest airport (ASOS) station (IEM).

Rules (docs/plan.md): nearest station within 50 km whose archive starts by 2022-10-01;
keep up to 3 candidates per gage so a station with a gappy winter can be replaced.
IEM asks for sequential requests 2 s apart; all responses are cached by http_cache.
Outputs: data/interim/gage_stations.csv, data/interim/weather_daily.csv
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # works with python -I too (2026-11-17)
import http_cache as h  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data" / "interim"
IEM = "https://mesonet.agron.iastate.edu"
START, END = "2022-10-01", "2026-04-30"
MAX_KM, N_CAND = 50, 3
ALL_STATES = ("AK AL AR AZ CA CO CT DE FL GA HI IA ID IL IN KS KY LA MA MD ME MI MN MO MS MT NC ND NE "
              "NH NJ NM NV NY OH OK OR PA RI SC SD TN TX UT VA VT WA WI WV WY").split()


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def stations_for(state):
    g = h.get_json(f"{IEM}/geojson/network/{state}_ASOS.geojson", pause=2)
    rows = []
    for f in g["features"]:
        p = f["properties"]
        lon, lat = f["geometry"]["coordinates"][:2]
        rows.append({"station": p["sid"], "network": p["network"], "name": p.get("sname"),
                     "lat": lat, "lon": lon, "archive_begin": p.get("archive_begin"),
                     "archive_end": p.get("archive_end")})
    return pd.DataFrame(rows)


def main():
    cams = pd.read_csv(INTERIM / "cameras_cold.csv", dtype={"nwisId": str})
    used = pd.read_csv(ROOT / "data" / "processed" / "manifest_qc.csv")["site"].unique()
    gages = (cams[cams.monitoring_location_id.isin(used)]
             .drop_duplicates("monitoring_location_id")[["monitoring_location_id", "stateAbrv", "lat", "lng"]])
    print(f"{len(gages)} gages in {gages.stateAbrv.nunique()} states")

    # all states, so a nearer station across a state line is found (refinement round 1)
    st = pd.concat([stations_for(s) for s in ALL_STATES], ignore_index=True)
    st = st[(pd.to_datetime(st.archive_begin, errors="coerce") <= START)
            & (st.archive_end.isna() | (pd.to_datetime(st.archive_end, errors="coerce") >= END))]
    print(f"{len(st)} ASOS stations with archives covering {START}..{END}")

    cand = []
    for g in gages.itertuples():
        d = haversine_km(g.lat, g.lng, st.lat.values, st.lon.values)
        order = np.argsort(d)[:N_CAND]
        for rank, i in enumerate(order):
            if d[i] <= MAX_KM:
                cand.append({"site": g.monitoring_location_id, "rank": rank, "dist_km": round(d[i], 1),
                             **st.iloc[i][["station", "network", "name"]].to_dict()})
    cand = pd.DataFrame(cand)
    cand.to_csv(INTERIM / "gage_stations.csv", index=False)
    no_st = set(gages.monitoring_location_id) - set(cand.site)
    print(f"Gages with a station within {MAX_KM} km: {cand.site.nunique()}/{len(gages)} "
          f"(none: {len(no_st)}); median nearest distance "
          f"{cand[cand['rank'] == 0].dist_km.median():.1f} km")

    frames = []
    for net, grp in cand.groupby("network"):
        ids = ",".join(sorted(grp.station.unique()))
        raw = h.get(f"{IEM}/cgi-bin/request/daily.py",
                    {"network": net, "stations": ids, "sts": START, "ets": END,
                     "var": "max_temp_f,min_temp_f", "format": "csv", "na": "M"}, pause=2)
        df = pd.read_csv(io.BytesIO(raw), na_values=["M", "None", ""])
        df["network"] = net
        frames.append(df)
        print(f"{net}: {grp.station.nunique()} stations, {len(df)} station-days", flush=True)
    w = pd.concat(frames, ignore_index=True)
    w.to_csv(INTERIM / "weather_daily.csv", index=False)
    print(f"Wrote {len(w)} station-days; columns: {list(w.columns)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
