"""Builds the site's data files from the River Ice project. Reads only; never writes into that folder.

Run with the project's own Python (it has pandas):
  & "D:\\Connor's_Drive\\ml-final project\\.venv\\Scripts\\python.exe" tools\\build_data.py

Writes src/data/heat.json: every cold-region USGS camera ([lng, lat]), and for the cameras that have
labelled photos, the model's ice score (DINOv2-S probe, v1) and the USGS crew label, by month.
"""
# AI-assisted (Claude), 2026-11-29
import json
from pathlib import Path

import pandas as pd

PROJECT = Path(r"D:\Connor's_Drive\ml-final project")
OUT = Path(__file__).resolve().parent.parent / "src" / "data"
MONTHS = [11, 12, 1, 2, 3, 4]


SMALL = {"at", "near", "below", "above", "of", "the", "and", "in"}


def pretty(name):
    """'CLEARWATER RIVER AT RED LAKE FALLS MN' -> 'Clearwater River at Red Lake Falls'."""
    words = name.strip().replace(" NR ", " near ").replace(" Nr ", " near ").split()
    if len(words) > 1 and len(words[-1]) == 2 and words[-1].isupper():
        words = words[:-1]                       # trailing state code
    out = []
    for i, w in enumerate(words):
        lw = {"nr": "near", "abv": "above", "bl": "below", "blw": "below"}.get(w.lower(), w.lower())
        if lw != w.lower():
            out.append(lw)
        elif i and lw in SMALL:
            out.append(lw)
        elif w.isupper() or w.islower():
            out.append(w.capitalize())
        else:
            out.append(w)
    return " ".join(out)


def short(name):
    for sep in (" at ", " near ", " below ", " above "):
        if sep in name:
            return name.split(sep)[0]
    return name


def main():
    cams = pd.read_csv(PROJECT / "data/interim/cameras_cold.csv")
    pred = pd.read_csv(PROJECT / "results/error_analysis_predictions.csv")

    network = []
    where = {}
    for c in cams.itertuples():
        where[c.camId] = (c.camName, c.stateAbrv, round(c.lat, 4), round(c.lng, 4))
        network.append([round(c.lng, 4), round(c.lat, 4)])

    rows = []
    for cam, g in pred.groupby("camera"):
        if cam not in where:
            continue
        name, st, lat, lng = where[cam]
        months = {}
        for m in MONTHS:
            gm = g[g.month == m]
            if len(gm):
                months[str(m)] = {"n": int(len(gm)), "p": round(float(gm.p_v1.mean()), 3), "ice": round(float(gm.y.mean()), 3)}
        rows.append({
            "id": cam, "name": pretty(name), "state": st, "lng": lng, "lat": lat,
            "n": int(len(g)), "p": round(float(g.p_v1.mean()), 3), "ice": round(float(g.y.mean()), 3),
            "right": round(float((g.pred_v1 == g.y).mean()), 3),
            "months": months,
        })

    by_month = {}
    for m in MONTHS:
        gm = pred[pred.month == m]
        by_month[str(m)] = {"n": int(len(gm)), "ice": round(float(gm.y.mean()), 3), "p": round(float(gm.p_v1.mean()), 3),
                            "pred": round(float(gm.pred_v1.mean()), 3)}

    out = {
        "source": "ml-final project: results/error_analysis_predictions.csv (p_v1 = DINOv2-S probe; out-of-fold for "
                  "development photos, scored once for the locked test and winter 2022-23) and data/interim/cameras_cold.csv",
        "photos": int(len(pred)), "all": {"n": int(len(pred)), "ice": round(float(pred.y.mean()), 3),
                                          "pred": round(float(pred.pred_v1.mean()), 3)}, "cameras": len(rows), "network": network, "months": by_month, "cams": rows,
        "states": int(pred.state.nunique()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "heat.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"{len(rows)} cameras with photos, {len(network)} in the network, {len(pred)} photos")

    # The cameras the live feed follows: rivers with the most labelled ice, spread across states.
    feed = []
    seen_states = set()
    ranked = sorted(rows, key=lambda r: (-r["ice"] * r["n"], -r["n"]))
    for r in ranked:
        if r["state"] in seen_states and len(feed) < 4:
            continue
        g = pred[pred.camera == r["id"]].sort_values("image_time_utc")
        feed.append({
            "id": r["id"], "name": pretty(r["name"]), "short": short(pretty(r["name"])), "state": r["state"], "tz": cams.set_index("camId").tz.get(r["id"]),
            "history": [{"t": t[:10], "p": round(float(p), 3), "y": int(y)} for t, p, y in zip(g.image_time_utc, g.p_v1, g.y)],
        })
        seen_states.add(r["state"])
        if len(feed) == 6:
            break
    (OUT / "feed_cameras.json").write_text(json.dumps(feed, indent=1))
    print("feed:", ", ".join(f["id"] for f in feed))


if __name__ == "__main__":
    main()
