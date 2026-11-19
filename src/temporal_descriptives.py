# AI-assisted (Claude), 2026-11-19, see ai_log.md
"""Descriptive numbers the temporal plan (docs/temporal_protocol.md) lists but temporal_dev.py did not write out:
frames available per photo, and how often a window frame's prediction lands on the other side of 0.5 from the
labelled frame's (main folds only). Nothing here changes the decision in results/temporal_dev_decision.txt.

  python src/temporal_descriptives.py   -> results/temporal_dev_descriptives.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve_lib as il  # noqa: E402
import temporal_dev as td  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    d = il.dev_table()
    X = il.load_emb(ROOT / "data" / "improve" / "emb_vitb14_clsmean.npz", d.image_key).astype(np.float32)
    frames = pd.read_csv(td.T / "frames.csv")
    frames = frames[frames.qc_pass & frames.image_key.isin(set(d.image_key))].reset_index(drop=True)
    W = il.load_emb(td.T / "emb_vitb14_clsmean.npz", frames.frame_key).astype(np.float32)
    p_s, p_w = td.fold_predictions(d, X, frames, W, "fold")
    s = pd.Series(p_s, index=d.image_key)
    fr = frames.assign(p_w=p_w.to_numpy(), p_s=frames.image_key.map(s).to_numpy(),
                       y=frames.image_key.map(d.set_index("image_key").y).to_numpy())
    fr["flips"] = (fr.p_w >= .5) != (fr.p_s >= .5)
    fr["window_right"] = (fr.p_w >= .5).astype(int) == fr.y
    rows = []
    for off, g in fr.groupby("day_offset"):
        for cls, gc in [("all", g), ("ice (y=1)", g[g.y == 1]), ("open (y=0)", g[g.y == 0])]:
            rows.append({"day_offset": off, "class": cls, "frames": len(gc),
                         "share_other_side_of_0.5": gc.flips.mean(),
                         "window_frame_agrees_with_label": gc.window_right.mean(),
                         "median_abs_change_p": (gc.p_w - gc.p_s).abs().median()})
    # added after the stats-critic review: split by whether the model's call on the labelled photo is right
    fr["photo_wrong"] = (fr.p_s >= .5).astype(int) != fr.y
    for off_set, name in [((-1, 1), "d-1/d+1"), ((-7, 7), "d-7/d+7")]:
        g = fr[fr.day_offset.isin(off_set)]
        for lab, gw in [("photo wrong", g[g.photo_wrong]), ("photo right", g[~g.photo_wrong])]:
            per = gw.groupby("image_key").flips.agg(["any", "all"])
            rows.append({"day_offset": name, "class": lab, "frames": len(gw),
                         "share_other_side_of_0.5": gw.flips.mean(), "photos": len(per),
                         "photos_any_flip": int(per["any"].sum()), "photos_all_flip": int(per["all"].sum())})
        per = g.groupby("image_key").flips.any()
        rows.append({"day_offset": name, "class": "per photo (any frame flips)", "photos": len(per),
                     "photos_any_flip": int(per.sum()), "share_other_side_of_0.5": per.mean()})
    both = fr[fr.day_offset.isin((-1, 1))].pivot_table(index="image_key", columns="day_offset", values="p_w").dropna()
    rows.append({"day_offset": "d-1 vs d+1", "class": "photos with both; the two disagree", "photos": len(both),
                 "photos_any_flip": int(((both[-1] >= .5) != (both[1] >= .5)).sum())})
    n = frames[frames.day_offset.isin((-1, 1))].groupby("image_key").size().reindex(d.image_key, fill_value=0)
    for k, c in n.value_counts().sort_index().items():
        rows.append({"day_offset": "d-1/d+1", "class": f"photos with {k} window frames", "photos": int(c)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "temporal_dev_descriptives.csv", index=False)
    print(out.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
