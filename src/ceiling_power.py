# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""How high could each held-out score go, how small a difference could each set detect, and what are the errors?

DESCRIPTIVE (no model is chosen or tuned here). Uses predictions already on file plus the blind photo verdicts
(results/photo_verdicts.csv, made by Claude, so read "photo" categories as an AI judgment until Connor's check).

1. Ceiling vs the USGS label: balanced accuracy of an "oracle" that is right about every clear photo (verdict I/O) and
   agrees with the USGS label on every partial (P) or unusable (U) photo. That is generous to the oracle, so the
   ceiling is an upper bound for any image model.
2. Smallest detectable difference (80% power, two-sided 5%) for a paired v2 - v1 balanced-accuracy comparison, from
   the set's own discordant-photo rates per class: var = 1/4 * (d_ice/n_ice + d_open/n_open) per unit difference,
   times a design effect of 1.1 (gage clustering, from the stats audit), MDE = 2.8 * SE.
3. Error breakdown per model: label disputed by the photo / partial ice / unusable / clear-photo model error.

  python src/ceiling_power.py   -> results/ceiling_power.csv, results/error_breakdown.csv
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as ev  # noqa: E402
import improve_lib as il  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DEFF = 1.1


def held_out():
    e = pd.read_csv(RES / "error_analysis_predictions.csv")
    h = e[e.set != "dev (out-of-fold)"].copy()
    m = joblib.load(ROOT / "models" / "dinov2b_clsmean_probe.joblib")
    X = il.load_emb(ROOT / "data" / "improve" / "emb_vitb14_clsmean.npz", h.image_key).astype(np.float32)
    h["p_v2"] = m["clf"].predict_proba(m["features"].transform(X))[:, 1]
    f = pd.read_csv(RES / "fresh_predictions.csv").assign(set="fresh")
    cols = ["image_key", "set", "group", "y", "p_v1", "p_v2"]
    d = pd.concat([h[cols], f[cols]], ignore_index=True)
    v = pd.read_csv(RES / "photo_verdicts.csv").drop_duplicates("image_key")[["image_key", "verdict"]]
    return d.merge(v, on="image_key", how="left")


def category(r):
    if pd.isna(r.verdict):
        return "not checked"
    if r.verdict in ("U", "P"):
        return {"U": "photo unusable", "P": "partial or shore ice"}[r.verdict]
    return "label disputed by photo" if (r.verdict == "I") != (r.y == 1) else "clear photo, label agrees"


def mde(g):
    a, b = (g.p_v1 >= 0.5).astype(int), (g.p_v2 >= 0.5).astype(int)
    disc = a != b
    ice, opn = g.y == 1, g.y == 0
    var = 0.25 * (disc[ice].mean() / ice.sum() + disc[opn].mean() / opn.sum()) * DEFF
    return 2.8 * np.sqrt(var), int(disc.sum())


def main():
    d = held_out()
    d["cat"] = d.apply(category, axis=1)
    rows, brk = [], []
    sets = [(s, d[d.set == s]) for s in ("locked test", "winter 2022-23", "fresh")] + [("all held-out pooled", d)]
    for name, g in sets:
        oracle = np.where(g.verdict.isin(["I", "O"]), (g.verdict == "I").astype(int), g.y)
        ceil = ev.summary(g.y, oracle)["bal_acc"]
        md, nd = mde(g)
        r = {"set": name, "n": len(g), "n_ice": int(g.y.sum()), "ice_groups": int(g[g.y == 1].group.nunique()),
             "ceiling_vs_usgs": ceil, "one_ice_photo_is_worth": 0.5 / g.y.sum(),
             "v1_vs_usgs": ev.summary(g.y, (g.p_v1 >= .5).astype(int))["bal_acc"],
             "v2_vs_usgs": ev.summary(g.y, (g.p_v2 >= .5).astype(int))["bal_acc"],
             "discordant_photos": nd, "mde80_v2_minus_v1": md}
        r["headroom_v1"] = r["ceiling_vs_usgs"] - r["v1_vs_usgs"]
        rows.append(r)
        for m in ("v1", "v2"):
            err = (g[f"p_{m}"] >= .5).astype(int) != g.y
            for c, n in g[err].cat.value_counts().items():
                brk.append({"set": name, "model": m, "category": c, "errors": int(n)})
    out = pd.DataFrame(rows)
    out["note"] = "descriptive; ceiling and categories use Claude's blind photo verdicts"
    out.to_csv(RES / "ceiling_power.csv", index=False)
    b = pd.DataFrame(brk).pivot_table(index=["set", "category"], columns="model", values="errors", fill_value=0)
    b.reset_index().to_csv(RES / "error_breakdown.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.drop(columns="note").round(3).to_string(index=False))
    print(b.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
