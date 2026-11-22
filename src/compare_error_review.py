# AI-assisted (Claude), 2026-11-22, see ai_log.md
"""Score Connor's blind review of the 19 unreviewed dev errors (checks/error_review.html, made by make_error_review.py).

For the errors: what the photos show, and an updated version of the report's table "how much dev balanced accuracy a
model that sees better could still gain" (the 51 reviewed errors keep Claude's verdicts; the 19 get Connor's).
For the decoys (correct photos, same labels and margins): how often Connor's verdict matches the USGS label, as a check
on the reviewer.

  python src/compare_error_review.py checks/error_review_connor.csv  -> results/error_review_summary.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CATS = {"genuine model error (photo agrees with label)": "genuine", "photo contradicts the USGS label": "contra",
        "partial or shore ice": "P", "unusable photo": "U", "not answered / never reviewed": "none"}


def category(label, verdict):
    if verdict in ("P", "U"):
        return verdict
    if verdict in ("I", "O"):
        return "genuine" if (verdict == "I") == (label == "ice") else "contra"
    return "none"


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "checks" / "error_review_connor.csv"
    k = pd.read_csv(ROOT / "checks" / "error_review_key.csv")
    c = pd.read_csv(path)[["photo", "verdict", "checked_by"]]
    d = k.merge(c, on="photo", how="left")
    d["verdict"] = d.verdict.astype(object).where(d.verdict.isin(["I", "O", "P", "U"]))
    print(f"{d.verdict.notna().sum()} of {len(d)} photos answered (by {', '.join(map(str, c.checked_by.dropna().unique()))})")
    print("\nErrors and decoys, reviewer's verdict vs USGS label:\n", pd.crosstab([d.group, d.label], d.verdict.fillna("-")))

    # all 70 dev errors: Claude's verdicts for the reviewed ones, the reviewer's for these 19
    p = pd.read_csv(ROOT / "results" / "temporal_dev_predictions.csv")
    lab = pd.read_csv(ROOT / "results" / "splits.csv").set_index("image_key").label
    p["label"] = p.image_key.map(lab)
    n_open, n_ice = int((p.y == 0).sum()), int((p.y == 1).sum())
    err = p[(p.p_S >= .5).astype(int) != p.y].copy()
    ai = pd.read_csv(ROOT / "results" / "photo_verdicts.csv").drop_duplicates("image_key").set_index("image_key").verdict
    rev = d[d.group == "error"].set_index("image_key").verdict
    err["verdict"] = err.image_key.map(ai).astype(object).fillna(err.image_key.map(rev).astype(object))
    err["source"] = err.image_key.map(lambda x: "Claude" if x in ai.index else "reviewer")
    err["cat"] = [category(a, b) for a, b in zip(err.label, err.verdict)]
    err["ba_lost"] = err.y.map({0: 1 / (2 * n_open), 1: 1 / (2 * n_ice)})
    rows = []
    for name, cat in CATS.items():
        g = err[err.cat == cat]
        rows.append({"part": "all 70 dev errors", "category": name, "false_ice": int((g.y == 0).sum()),
                     "missed_ice": int((g.y == 1).sum()), "from_this_review": int((g.source == "reviewer").sum()),
                     "bal_acc_lost": round(g.ba_lost.sum(), 4)})
    dec = d[(d.group == "decoy") & d.verdict.isin(["I", "O"])]
    agree = ((dec.verdict == "I") == (dec.label == "ice")).mean() if len(dec) else float("nan")
    rows.append({"part": "decoys (correct photos)", "category": "clear (I/O) verdicts; share agreeing with USGS label",
                 "from_this_review": len(dec), "decoy_agreement": round(agree, 3)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "error_review_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n", out.to_string(index=False))
    g = out[out.category.str.startswith("genuine")].bal_acc_lost.iloc[0]
    print(f"\nMost a model that sees better could gain on dev (fix every genuine error, break nothing): +{g:.4f}"
          f" (the smallest detectable difference is about +0.009 to +0.016)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
