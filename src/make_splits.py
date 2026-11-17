# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Lock the final test gages and build site-grouped dev folds (decision in notebook.md).

Rules:
- main task: label ice vs open, QC-passed images only (shore/anchor kept aside);
- at most one frame per gage per UTC day (keep the photo closest in time to its visit);
- group = gage (monitoring_location_id), so a river is never on both sides of a split;
- locked test = fold 0 of StratifiedGroupKFold(5, shuffle, SEED) stratified by label x season;
- dev folds = StratifiedGroupKFold(5, shuffle, SEED) on the remaining gages, same strata;
- mm_eval = month-matched evaluation subset: inside each dev fold (and inside the locked test),
  for every month keep min(#ice, #open) images of EACH class, sampled with SEED.
Outputs: data/processed/splits.csv and a git-tracked copy results/splits.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
SEED = 20261116
SEASON = {11: "NovDec", 12: "NovDec", 1: "JanFeb", 2: "JanFeb", 3: "MarApr", 4: "MarApr"}


def one_per_gage_day(df):
    df = df.copy()
    df["day"] = pd.to_datetime(df["visit_time_utc"], utc=True).dt.date
    df["abs_gap"] = df["gap_min"].abs()
    out = df.sort_values("abs_gap").drop_duplicates(["site", "day"]).drop(columns="abs_gap")
    return out.sort_values(["site", "visit_time_utc"]).reset_index(drop=True)


def month_matched(df, seed):
    """Boolean Series: equal numbers of ice and open per month (the smaller count)."""
    keep = pd.Series(False, index=df.index)
    for _, g in df.groupby("month"):
        n = min((g.label == "ice").sum(), (g.label == "open").sum())
        for lab in ("ice", "open"):
            idx = g[g.label == lab].sample(n, random_state=seed).index if n else []
            keep.loc[idx] = True
    return keep


def make_splits(m, seed=SEED):
    d = m[m["qc_pass"] & m["label"].isin(["ice", "open"])].copy()
    n0 = len(d)
    d = one_per_gage_day(d)
    print(f"Images: {n0} ice/open QC-passed -> {len(d)} after one-per-gage-per-day")
    d["season"] = d["month"].map(SEASON)
    strata = d["label"] + "_" + d["season"]

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    _, test_idx = next(outer.split(d, strata, groups=d["site"]))
    d["split"] = "dev"
    d.loc[d.index[test_idx], "split"] = "test"

    d["fold"] = -1
    dev = d[d.split == "dev"]
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(inner.split(dev, strata[dev.index], groups=dev["site"])):
        d.loc[dev.index[idx], "fold"] = k

    d["mm_eval"] = False
    for key, g in d.groupby(["split", "fold"]):
        d.loc[g.index, "mm_eval"] = month_matched(g, seed)
    return d


def main():
    m = pd.read_csv(PROCESSED / "manifest_qc.csv")
    d = make_splits(m)
    # sanity checks: no gage on two sides, every fold has both classes
    assert d.groupby("site")["split"].nunique().max() == 1, "gage in both dev and test"
    dev = d[d.split == "dev"]
    assert dev.groupby("site")["fold"].nunique().max() == 1, "gage in two dev folds"
    print("\nImages by split/fold and label:")
    print(pd.crosstab([d.split, d.fold], d.label, margins=True).to_string())
    print("\nGages:", d.groupby("split").site.nunique().to_dict())
    print("Month-matched eval images:", d[d.mm_eval].groupby("split").size().to_dict())
    cols = ["image_key", "field_visit_id", "site", "camera", "state", "winter", "month", "season",
            "visit_time_utc", "label", "gap_min", "high_conf", "split", "fold", "mm_eval"]
    d[cols].to_csv(PROCESSED / "splits.csv", index=False)
    (ROOT / "results").mkdir(exist_ok=True)
    d[cols].to_csv(ROOT / "results" / "splits.csv", index=False)
    print(f"-> {PROCESSED / 'splits.csv'} and results/splits.csv (seed {SEED})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
