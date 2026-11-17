# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Lock the final test groups and build site-grouped dev folds (decision in notebook.md).

Rules:
- main task: label ice vs open, QC-passed images only (shore/anchor kept aside);
- at most one frame per gage per UTC day (keep the photo closest in time to its visit);
- GROUP = gages within 10 km of each other (connected components), so neighbouring gages on the same
  stream, bridge or weather station are never on both sides of a split (plan.md: "sites that share a
  bridge or a camera view should be merged into one group"; refinement rounds 1-2: 3 km left same-stream
  pairs 3-5.5 km apart on opposite sides);
- the test set may contain ONLY gages that no model has ever scored: a group is test only if every gage in
  it is in results/original_test_gages.csv (the round-0 test gages, never scored). Mixed groups go to dev.
  (Round 2 found that redrawing the test set had moved 39 already-scored dev gages into test.)
- the FIRST run writes the git-tracked results/locked_groups.csv; later runs READ it and never recompute it.
  A NEW gage joins the locked groups within GROUP_KM only if they are all on one side; otherwise it is
  left out (split="unlocked") and reported.
- mm_eval = month-matched evaluation subset inside each dev fold and inside the test split.
Outputs: data/processed/splits.csv and results/splits.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
LOCK = ROOT / "results" / "locked_groups.csv"
ORIGINAL_TEST = ROOT / "results" / "original_test_gages.csv"
SEED = 20261116
GROUP_KM = 10.0
SEASON = {11: "NovDec", 12: "NovDec", 1: "JanFeb", 2: "JanFeb", 3: "MarApr", 4: "MarApr"}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def gage_groups(coords, km=GROUP_KM):
    """coords: DataFrame site, lat, lng. Returns {site: group_id}; group_id = smallest site id in it."""
    sites = coords.site.tolist()
    lat, lng = coords.lat.to_numpy(), coords.lng.to_numpy()
    parent = list(range(len(sites)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(sites)):
        d = haversine_km(lat[i], lng[i], lat, lng)
        for j in np.where(d <= km)[0]:
            if j != i:
                parent[find(i)] = find(j)
    comp = {}
    for i, s in enumerate(sites):
        comp.setdefault(find(i), []).append(s)
    return {s: min(members) for members in comp.values() for s in members}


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


def create_lock(d, seed=SEED):
    """First run only: test = groups made only of never-scored original test gages; dev folds for the rest."""
    strata = d["label"] + "_" + d["season"]
    original = set(pd.read_csv(ORIGINAL_TEST)["site"])
    all_original = d.groupby("group")["site"].apply(lambda s: set(s) <= original)
    test_groups = set(all_original[all_original].index)
    mixed = d.groupby("group")["site"].apply(lambda s: bool(set(s) & original) and not set(s) <= original)
    print(f"Test groups (all gages never scored): {len(test_groups)}; "
          f"original test gages moved to dev because their group has seen gages: "
          f"{len(set(d[d.group.isin(mixed[mixed].index)].site) & original)}")
    dev = d[~d.group.isin(test_groups)]
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_of = {}
    for k, (_, idx) in enumerate(inner.split(dev, strata[dev.index], groups=dev["group"])):
        for g in dev.iloc[idx]["group"].unique():
            fold_of[g] = k
    rows = [{"group": g, "split": "test", "fold": -1} for g in sorted(test_groups)]
    rows += [{"group": g, "split": "dev", "fold": f} for g, f in sorted(fold_of.items())]
    lock = pd.DataFrame(rows)
    members = d.groupby("group").site.unique().apply(lambda s: ";".join(sorted(s)))
    lock["sites"] = lock.group.map(members)
    return lock


def make_splits(m, coords, seed=SEED):
    d = m[m["qc_pass"] & m["label"].isin(["ice", "open"])].copy()
    n0 = len(d)
    d = one_per_gage_day(d)
    print(f"Images: {n0} ice/open QC-passed -> {len(d)} after one-per-gage-per-day")
    d["season"] = d["month"].map(SEASON)
    grp = gage_groups(coords[coords.site.isin(d.site)])
    d["group"] = d.site.map(grp)
    multi = pd.Series(grp).value_counts()
    print(f"Gages: {d.site.nunique()} in {d.group.nunique()} groups "
          f"({(multi > 1).sum()} groups merge 2+ gages within {GROUP_KM} km)")

    if LOCK.exists():
        lock = pd.read_csv(LOCK)
        print(f"Using existing lock {LOCK.name} (never recomputed)")
    else:
        lock = create_lock(d, seed)
        lock.to_csv(LOCK, index=False)
        print(f"Created NEW lock {LOCK} - commit it to git")
    split_of = lock.set_index("group")["split"].to_dict()
    fold_of = lock.set_index("group")["fold"].to_dict()
    locked_sites = {s: g for g, ss in zip(lock.group, lock.sites) for s in ss.split(";")}
    xy = coords.set_index("site")[["lat", "lng"]]

    def assign(site):
        if site in locked_sites:                       # already locked: keep its group
            return locked_sites[site]
        near = [g for s2, g in locked_sites.items() if s2 in xy.index and site in xy.index and
                haversine_km(xy.loc[site, "lat"], xy.loc[site, "lng"], xy.loc[s2, "lat"], xy.loc[s2, "lng"]) <= GROUP_KM]
        sides = {(split_of[g], fold_of[g]) for g in near}
        if len(sides) == 1 and next(iter(sides))[0] == "test":   # test is frozen: never grows (fix 2026-11-17)
            print(f"New gage {site} left out: only locked TEST groups nearby")
            return None
        if len(sides) == 1:                            # all nearby locked dev groups agree -> join
            print(f"New gage {site} joins locked group {near[0]}")
            return near[0]
        print(f"New gage {site} left out: {'no locked group nearby' if not near else 'near groups on different sides'}")
        return None

    d["group"] = [assign(s) for s in d.site]
    d["split"] = d.group.map(split_of).fillna("unlocked")
    d["fold"] = d.group.map(fold_of).fillna(-1).astype(int)
    if (d.split == "unlocked").any():
        print(f"WARNING: {(d.split == 'unlocked').sum()} images from gages not in the lock are left out")
    d["mm_eval"] = False
    for _, g in d[d.split != "unlocked"].groupby(["split", "fold"]):
        d.loc[g.index, "mm_eval"] = month_matched(g, seed)
    return d


def main():
    m = pd.read_csv(PROCESSED / "manifest_qc.csv")
    cams = pd.read_csv(ROOT / "data" / "interim" / "cameras_cold.csv")
    coords = (cams.rename(columns={"monitoring_location_id": "site"})
              .drop_duplicates("site")[["site", "lat", "lng"]])
    d = make_splits(m, coords)
    # sanity checks
    assert d.groupby("site")["split"].nunique().max() == 1, "gage in both dev and test"
    assert d.groupby("group")["split"].nunique().max() == 1, "group in both dev and test"
    dev = d[d.split == "dev"]
    assert dev.groupby("group")["fold"].nunique().max() == 1, "group in two dev folds"
    original = set(pd.read_csv(ORIGINAL_TEST)["site"])
    assert set(d[d.split == "test"].site) <= original, "test contains a gage that a model has scored"
    xy = coords.set_index("site")
    tg, dg = sorted(set(d[d.split == "test"].site)), sorted(set(dev.site))
    mind = min(haversine_km(xy.loc[a, "lat"], xy.loc[a, "lng"], xy.loc[dg, "lat"].to_numpy(),
                            xy.loc[dg, "lng"].to_numpy()).min() for a in tg)
    print(f"Closest test-dev gage distance: {mind:.1f} km (must exceed {GROUP_KM} km)")
    assert mind > GROUP_KM, "a test gage is within GROUP_KM of a dev gage"
    print("\nImages by split/fold and label:")
    print(pd.crosstab([d.split, d.fold], d.label, margins=True).to_string())
    print("\nGages:", d.groupby("split").site.nunique().to_dict(), " groups:", d.groupby("split").group.nunique().to_dict())
    print("Month-matched eval images:", d[d.mm_eval].groupby("split").size().to_dict())
    cols = ["image_key", "field_visit_id", "site", "group", "camera", "state", "winter", "month", "season",
            "visit_time_utc", "label", "gap_min", "high_conf", "split", "fold", "mm_eval"]
    d[cols].to_csv(PROCESSED / "splits.csv", index=False)
    out = ROOT / "results" / "splits.csv"
    if out.exists() and "--overwrite" not in sys.argv:
        old = pd.read_csv(out)
        new = pd.read_csv(PROCESSED / "splits.csv")
        if not old.equals(new):                    # the frozen split would change: stop, don't overwrite
            (ROOT / "results" / "splits_NEW.csv").write_bytes((PROCESSED / "splits.csv").read_bytes())
            sys.exit("results/splits.csv would CHANGE (new or different images). Wrote results/splits_NEW.csv "
                     "instead. The Phase 3 test was scored on the old file; only replace it on purpose "
                     "(--overwrite) and record why.")
        print("results/splits.csv unchanged")
        return 0
    d[cols].to_csv(out, index=False)
    print(f"-> {PROCESSED / 'splits.csv'} and results/splits.csv (seed {SEED})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
