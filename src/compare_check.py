# AI-assisted (Claude), 2026-11-16, see ai_log.md
"""Score a blind G1b check: compare visual verdicts with the USGS labels.

Verdicts are read from g1b_check/verdicts_<checker>.csv (columns idx, verdict, note)
and joined to g1b_key.csv. Agreement = verdict == label among pairs judged ice/open;
"unclear" pairs are reported separately (partial ice, fog, glare).
Usage: python compare_check.py --checker claude
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

CHECK_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "g1b_check"


def score(df):
    judged = df[df["verdict"].isin(["ice", "open"])]
    agree = (judged["verdict"] == judged["label"]).mean() if len(judged) else float("nan")
    return judged, agree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checker", default="claude")
    ap.add_argument("--dir", required=True,
                    help="folder under data/processed written by make_contact_sheet.py, e.g. "
                         "g1b_check_manifest_MN_2024-25_seed7")
    a = ap.parse_args()
    global CHECK_DIR
    CHECK_DIR = CHECK_DIR.parent / a.dir
    key = pd.read_csv(CHECK_DIR / "g1b_key.csv").drop(columns=["verdict", "note"])
    v = pd.read_csv(CHECK_DIR / f"verdicts_{a.checker}.csv")
    df = key.merge(v, on="idx", validate="one_to_one")

    judged, agree = score(df)
    print(f"Checker: {a.checker}   pairs: {len(df)}   judged ice/open: {len(judged)}   "
          f"unclear: {(df.verdict == 'unclear').sum()}")
    print(f"Agreement on judged pairs: {agree:.0%}  (G1b needs >= 75%)")
    strict = (df["verdict"] == df["label"]).mean()
    print(f"Strict agreement (unclear counted as disagree): {strict:.0%}")
    print("\nVerdict vs USGS label:")
    print(pd.crosstab(df["verdict"], df["label"], margins=True).to_string())
    bad = df[df["verdict"].isin(["ice", "open"]) & (df["verdict"] != df["label"])]
    if len(bad):
        print("\nDisagreements:")
        cols = [c for c in ["idx", "label", "verdict", "control_condition", "gap_min", "site",
                            "camera", "visit_time_utc", "note"] if c in bad.columns]
        print(bad[cols].to_string(index=False))
    df.to_csv(CHECK_DIR / f"scored_{a.checker}.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
