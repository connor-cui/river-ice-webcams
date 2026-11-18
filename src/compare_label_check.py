# AI-assisted (Claude), 2026-11-18, see ai_log.md
"""Compare Connor's blind label check (checks/label_check_connor.csv) with the USGS labels and with Claude's verdicts.

  python compare_label_check.py checks/label_check_connor.csv  -> results/label_check_summary.csv (+ printed tables)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "checks" / "label_check_connor.csv"
    c = pd.read_csv(path)
    k = pd.read_csv(ROOT / "checks" / "label_check_key.csv")
    d = k.merge(c, on="photo")
    d = d[d.verdict.isin(["I", "O", "P", "U"])]
    print(f"{len(d)} of {len(k)} photos answered")
    print("\nConnor vs USGS label:\n", pd.crosstab([d.group, d.label], d.verdict))
    print("\nConnor vs Claude:\n", pd.crosstab(d.ai_verdict, d.verdict))
    clear = d[d.verdict.isin(["I", "O"])]
    usgs_ok = ((clear.label == "ice") & (clear.verdict == "I")) | ((clear.label == "open") & (clear.verdict == "O"))
    ai_ok = clear.ai_verdict == clear.verdict
    rows = [{"group": g, "clear_answers": len(s), "connor_agrees_with_usgs": round(float(u.mean()), 3),
             "connor_agrees_with_claude": round(float(a.mean()), 3)}
            for g, s, u, a in [(g, s, usgs_ok[s.index], ai_ok[s.index]) for g, s in clear.groupby("group")]]
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "label_check_summary.csv", index=False)
    print("\n", out.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
