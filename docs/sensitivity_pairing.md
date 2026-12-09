# Sensitivity: photo-to-visit time gap (descriptive)

<!-- AI-assisted (Claude), 2026-12-08, see ai_log.md. From the research-grade re-audit (the ≤ 30-minute pairing check).
Source: results/error_analysis_predictions.csv (gap_min = photo time minus visit time, minutes). -->

Photos are paired 20–80 minutes from the crew visit (median gap 34 min). v1's balanced accuracy by gap:

| Set | Gap ≤ 30 min | Gap > 30 min |
|---|---|---|
| Dev (out-of-fold) | 0.911 (n 279, 49 ice) | 0.902 (n 1,071, 237 ice) |
| Held-out (locked test + winter 2022-23; descriptive, no model chosen) | 0.884 (n 103, 12 ice) | 0.938 (n 362, 87 ice) |

No consistent direction: closer pairing is slightly better on dev and worse on held-out, where the close group has
only 12 ice photos. The pairing window does not explain the results; no change is made.
