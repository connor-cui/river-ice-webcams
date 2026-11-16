# Lab notebook — River ice from USGS webcams (ISEF 2027)

Rules for this notebook:
- One dated entry per working session (YYYY-MM-DD), written by Connor in his own words.
- Record decisions, the reason behind them, and anything surprising. Never delete old entries; add a correction under a new date instead.
- Log every data download (what, from where, when). The first data entry must come after Forms 1, 1A and 1B are signed.

## Decisions log

| Date | Decision | Why | Changed later? |
|---|---|---|---|
| | | | |

## Gate status

| Gate | Pass condition (from my research plan) | Status | Date |
|---|---|---|---|
| G0 | Forms 1, 1A, 1B signed; SRC chair asked; API key works | key works; forms deferred (not for ISEF yet) | 2026-11-16 |
| G1a | Paired-visit count above my threshold | pass (473 ice visits at camera gages) | 2026-11-16 |
| G1b | ≥60% visits paired; ≥75% labels agree on ~50 pairs | pass (84% paired; 89% agree, AI-checked) | 2026-11-16 |
| G1 | ≥150 usable ice images + enough Nov–Apr open | pass (365 ice / 1,226 open after QC) | 2026-11-16 |
| G2 | Pipeline runs on Colab; beats majority class on site-grouped validation | not started | |
| G3 | Comparison table with CIs; locked test sites scored once | not started | |

---

## 2026-11-16

**Did today:**
- (Connor: write what you did, e.g. read docs/plan.md, emailed SRC chair, requested API key)

**Project setup (with Claude, logged in ai_log.md):** created folders, .gitignore, .env.example.

**AI-recorded facts and results (Claude ran Phase 1 at my request; see ai_log.md). Check these and add your own interpretation:**
- G0: API key works (v1 field-measurements HTTP 200, 4,000 requests/hour). Forms skipped for now because I said the project isn't entered in ISEF yet.
- Surprise: the NIMS camera API stays limited to 2,000/hour per connection even with the key, so image lookups go through S3 instead.
- Labels: 21,046 Nov–Apr visits (lat ≥42 + Alaska, winters 2023-24 to 2025-26). The full `control_condition` vocabulary has 16 values, including "Unspecifed" (USGS's own spelling). Every visit uses one condition (0 conflicts in 14,698 records at camera gages).
- G1a: 501 Ice-Cover and 1,717 Clear visits at 160 / 322 camera gages, after each camera's install date. PASS (floor ~150).
- G1b pilot (MN 2024-25): 136/160 visits paired with a photo within 60 min = 85% (≥60% needed). Blind visual check of 25 ice + 25 open (seed 2026, by Claude): 42/44 clear calls agree = 95%; 84% if the 6 "unclear" count as misses. PASS. Every "Clear" looked open; the problems were all on the ice side, which fits "control section ≠ camera view".
- Decision: overlay crop changed from ~25 px to 45 px (measured on 10 cameras; text reaches ~42 px).
- Finding: a low Laplacian variance mostly means smooth snow-covered ice, not blur, so the blur filter (100) removes ice frames preferentially; the threshold isn't raised. Fogged lenses aren't caught: a known limitation.

**Refinement pass 2 (independent AI review) and final Phase 1 numbers:**
- The first blind check showed the burned-in date on each tile, and month predicts the label, so it wasn't truly blind. Redone on cropped tiles (seed 7): 41/46 = 89% (82% strict). The drop from 95% suggests the date had inflated the first check. Caveat: Claude had seen some of these images before.
- New rules: drop visits whose readings span > 120 min (2,080 visits, −5% ice, −12% open); keep only visits between camera install and its newest image; drop the duplicate records the API returns (284).
- Decision: overlay crop is now **100 px** for all cameras (120 px for two Alaska cameras). Checking all 324 cameras found text down to ~90 px on 25 of them, and overlays change format over time.
- Full pairing: 1,870/2,230 visits = 84% paired (1,742 within 30 min). After QC: **365 ice, 1,226 open** (+176 shore, 12 anchor) at 133 / 267 gages in 14 states. QC fail rate: ice 5.9%, open 4.7%.
- **Open question for me: the season shortcut.** Ice is mostly Dec–Feb; open is mostly Nov, Mar, Apr. In Dec–Feb alone: 289 ice vs 330 open. Options: (a) Dec–Feb only, (b) match months between classes, (c) keep everything + a month-only baseline + results by month.
- Leakage notes for Phase 3: 157 gages have only open visits and 21 only ice, so splits must be grouped by site; a few same-day duplicate visits need de-duplication.

**Questions / to check:**
- When does "experimentation" begin for my project? (asked SRC chair on ____; answer: ____)

**Next:**
-
