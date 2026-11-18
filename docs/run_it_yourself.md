# Running the project yourself (for a clean restart)

<!-- AI-assisted (Claude), 2026-11-18, see ai_log.md -->

**Written by Claude for Connor.** This is a guide to the code, not a research plan. The choices below are listed so you
can make each one yourself in your Research Plan; the "AI-run study used" column only shows what the feasibility run
used. If you keep a value, give your own reason. Read `docs/isef_compliance_check.md` first.

## Order of work
1. **Forms first:** Forms 1, 1A, the Research Plan (your own words, including Data Analysis) and 1B, signed with real
   dates. Nothing below runs before that.
2. **Read each script before you run it.** It is AI-written code: cite it (each file is marked) and be ready to explain
   it to a judge. Run the unit tests to see what each core function is meant to do:
   `.venv\Scripts\python.exe -m unittest discover -s tests -v` (32 tests, about 10 s, synthetic data only).
3. **Run the pipeline yourself**, in the README's run order (steps 1-15, then the Phase 3 steps). Keep your own notebook
   entries: date, command, what you saw, and what you decided.
4. **Do the eye checks yourself:** crop checks (step 7), mask review (step 19), camera review, and any photo verdicts.
   Claude's verdicts (`results/photo_verdicts.csv`) are not your data.
5. **Interpret and write it yourself:** conclusions, abstract, poster, bibliography (sources you found and read).
6. **Form 2A:** list Claude and what it did, and attach the prompt log (the Claude Code session transcripts; remove
   personal details).

Note: the cache in `data/raw/cache/` holds what the AI-run study downloaded. For your own data collection, start from
an empty cache, or move it aside (don't delete it; the record needs it). Then every request is yours, and the data
reflects what USGS serves today.

## Choices built into the code
| Choice | AI-run study used | Where it is set |
|---|---|---|
| Which cameras | linked to a real gage, not hidden, latitude ≥ 42° or Alaska, created by 2026-04-30, photo since 2023-11-01, view shows the river (`NOT_RIVER` list) | `src/fetch_cameras.py`, `select()` |
| Which winters and regions | Nov-Apr, 2023-24 to 2025-26 | `src/fetch_field_measurements.py`, `WINTERS`, `REGIONS` |
| Label mapping | "Ice - Cover" = ice, "Clear" = open; shore and anchor ice kept separately, not used in the binary task | `src/build_visits.py`, `LABELS` |
| Longest visit kept | 120 min from first to last reading | `src/build_visits.py`, `MAX_SPAN_MIN` |
| Crew-free photo window | 45-80 min before the first reading, 20-80 min after the last; frames inside any visit's crew window dropped | `src/pair_images.py`, `CREW_BUFFER_*`, `MAX_OFFSET_MIN` |
| "High-confidence" subset | photo within 30 min | `src/pair_images.py`, `pair()` |
| Quality filter | mean grey < 40, Laplacian variance < 100, grey std < 15, file < 15 KB | `src/qc_images.py`, `TH` |
| Overlay crop | top 100 px, more for some cameras; bottom bar for some | `src/qc_images.py`, `CROP_PX`, `crop_px_for()`, `bottom_px_for()` |
| Gages that count as one site | within 10 km (chained) | `src/make_splits.py`, `GROUP_KM` |
| Held-out sites and folds | 5 site-grouped folds, stratified by label and season; random seed | `src/make_splits.py`, `SEED`, `create_lock()` |
| Freezing degree days | nearest valid weather station within 50 km; gaps ≤ 2 days filled; ≤ 5% missing; Nov-Mar complete | `src/fetch_weather.py`, `src/compute_fdd.py` |
| Image size | 224 × 448, ImageNet normalisation | `src/phase2_models.py`, `H`, `W` |
| Classifier | logistic regression, C from {0.001 ... 10} by inner 3-fold group CV, class-balanced weights | `src/lr_cv.py` |
| Decision threshold | 0.5 | everywhere the probabilities are scored |
| Main metric and CIs | balanced accuracy; bootstrap over site groups, 2,000 resamples, seed 1; Holm correction for the pre-stated comparisons | `src/eval_utils.py`, `src/score_test.py` |
| Models compared | month-only, FDD, ResNet-18 probe, LP-FT ResNet-18, DINOv2-S probe (later DINOv2-B) | `src/baselines.py`, `src/phase2_models.py`, notebooks |

## Things the tests document
- Grouped CV is leak-free: on synthetic data where only the site identity predicts the label, grouped CV scores about
  chance (0.60), but a random photo split scores far higher (> +0.3).
- A frame exactly 45 min before the first reading, or exactly 20 min after the last, is dropped, because it lies on the
  visit's own crew-window boundary.
- The bootstrap's fast method gives exactly the same result as resampling whole site groups.
