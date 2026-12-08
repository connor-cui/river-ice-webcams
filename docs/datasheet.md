# Datasheet: USGS river-ice webcam visits (draft)

<!-- AI-assisted (Claude), 2026-12-07, see ai_log.md. Draft following Gebru et al. (2021), "Datasheets for Datasets".
Facts from results/splits.csv, results/error_analysis_predictions.csv, docs/results_summary.md. Items marked TO DO
need Connor or USGS. -->

## Motivation
- **Purpose:** train and test models that tell river ice from open water in USGS camera photos, using labels USGS
  already records, and measure how often those labels disagree with the photo.
- **Created by:** Connor (high-school researcher), with AI assistance (Claude) logged in `ai_log.md`. No funding.

## Composition
- **Instances:** 1,815 labelled photos (one webcam frame matched to one USGS field visit), from 307 cameras at 290
  USGS sites (223 gage groups after merging sites within 10 km), 14 states (Wisconsin 1,115, Minnesota 316, New York
  85, Michigan 79, North Dakota 52, others fewer). Winters 2022-23 to 2025-26; daylight; November to April.
- **Labels:** binary, ice vs open water, from the USGS field-visit note ("Ice - Cover" → ice, "Clear" → open) for the
  visit the photo is matched to (photo 20–80 minutes from the visit, crew out of frame). 385 ice photos (21%).
- **Known label noise:** in Claude's blind photo verdicts, about 13% of ice labels on clear photos show open water and
  about 1.5% of open labels show ice. **Not yet checked by a person** (TO DO: Connor's blind audit, `DO_THIS/`).
- **Extra fields:** gage group, camera, state, winter, month, local hour, image statistics; Claude's photo verdict
  (I/O/P/U) for all held-out photos and 14% of development photos, marked as AI-made.
- **Unlabelled companion data:** 21,466 daily noon frames (October anchors for 724 camera-winters; every second day
  for 150 development camera-winters) and USGS daily discharge qualifiers for 266 gages (2022-10 to 2026-05).
- **Splits:** development 1,350 photos (5 site-grouped folds); locked test 209 photos at 39 gages never used in
  development and ≥ 10 km from any development gage; winter 2022-23 256 photos (mostly development gages); fresh
  visits 108 photos. Every past use of the held-out sets is listed in `docs/test_looks_ledger.md`.
- **Confidentiality:** none; public cameras of rivers. Crew members can appear in frames near visit times; matched
  photos were chosen with the crew out of frame.

## Collection
- Images: public USGS NIMS bucket (`usgs-nims-images`), listed and downloaded by `src/pair_images.py` and
  `src/unlab_frames.py`. Visits: USGS field-visit records (TO DO: confirm the public terms for redistributing the
  ice notes). Daily qualifiers: USGS OGC daily-values API.
- Quality control: crop rules per camera, darkness / blur / blank checks (`src/qc_images.py`).

## Uses
- **Suitable:** ice vs open-water classification at USGS camera gages in the northern US, daylight, November to
  April; studies of label noise and of temporal ice records.
- **Not suitable without new validation:** night or infrared frames, other countries or camera networks, partial-ice
  coverage estimates, discharge estimation.

## Distribution (TO DO)
- Release image keys, URLs and checksums plus a frozen copy of the labelled images, splits and labels on Zenodo
  with a DOI; labels and splits CC0, code MIT (reports/Research grade gap analysis.md). Confirm the NIMS bucket's
  licence with USGS before redistributing images.

## Maintenance
- New winters can be added each year; the 2026-27 winter is reserved as a fresh test until scored
  (`docs/winter_2026_27_protocol.md`).
