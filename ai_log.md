# AI use log (for ISEF Form 2A)

Tool: Claude (Anthropic), Claude Code desktop app. Used as a cited resource for explaining concepts, feedback, and writing code and setup files.
Not used to write: the research plan, abstract, poster text, conclusions or citations (ISEF Rules 2026–27, p.3).

Every AI-written code section in the project carries a comment like
`# AI-assisted (Claude), YYYY-MM-DD, see ai_log.md`.

The full first prompt for this project is saved in `START_PROMPT.md`.

## Earlier AI help (before this log)

- Before 2026-11-16: an AI-run feasibility pilot paired 17 USGS field visits with webcam photos (about 13/17 labels matched). An AI research report became `docs/plan.md`. The pilot's data is not used in the project; I will redo the pilot myself.

## Entries

| Date | What I asked | What the AI did / wrote | Files |
|---|---|---|---|
| 2026-11-16 | Read docs/plan.md and the folder, then summarize Phase 0 and the first step for today | Summarized the plan and listed the first tasks (email the SRC chair, confirm an adult sponsor, request an API key). No files changed. | — |
| 2026-11-16 | "Yes, set up" (set up the folders, git, venv, notebook and AI log) | Created the folder layout; wrote `.gitignore`, `.env.example`, `data/README.md`, a blank-template `notebook.md` and this log | `.gitignore`, `.env.example`, `data/README.md`, `notebook.md`, `ai_log.md`, empty folders |
| 2026-11-16 | "Why not Python 3.14 or newer ones?" | Explained: ML libraries ship precompiled builds per Python version, and those lag behind new releases. The local venv should match Colab's Python version. Suggested checking Colab with `!python --version`. | — |
| 2026-11-16 | "Is it still running?" | Said nothing was running and listed the two items waiting on me (Colab's Python version, git name/email) | — |
| 2026-11-16 | Asked whether the start prompt had been fully carried out | Checked progress against the prompt (below) and added these log rows | `ai_log.md` |
| 2026-11-16 | Asked for a to-do list to build my next prompt from | Listed the remaining tasks by who does them | — |
| 2026-11-16 | Shared my API key email; asked whether the key costs money | Said the key is free (api.data.gov does no billing; going over the limit gives HTTP 429). Told me to store the key myself with setx or .env and not paste it into chat. | — |
| 2026-11-16 | "Only add necessary files and run PowerShell as needed. Don't delete anything." (This project isn't entered in ISEF yet, so I skipped the paperwork step for now.) | Installed Python 3.12.10 next to 3.14 (`py install 3.12-64`); created `.venv`; installed 9 data packages; wrote `requirements.txt` and saved exact versions to `requirements-lock.txt`; wrote `src/check_api_key.py` and tested it with a fake key and with no key (no internet use) | `requirements.txt`, `requirements-lock.txt`, `src/check_api_key.py`, `.venv/` |
| 2026-11-16 | Gave my git name and email for this repo | Set the repo-local git user.name/user.email; checked the staged files had no key-like strings; made the first commit | `.git/` |
| 2026-11-16 | **Arrangement change.** "Take over my computer and run it; resolve difficulties yourself; only add files and draw information, don't delete anything." This project isn't entered in ISEF yet. | From here on Claude also runs the data-collection scripts (Phase 1), not only writes them. If the project is entered in ISEF later, this must be disclosed on Form 2A. | — |
| 2026-11-16 | "Go through the double refinement process… make sure stages 0 and 1 are done… use the deep-research skill… optimize this prompt using /instant-prompt"; later: "handle the data yourself, assigning labels, request it, research it" | Did Phase 1 end to end. Wrote and ran: `http_cache.py` (cached, rate-limited requests), `fetch_field_measurements.py` (75,569 records), `fetch_cameras.py` (508 cold-region cameras), `fetch_site_records.py` (14,698 records at camera gages, full vocabulary), `build_visits.py` (dedup, conflict and midnight checks, G1a count), `pair_images.py` (S3 nearest-photo pairing, pilot MN 2024-25 then all), `make_contact_sheet.py` + `compare_check.py` (blind label check), `qc_images.py` (quality metrics + 45-px overlay crop). Ran deep research on the API details (report in `reports/`). **The G1b visual label check was done by Claude, blind, not by Connor.** | `src/*.py`, `data/` (git-ignored), `research_notes/`, `reports/USGS river ice API details.md`, `data/processed/g1b_check/verdicts_claude.csv` |
| 2026-11-16 | (continuation of the request above: double refinement) | Refinement pass 2: an independent AI reviewer read the code against plan.md and reported 14 findings. Claude fixed: Retry-After date parsing, images cached twice, exact host match, duplicate API records, time-zone offsets, long-span visits, the midnight check warning, the newestImageDT filter, a crash when nothing pairs, sheet/key mismatch, the high_conf and month columns, and the v0 fallback. Redid the G1b check on cropped tiles (89%). Checked the overlay crop on all 324 cameras; the crop is now 100 px (+120 px for 2 AK cameras). Wrote `check_overlay_crop.py`. Ran the full pairing and QC. The season-shortcut decision is left to Connor. | `src/*.py`, `notebook.md` |
| 2026-11-16 | "I'm not sure what's optimal. Surely around 1/2 and 1/2 right? Do some deep research with /deep-research" | Ran deep research (three research tracks plus a report writer) on the season confound and class balance. Computed month × label × gage counts and a month-only baseline from the manifest. The report gives options and trade-offs; the decision is Connor's. | `reports/Season confound and class balance.md`, `research_notes/Season confound and class balance/` |
| 2026-11-16 | "You should do the optimal method of your choice" | Chose the design (all data + class weights + month-only baseline + per-month + month-matched eval subset; locked test gages) and recorded it in notebook.md as Claude's choice. Wrote and ran `make_splits.py`, `eval_utils.py` (tested on tiny made-up data) and `baselines.py`. | `src/make_splits.py`, `src/eval_utils.py`, `src/baselines.py`, `results/splits.csv`, `results/baselines_dev.csv`, `results/oof_baselines.csv` |
| 2026-11-16 | Asked Claude to set up the API key fully | Created `.env` from the template and opened it; I pasted the key myself. Claude ran `check_api_key.py --ping`: the v1 landing page returned HTTP 200, X-RateLimit-Limit 4000/hour with the key | `.env` (git-ignored, not committed) |
