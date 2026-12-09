# Research-grade re-audit: which requirements are still unmet (as of 2026-12-08)

Scope: re-check every gap and to-do step in `reports/Research grade gap analysis.md` (hereafter "the gap analysis",
written about 2026-12-07) against the project as it stands on branch `methods-base` (last commit 38c0c88, "RIce-Net
doc wording; AI log entry"), then check the venue rules for the realistic targets. Project facts cite file paths
(relative to `D:/Connor's_Drive/ml-final project/`); venue rules cite links. No project file was edited.

Venue shorthand used in the table: **CCAI** = Climate Change AI workshop Papers track (4 pages); **EDS** = Cambridge
*Environmental Data Science* (application paper); **AIES** = AMS *Artificial Intelligence for the Earth Systems*;
**Data** = a data paper in ESSD / *Scientific Data* / EDS Data papers. "Reviewer" means no venue rule names it, but a
reviewer is likely to ask (judgement, not a rule). "Nice" = nice to have.

## Q1. Which earlier gaps are now closed?

### Takeaway
Seven of the gap analysis's fourteen gaps moved since it was written: the looks ledger, the no-more-locked-test-looks
rule, pinned backbone and compute table, draft datasheet and model card, the five cheap baselines (kNN, MLP, USGS
qualifier, image statistics, weather/calendar), both RIce-Net directions (R1, R3), and the corrections of the
"best accuracy" and "kNN/MLP tried" overclaims. All of this is Claude-only work on dev data or documentation. None of
the gaps that need Connor (human labels, AI-use statement, climate paragraph, public release) has moved, except 25
of Connor's own labels on the noise-audit page.

### Cited Findings
- **Looks ledger (gap 2, step 5): done.** It lists every held-out use from look 0 (rejected first draw) through look
  10 (RIce-Net on the locked test, 2026-12-08) and states that only looks 1, 2 and 4 are confirmatory and that no
  image model was selected on held-out data — `docs/test_looks_ledger.md`. Minor: row 10 is listed above row 9.
- **No further locked-test selection (gap 2): done.** Amendment 3 (2026-12-07) withdraws the method round's planned
  held-out scoring; method-round results are dev-only exploratory, with confirmation moved to 2026-27 with at most
  two candidates and Holm correction — `docs/methods_plan.md` (Amendment 3).
- **Pinned DINOv2 and compute table (gaps 5 and 12, step 12): done (except the asset-licence list).** SHA-256 of
  the ViT-S/14 and ViT-B/14 weights and of the 157 hub `.py` files; a cosine ≥ 0.999 re-embedding check stops a run
  if the backbone changes; a compute table per job, with the note that failed or repeated runs about doubled
  method-round CPU time — `docs/reproducibility.md`. Licences of reused assets (DINOv2, SigLIP, SegFormer/ADE20K,
  Iowa Environmental Mesonet, RIce-Net) are **not** listed there — same file.
- **Datasheet (gap 10): drafted, with TO DOs.** Follows Gebru et al.; composition, splits, label noise, uses,
  maintenance are filled; TO DOs remain for the human audit, the field-note redistribution terms and the Zenodo
  release — `docs/datasheet.md`.
- **Model card (gap 11): drafted.** Follows Mitchell et al.; locked test 0.941 [0.901, 0.975], 2022-23 0.916,
  review-flag numbers, between-river variation, limitations, ledger reference — `docs/model_card_v1.md`.
- **Missing baselines (gap "six baselines", step 8): mostly done, dev only.** Frozen first in Amendment 4
  (`docs/methods_plan.md`), run 2026-12-07 (`results/methods_baselines_dev.csv`; commit 0fd13da): kNN 0.881 (ΔBA
  −0.024 [−0.047, −0.009]); MLP 0.904 (−0.001 [−0.008, +0.012], ties v1); image statistics 0.657; weather and
  calendar (month, latitude, net AFDD) 0.813; USGS daily qualifier on visit day 0.928 on 92% of dev photos, reported
  as a leaky reference — `docs/methods_diagnosis.md` (Baselines section).
- **RIce-Net comparison (step 10): done for R1 and R3; R2 deferred.** Frozen before files were opened (Amendment 5);
  pickle globals listed before loading, loaded with `weights_only=True`. R1 (released model on our full frames, no
  river outlines): BA 0.527 dev, 0.552 locked test, calls ice on ~90%. R3 (frozen v1 on their 1,942 labelled photos):
  BA 0.891, AUROC 0.980, specificity 0.998; misses are freeze-up partial ice (label-definition difference); result
  unchanged with their camera held out — `docs/rice_net_comparison.md`, `results/rice_net_r1.csv`,
  `results/rice_net_r3.csv`, `results/rice_net_summary.txt`.
- **Corrected overclaims (gap 4, part of step 6): done.** M4-a is now "highest BA point estimate (not shown better)";
  the photo-level McNemar caveat is stated and only the gage-bootstrap CI is used for claims; the kNN/MLP "tried"
  claim is withdrawn — `docs/methods_diagnosis.md` (Findings and Corrections). Refinement 2 (calibrated M4-a, ΔBA
  +0.011 [−0.002, +0.039]) is labelled post-hoc and does not meet the "better" rule — same file;
  `results/methods_acan_refine2.csv` on branch `method/acan` has a `post_hoc` column set to True.
- **Two 2026-27 candidates named (step 18, partly):** M4-a calibrated and M2-f — `docs/methods_diagnosis.md`
  (Refinement 2).
- **Human labels: started, about 8%.** `DO_THIS/noise_audit_connor_edge.csv` (git-ignored, dated 2026-12-02) holds
  Connor's labels for tiles 1–25 of the 311-photo audit (O 10, P 6, U 5, I 4). No `*_connor.csv` exists in
  `checks/`. Claude's own blind labels (117 certain + 10 at ≥85%) are kept in separate `checks/noise_audit_claude*.csv`
  files and are not counted as human labels — `ai_log.md` (2026-12-02 entries).
- Descriptive only (computed for this audit, not a result; tiles 1–25 are the first page positions, not a random
  sample): Connor matches Claude's 311-photo audit labels on 18 of 25 tiles and Claude's earlier verdicts on 12 of the
  14 tiles that have one — computed from `DO_THIS/noise_audit_connor_edge.csv`, `checks/noise_audit_claude_all.csv`,
  `checks/noise_audit_key.csv`.

### Inferences
- The closed items are the ones the gap analysis marked "AI can draft / AI-assisted". Every remaining claim-level gap
  (gaps 1 and 3) needs Connor, so further Claude-only work has falling returns until he acts.
- The qualifier baseline (0.928, above every image model against crew labels) is now the paper's sharpest reviewer
  question; the framing in `docs/methods_diagnosis.md` (real-time, visible-ice, crew-independent) is the right
  answer and should go into the paper's introduction, not only the baselines table.

### Gaps
- I did not re-run any script; status is from committed files and result CSVs.

## Q2. Which gaps remain? (item-by-item table)

### Takeaway
The blockers are unchanged in kind: human blind labels with agreement statistics, a paper-level AI-use and
accountability statement, a climate-impact pathway, and (for journals and data papers) a public release with a DOI
and confirmed USGS redistribution terms. These all need Connor. The Claude-only leftovers are small: per-seed ACAN
spread, ≤30-min pairing sensitivity check, colour/whiteness heuristic, asset-licence list, REFORMS sheet, consistency
fixes, and drafting the 2026-27 candidate amendment for Connor to sign. GPU items (ResNet-50 retrain of RIce-Net's
recipe, ConvNeXt/EfficientNet LP-FT, zero-shot SigLIP) need Connor to run a Colab notebook.

### Cited Findings

#### Master table

| # | Gap (gap-analysis rank / step) | Status now | Evidence file | Required for | Who |
|---|---|---|---|---|---|
| 1 | Human blind labels on the 311-photo audit (gap 1; step 2) | **Partly** (25/311 by Connor; label check 80 and error review 38: none) | `DO_THIS/noise_audit_connor_edge.csv`; no `checks/*_connor.csv` | Data (technical validation of the AI-verdict layer); EDS/AIES reviewer; CCAI only if photo-truth numbers are claimed | **Connor** (labels); Claude builds pages and analysis |
| 2 | Written labelling instructions + adjudication rule (step 1) | **Missing** as a document (one-line I/O/P/U guide only) | `DO_THIS/START HERE.txt` | Data; EDS/AIES reviewer | Claude drafts; **Connor** owns and applies |
| 3 | Second human rater on 50–100 overlap photos (step 3) | **Missing** | none | Data; journal reviewer; nice for CCAI | **Connor** asks a teacher/mentor |
| 4 | Agreement: κ, Gwet AC1/PABAK, positive/negative agreement, human–human and human–Claude; re-derive α, β, ceiling, photo-scored BA (step 4) | **Missing** (code for PABAK exists for model diagnostics) | `docs/methods_diagnosis.md`; commit 09e8bfc | Same as row 1 | Claude can compute; the gap analysis and ISEF note say **Connor** should run/own it |
| 5 | Looks ledger; no further locked-test selection (gap 2; step 5) | **Done** | `docs/test_looks_ledger.md`; `docs/methods_plan.md` Amdt 3 | All (reviewer) | — |
| 6 | Full comparison table, every variant, confirmatory vs exploratory, run counts (gap 4; step 6) | **Partly** (diagnosis table + baselines; no single all-variants table with comparison count) | `docs/methods_diagnosis.md`; `results/methods_diagnostics.csv` | EDS/AIES reviewer; nice for CCAI (4 pages) | Claude |
| 7 | Remove photo-level McNemar from claims; M4-a "best" label (gap 4) | **Done** in diagnosis; one photo-level exact McNemar (p = 0.06, 5 discordant photos) still quoted in results summary | `docs/methods_diagnosis.md`; `docs/results_summary.md` line 45 | Reviewer | Claude |
| 8 | ACAN per-seed spread (gap 9) | **Missing**: 5 seeds are averaged inside the model; result CSVs have no per-seed rows | branch `method/acan`: `src/method_acan.py` lines 28, 145; `results/methods_acan_*.csv` | Only if ACAN is reported; nice otherwise (v1 is a deterministic logistic regression) | Claude (CPU, ~1–2 h per variant per `docs/reproducibility.md`) |
| 9 | LP-FT per-seed spread | **Done** (3 seeds reported) | `results/phase3_test_lpft_seeds.csv`; `docs/limitations_draft.md` | — | — |
| 10 | Protocol amendment before new baselines (step 7) | **Done** (Amdts 4, 5) | `docs/methods_plan.md` | Reviewer | — |
| 11 | kNN / MLP / image-stat / weather-calendar / qualifier baselines (step 8) | **Done** (dev) | `results/methods_baselines_dev.csv`; `docs/methods_diagnosis.md` | Reviewer | — |
| 12 | Colour/whiteness heuristic in a fixed water band (step 8) | **Missing** (B4 uses whole-image grey stats, not a water-band whiteness score) | `docs/methods_plan.md` Amdt 4 (B4 definition) | Nice | Claude (needs an amendment first) |
| 13 | DOY + latitude + AFDD logistic (step 8) | **Done in substance** as B5 (month one-hot instead of DOY) | `docs/methods_plan.md` Amdt 4; `results/methods_baselines_dev.csv` | Nice | — |
| 14 | Zero-shot SigLIP (step 9) | **Missing** (protocol frozen 2026-11-30; waits on Colab text vectors, DO_THIS Job 2 not done) | `docs/depth_protocol.md` §F; `DO_THIS/START HERE.txt` | Nice / reviewer ("what does supervision buy?") | **Connor** runs the ~10-min Colab job; Claude scores. Scoring the locked test would be look 11 in the ledger |
| 15 | Modern fine-tuned CNN (ConvNeXt-T / EfficientNet-B0 LP-FT) (step 9) | **Missing** | `docs/plan.md` lines 169–170 (planned, not run) | Nice | **Connor** runs Colab (GPU); Claude writes the notebook and amendment |
| 16 | RIce-Net released model on our photos (R1) and v1 on their photos (R3) (step 10) | **Done** (unmasked only; outline handicap disclosed) | `docs/rice_net_comparison.md`; `results/rice_net_*` | EDS/AIES reviewer (closest prior work); helps CCAI "what gap the method fills" | — |
| 17 | RIce-Net masked arm (per-camera river outlines drawn blind) | **Missing** (deliberately skipped; disclosed) | `docs/methods_plan.md` Amdt 5 (R1) | Nice | **Connor** draws 40–60 outlines |
| 18 | ResNet-50 retrain of RIce-Net's recipe on our folds (R2) | **Missing** (deferred: GPU) | `docs/methods_plan.md` Amdt 5 (R2); `docs/rice_net_comparison.md` | Nice; a journal reviewer may ask | **Connor** runs Colab; Claude writes notebook |
| 19 | Per-camera/per-month breakdowns, review-workload analysis (step 11) | **Done** (depth round) | `docs/model_card_v1.md`; `docs/depth_results.md`; `results/phase3_test_per_site.csv`, `results/phase3_test_per_month.csv` | Reviewer | — |
| 20 | ≤30-min pairing ("high-confidence") sensitivity check (step 11) | **Missing** (column defined, no reported re-score found) | `docs/plan.md`; grep of `docs/results_summary.md`, `docs/depth_results.md` finds none | Nice | Claude |
| 21 | Scope / external-validity paragraph (gap 8) | **Partly** (facts listed; not written as a bounded target population) | `docs/limitations_draft.md` items 4, 21; `docs/model_card_v1.md` | All (reviewer) | Claude drafts facts; **Connor** writes text (school-work rule) |
| 22 | Pinned DINOv2, compute table (gaps 5, 12; step 12) | **Done** | `docs/reproducibility.md` | Nice for CCAI; reviewer for journals | — |
| 23 | Licences of reused assets listed (gap 14; step 12) | **Missing** | `docs/reproducibility.md` (none listed) | EDS/Data (data/code availability); nice for CCAI | Claude |
| 24 | Datasheet (gap 10; step 13) | **Partly** (draft with TO DOs) | `docs/datasheet.md` | Data (core); nice elsewhere | Claude finishes; **Connor** reviews; USGS answers needed |
| 25 | Model card (gap 11; step 13) | **Done (draft)**; needs Connor review | `docs/model_card_v1.md` | Nice | **Connor** reviews |
| 26 | REFORMS checklist / model info sheet (gap 13; step 13) | **Missing** | none | Nice (no target venue requires it) | Claude drafts |
| 27 | Croissant metadata | **Missing** | none | **Not needed** (NeurIPS Datasets track only) | — |
| 28 | NIMS image licence + field-note redistribution terms confirmed with USGS (step 14) | **Missing** | `docs/datasheet.md` (TO DO) | Data and EDS (data availability) | **Connor** sends the email |
| 29 | Climate-impact pathway + 120-word impact statement (gap 7; step 15) | **Missing** (no "climate" in README or results summary) | grep of `README.md`, `docs/results_summary.md` | **CCAI (required)**; **EDS (required, 120 words)**; AIES optional 120-word significance statement | **Connor** writes (coached) |
| 30 | AI-use declaration + author contribution statement (gap 3; step 16) | **Missing** at paper level (logs exist) | `ai_log.md`; `docs/isef_compliance_check.md`; `docs/limitations_draft.md` item 17 | **CCAI** (NeurIPS LLM policy), **EDS**, **AIES**, **Data** (all require disclosure) | **Connor** writes and signs |
| 31 | Repo public with licence (gap 5; step 17) | **Missing** (GitHub repo PRIVATE, no licence file) | `gh repo view` → visibility PRIVATE, licenseInfo null; no `LICENSE` in root | AIES (availability statement); SciData (code availability statement); EDS encouraged; CCAI nice | **Connor** gives explicit OK |
| 32 | Data snapshot on Zenodo with DOI (gap 6; step 17) | **Missing** | `docs/reproducibility.md` ("still to do"); `docs/datasheet.md` | **EDS (DOI or permanent link)**, **ESSD/SciData (deposit at submission)**; CCAI not required | **Connor** gives explicit OK; Claude prepares manifest |
| 33 | 2026-27 amendment adding the two method-round candidates (step 18) | **Partly** (candidates named; not yet written into the 2026-27 protocol, whose last amendment is 4, 2026-11-19) | `docs/methods_diagnosis.md`; `docs/winter_2026_27_protocol.md` | Needed only if method-round results are claimed as confirmed | Claude drafts; **Connor** signs before any 2026-27 data is pulled |
| 34 | 2026-27 confirmation scored once (step 19) | **Missing** (cannot run before 31 May 2027) | `docs/winter_2026_27_protocol.md` | Nice for CCAI (in-progress work allowed); strong for EDS/AIES; irrelevant to a data descriptor | **Connor** runs (ISEF note) |
| 35 | ACAN attention-map targeted check judged blind by Connor | **Missing** (reported descriptively until then) | `docs/methods_plan.md` Amdt 1 | Only if ACAN is reported | **Connor** |

#### Venue rules behind the "Required for" column
- **CCAI Papers track:** submissions "should describe projects relevant to climate change that involve machine
  learning"; must "provide experimental or theoretical validation" and specify "what gap the method fills"; authors
  "should clearly illustrate a pathway to climate impact"; "All submissions must explain why the proposed work has
  (or could have) positive impacts regarding climate change"; algorithms need not be novel if the setting is novel;
  four pages, references excluded, appendices read at reviewers' discretion; no code requirement stated; datasets
  "should be properly documented with regards to their provenance and contents" — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025).
- CCAI 2026 edition: OpenReview, double-blind, full submission deadline 29 Aug 2026 (passed); workshop in Sydney
  11 Dec 2026; work "published in conferences on machine learning or related fields is likely not eligible" —
  [CCAI NeurIPS 2026](https://www.climatechange.ai/events/neurips2026). I found no CCAI call for ICLR 2027 —
  [search: ICLR 2027 call for workshops](https://iclr.cc/Conferences/2027/CallForWorkshops).
- CCAI is non-archival ("does not publish proceedings, and submissions are non-archival"; "does not preclude future
  publication") and, in 2025, required adherence to the NeurIPS LLM policy plus "no CCAI website materials, including
  its calls for papers, should be shared with LLMs in whole or in part during the paper-writing" — search-result
  snippet of [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025); **conflict:** my direct fetch of the
  same page did not return this text, so the exact current wording must be read by Connor on the 2027 call.
- **EDS:** article types include application, methods, data, survey and position papers; abstract ≤ 250 words;
  a 120-word impact statement under the abstract is required; a Data Availability Statement with a "DOI or other
  permanent link" is required; AI use to generate text/images or analyse data must be declared (tool, version, dates,
  access, how used, prompts where needed; data-analysis use goes in Methods); AI cannot be an author; CRediT
  contributions, funding statement (or "This work received no specific grant…") and competing-interests statement
  ("The author(s) declare none") are required, and without the latter the submission "will not proceed to peer
  review"; preprints are not prior publication; Open Practice Badges reward open data and materials —
  [EDS preparing your materials](https://www.cambridge.org/core/journals/environmental-data-science/information/author-instructions/preparing-your-materials).
- EDS Data papers describe "important and reusable environmental data sets that are publicly accessible" with "a
  short narrative and accompanying metadata" — [EDS Data papers](https://www.cambridge.org/core/journals/environmental-data-science/data-papers).
- **AIES (AMS):** AMS journals require a data and software availability statement ("as open as possible, as closed
  as necessary"); an optional ≤120-word significance statement for lay readers; AI tools cannot be authors; authors
  are "fully responsible" for AI-produced content; substantive AI use in writing, images, or data collection and
  analysis must be disclosed in the data/methods sections, naming the tool — third-party summary
  [Enago: AMS AI guidelines](https://www.enago.jp/responsible-ai-movement/publisher-ai-guidelines/ams-ai-guidelines)
  and [AMS presentation, National Academies](https://www.nationalacademies.org/event/docs/DE87599178315A14ECC03E4FFBCD1A6C95D8BE71A025?noSaveAs=1)
  as returned by search; the ametsoc.org pages returned HTTP 403 to automated fetch, so these are **not verified
  against the primary AMS page**. (Note: `ams.org` is the American *Mathematical* Society, not the source to cite.)
- **ESSD:** all data must have "either a functional digital object identifier (DOI) or some form of preliminary
  access" at submission, and a functional DOI at publication; archived in a reliable repository, free access without
  registration; licence "should" be non-restrictive (CC0 / CC BY); anonymous reviewer access must be certified —
  [ESSD data policy](https://www.earth-system-science-data.net/policies/data_policy.html).
- **Scientific Data:** "Relevant datasets must be deposited in an appropriate public repository prior to Data
  Descriptor submission"; Technical Validation should present only analyses that support the data's technical
  quality, not hypothesis tests or exploratory analyses; a code availability statement is required where custom code
  was used — [Scientific Data Guide to Authors](https://www.nature.com/sdata/for-authors) and
  [Data Descriptor template](https://media.nature.com/original/nature-cms/uploads/ckeditor/attachments/1175/SciData-Data_Descriptor-document_template_v3.docx)
  (via search snippets; nature.com redirected the policy page to a login, so wording is unverified on the live page).
- **REFORMS:** 8 modules, 32 items; journals "can" require it and it "can be included as part of the supplementary
  materials" — [REFORMS](https://reforms.cs.princeton.edu/). None of the four target venues' pages above mention it.

### Inferences
- For a CCAI submission the hard requirements are only rows 29 (climate pathway) and 30 (AI-use disclosure per the
  NeurIPS LLM policy), plus anonymisation (see Q3). Rows 1–4 become required for CCAI only if the paper keeps the
  photo-truth numbers (0.975/0.989, the 12.7% wrong-label rate, the ceiling). A CCAI paper that claims only
  crew-label results (v1 0.941 vs month 0.768 / FDD 0.626, RIce-Net R1/R3, the review flag) and presents the AI
  verdicts as an unvalidated pre-screen avoids that dependency. This is a scoping choice for Connor, not a rule.
- For a data paper, rows 1–4, 24, 28 and 32 are the core of the submission: the release is the paper, and the
  AI-verdict column is a data layer whose quality must be shown (Scientific Data's Technical Validation).
- Because the next realistic CCAI call is likely after 31 May 2027 (no ICLR 2027 call found; the NeurIPS deadline
  was late August in 2026), the 2026-27 confirmation could fit into a CCAI submission. That timing is an inference.

### Gaps
- AIES rules come from secondary summaries (primary pages blocked). AIES open-access status and any article charge
  were not verified.
- The 2027 CCAI call (venue, deadline, LLM wording) is not yet published as far as I could find.
- EDS's research-transparency page (code availability details) was not re-fetched in this audit; the gap analysis
  cites it ([EDS research transparency](https://resolve.cambridge.org/core/journals/environmental-data-science/information/journal-policies/research-transparency)).

## Q3. Are any earlier items unnecessary, and what did the earlier list miss?

### Takeaway
Several earlier items are optional for the realistic venues: Croissant (NeurIPS Datasets track only), the REFORMS
sheet (no target venue requires it), the ResNet-50 retrain, ConvNeXt, zero-shot SigLIP, colour heuristic and masked
RIce-Net (no venue names baselines), ACAN seed spread (only if ACAN is reported), and the data DOI and public repo for
a CCAI-only submission. The earlier list missed: double-blind anonymisation, CCAI's own LLM rule about call
materials, EDS's funding / competing-interests / CRediT / abstract statements, the human-accountability problem
created by the AI having run most experiments, two small internal inconsistencies, and the ledger entry a zero-shot
run would add.

### Cited Findings
- **Croissant is not needed.** It is a NeurIPS Evaluations and Datasets track requirement (Croissant with
  Responsible-AI fields) — [NeurIPS 2026 hosting guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsHosting)
  (as cited in `reports/Research grade gap analysis.md`); none of the CCAI, EDS, ESSD or Scientific Data rule pages
  fetched above mention it.
- **REFORMS is optional:** journals "can" require it — [REFORMS](https://reforms.cs.princeton.edu/); not mentioned
  in [EDS](https://www.cambridge.org/core/journals/environmental-data-science/information/author-instructions/preparing-your-materials)
  or [CCAI](https://climatechange.ai/events/neurips2025) rules.
- **Code release is not a CCAI requirement** ("Details of methodology need not be revealed if they are proprietary,
  though transparency is highly encouraged") — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025).
- **Extra baselines are reviewer expectations, not rules:** the gap analysis itself says "no venue's reviewer form
  names required baselines" — `reports/Research grade gap analysis.md` (venue-fit paragraph).
- **2026-27 confirmation is not needed for CCAI** (track accepts "Work that is in progress, published, and/or
  deployed") — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025); and it is out of scope for a
  Scientific Data descriptor, whose Technical Validation excludes hypothesis tests —
  [Data Descriptor template](https://media.nature.com/original/nature-cms/uploads/ckeditor/attachments/1175/SciData-Data_Descriptor-document_template_v3.docx).

#### New or newly visible requirements
| New item | Status | Evidence | Required for | Who |
|---|---|---|---|---|
| Double-blind anonymisation: anonymised code link and PDF; the repo is `connor-cui/river-ice-webcams` and the datasheet names "Connor" | Missing | `git remote -v`; `docs/datasheet.md`; [CCAI 2026: double-blind via OpenReview](https://www.climatechange.ai/events/neurips2026) | CCAI | Claude prepares an anonymised copy; **Connor** approves any public link |
| CCAI LLM rule: no CCAI call materials shared with LLMs during writing (2025 wording; check 2027) | Unknown for 2027 | [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025) (search snippet; conflicting fetch) | CCAI | **Connor** reads the call himself and keeps Claude away from it if the rule stands |
| Funding statement, competing interests, CRediT, abstract ≤ 250 words | Missing | [EDS preparing your materials](https://www.cambridge.org/core/journals/environmental-data-science/information/author-instructions/preparing-your-materials) | EDS (competing-interests statement is a desk gate) | **Connor** |
| Human accountability: the AI ran data collection, experiments, labelling and analysis plans; all venues make the human author "fully responsible" and bar AI authorship | Open | `docs/isef_compliance_check.md` ("An AI did the experimentation, not Connor"); `ai_log.md`; [Enago: AMS AI guidelines](https://www.enago.jp/responsible-ai-movement/publisher-ai-guidelines/ams-ai-guidelines); [EDS](https://www.cambridge.org/core/journals/environmental-data-science/information/author-instructions/preparing-your-materials) | All | **Connor** must be able to explain and vouch for every method and number; the declaration must say what the AI did |
| AI-use disclosure detail for EDS: tool name and version, dates, access, prompts where needed | Missing | [EDS](https://www.cambridge.org/core/journals/environmental-data-science/information/author-instructions/preparing-your-materials); `ai_log.md` has prompts and dates (source material exists) | EDS; useful for all | Claude can compile facts from `ai_log.md`; **Connor** writes the statement |
| Inconsistent Wisconsin share: 58% (909 of 1,559, dev + locked test) vs 61% (1,115 of 1,815, all labelled) | Fix wording (state the denominator) | `docs/limitations_draft.md` lines 20–21; `docs/datasheet.md`; `docs/model_card_v1.md` | All (reviewer) | Claude |
| Zero-shot SigLIP protocol scores the locked test: running it adds look 11 and must be logged (it selects nothing) | Pending | `docs/depth_protocol.md` §F; `docs/test_looks_ledger.md` | Reviewer | Claude logs; **Connor** runs Colab |
| RIce-Net attribution: their photos (CC BY 4.0) were used in R3; paper must cite and attribute | Partly (doc cites DOI and licence) | `docs/rice_net_comparison.md` header | All | Claude / **Connor** in paper |
| ISEF route (if the work also goes to a fair): Form 2A AI declaration and prompt log; forms post-dated experimentation | Open (not a venue rule, but the same AI-use facts) | `docs/isef_compliance_check.md` | ISEF only | **Connor** and adult sponsor |

### Inferences
- The cheapest path to a credible CCAI paper is: Connor writes the climate-impact pathway and AI-use statement,
  scopes claims to crew-label results plus RIce-Net, and anonymises. Human labels then strengthen the paper but do
  not gate it. For EDS/AIES the human labels, data availability statement with a persistent link, and USGS terms
  become practical requirements. For a data paper, the human audit and the Zenodo release are the paper.
- The human-accountability item is the one most likely to be underestimated: venue rules allow heavy AI assistance if
  disclosed, but the author must own every decision. Connor walking through each frozen protocol and result and being
  able to defend it is a real task, not paperwork.
- Items that stay "nice to have" for every target (Croissant, REFORMS, ConvNeXt, colour heuristic, masked RIce-Net,
  ResNet-50 retrain) should not delay submission; the ResNet-50 retrain is the one a journal reviewer is most likely
  to request because RIce-Net is the closest prior work and R1 handicapped it (no outlines).

### Gaps
- No source confirmed age or affiliation rules for a high-school sole author at any of these venues; I found none
  stated on the pages fetched.
- I could not verify whether AIES charges an article fee or requires the 120-word significance statement (described
  as optional/encouraged in the secondary source).
- The USGS licence for the `usgs-nims-images` bucket and redistribution terms for field-visit notes remain
  unconfirmed (as in the gap analysis); only USGS can answer.
