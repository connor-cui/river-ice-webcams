# Rigor checklist audit: what "research-grade" applied ML requires, and where the river-ice project stands

Scope note: external standards are cited with links. Project evidence is cited by file path inside
`D:/Connor's_Drive/ml-final project/` (read 2026-12-07; no project file was edited). Files on git branches are
cited as `branch:path`. "Met / partly met / missing" is my judgement against the cited standard.

## 1. What the published rigor checklists require, and how the project scores on each

### Takeaway
Four instruments cover nearly everything a strong applied-ML reviewer asks: REFORMS (32 items, 8 modules), the
NeurIPS paper checklist (16 questions), the Pineau ML reproducibility checklist, and the Kapoor & Narayanan leakage
taxonomy, plus datasheets and model cards for documentation. The project is unusually strong on leakage, splits,
baselines, uncertainty and pre-registration. It is weak on **ground-truth validation by humans**, **public
code/data release**, **formal documentation (datasheet, model card, filled checklist)** and **compute reporting**.

### Cited Findings
**The standards themselves**
- REFORMS was published in *Science Advances* 10(18), May 2024, article eadk3452 (DOI 10.1126/sciadv.adk3452), by 19 authors including Kapoor and Narayanan; it is a 32-question checklist over 8 modules with paired guidelines, meant for authors, referees and journals — [REFORMS site](https://reforms.cs.princeton.edu/); [PMC record](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361); [arXiv 2308.07832](https://arxiv.org/abs/2308.07832)
- REFORMS modules: study goals; computational reproducibility; data quality; data preprocessing; modeling; data leakage; metrics and uncertainty; generalizability — [REFORMS site](https://reforms.cs.princeton.edu/); [arXiv HTML](https://arxiv.org/html/2308.07832)
- REFORMS items (paraphrased from Table 2): 1a population the claim is about, 1b why that population, 1c why ML; 2a dataset link/DOI, 2b code link/DOI to exact version, 2c computing infrastructure, 2d README, 2e script reproducing all results; 3a data sources, collection times, **ground-truth annotation source and process**, 3b sampling frame, 3c dataset suits the task, 3d outcome definition and descriptives, 3e sample size and outcome frequencies, 3f missing data by class, 3g **evaluation data represents the target population**; 4a excluded samples, 4b corrupt samples, 4c all transformations raw→input; 5a all models trained, 5b model choice, 5c evaluation method/splits, 5d **how the reported model was selected**, 5e hyperparameter tuning, 5f appropriate baselines; 6a preprocessing on training data only, 6b dependencies/duplicates between train and test, 6c each feature legitimate; 7a metrics and why, 7b uncertainty estimates, 7c justification of statistical tests and their assumptions; 8a external validity evidence, 8b contexts where findings will not hold — [arXiv HTML](https://arxiv.org/html/2308.07832)
- REFORMS 5d warns that testing multiple models on the holdout and choosing the best "can result in an over-optimistic estimate of performance" — [arXiv HTML](https://arxiv.org/html/2308.07832)
- REFORMS notes that "the quality of reporting about ground-truth annotation methods in ML-based science varies widely" — [arXiv HTML](https://arxiv.org/html/2308.07832)
- Kapoor & Narayanan (*Patterns* 2023, DOI 10.1016/j.patter.2023.100804) found leakage in at least 294 papers across 17 fields and propose "model info sheets" to argue absence of each leakage type — [Princeton project page](https://reproducible.cs.princeton.edu/); [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856) (the arXiv preprint says 329 papers: [arXiv 2207.07048](https://arxiv.org/abs/2207.07048); the published figure is 294)
- Leakage taxonomy: L1.1 no test set; L1.2 preprocessing on train+test; L1.3 feature selection on train+test; L1.4 duplicates; L2 illegitimate features; L3.1 temporal leakage; L3.2 non-independence between train and test; L3.3 sampling bias in the test distribution. Model info sheets have 21 questions in three arguments: clean separation (L1), feature legitimacy (L2), test set drawn from the distribution of interest (L3) — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
- "Nonindependence between training and test samples constitutes leakage, unless the scientific claim is about a distribution that has the same dependence structure"; block cross-validation is suggested — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
- Block CV outperforms random CV when the goal is prediction to new data with spatial/temporal/hierarchical dependence; random CV gives over-optimistic error estimates (Roberts et al. 2017, *Ecography* 40:913–929) — [Freiburg PDF / search record](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf); [Regensburg repository](https://pred.uni-regensburg.de/id/eprint/1455/)
- NeurIPS checklist (16 items): claims; limitations; theory; reproducibility; open access to data and code (exact commands and environment); experimental details (splits, hyperparameters, how chosen); statistical significance (state what variability error bars capture, how computed, assumptions, SD vs SEM); compute resources (hardware, memory, time per run, total compute, **including preliminary/failed experiments**); code of ethics; broader impacts; safeguards; licenses of existing assets; documentation of new assets; crowdsourcing/human subjects instructions; IRB; **LLM usage declaration if LLMs are an important, original or non-standard part of the core methods** — [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)
- Pineau ML Reproducibility Checklist v2.0: dataset statistics, split details, excluded data and preprocessing, downloadable dataset link, **for new data a complete description of collection including instructions to annotators and quality control**; code with dependencies, training code, evaluation code, pretrained models, README with results table and exact commands; hyperparameter ranges and selection method, **exact number of training and evaluation runs**, central tendency and variation, average runtime or energy cost, computing infrastructure — [Pineau checklist PDF](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf); program report: [arXiv 2003.12206](https://arxiv.org/abs/2003.12206)
- Datasheets for datasets (Gebru et al.) propose standard documentation of motivation, composition, collection process, recommended uses, etc., to improve transparency and accountability — [arXiv 1803.09010](https://arxiv.org/abs/1803.09010)
- Model cards (Mitchell et al., FAT* 2019) document intended use and report **disaggregated** evaluation across groups and conditions (e.g. geographic location) — [arXiv 1810.03993](https://arxiv.org/abs/1810.03993)

**Venue expectations**
- CCAI NeurIPS 2025 Papers track: 4 pages; "must explain why the proposed work has (or could have) positive impacts regarding climate change" and "clearly illustrate a pathway to climate impact"; needs "experimental or theoretical validation"; methods need not be novel if applied in a novel setting; datasets must be "properly documented with regards to their provenance and contents" — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025)
- CCAI's 2025 call also barred sharing its call materials with LLMs during paper writing — [search summary of CCAI call](https://climatechange.ai/events/neurips2025) (seen in search snippet; I did not confirm the wording on the fetched page)
- *Environmental Data Science* (Cambridge) requires a data availability statement with a persistent identifier and licence where public, a ~120-word impact statement, and expects code needed to generate statistical results to be deposited; it awards Open Data / Open Materials badges — [EDS research transparency](https://resolve.cambridge.org/core/journals/environmental-data-science/information/journal-policies/research-transparency); [EDS preparing your materials](https://cambridge.org/core/journals/environmental-data-science/information/author-instructions/preparing-your-materials)
- Cambridge: AI use must be declared and explained in research papers; AI cannot be an author; authors stay accountable — [Cambridge AI research ethics policy](https://www.cambridge.org/news-and-insights/cambridge-launches-ai-research-ethics-policy); [Cambridge AI policy](https://www.cambridge.org/legal/ai-policy-for-content-creators)

**Project audit against REFORMS (item: status — evidence)**
- 1a–1c population/motivation: **partly met** — scope stated ("northern-US USGS cameras, in daylight, Nov–Apr, full ice cover vs clear water", `README.md`); no climate-impact pathway found in `README.md` or `docs/plan.md` (grep for "climate": no hits), which CCAI requires.
- 2a dataset link/DOI: **missing** — `data/` is git-ignored and rebuilt from live USGS APIs that "can differ" (`README.md`, `.gitignore`); no archived snapshot or DOI.
- 2b code with DOI/exact version: **partly met** — full pipeline in `src/`, run order in `README.md`, but the GitHub remote is **private with no licence** (`gh repo view`: visibility PRIVATE, licenseInfo null) and there is no archived release.
- 2c infrastructure: **partly met** — CPU laptop and Colab T4 named, "~25 min" for one Colab step (`README.md` step 18); no total-compute table.
- 2d/2e README and scripts: **met** — `README.md` run order (34 steps), `docs/run_it_yourself.md`, `verify_pipeline.py` (62 checks), 32 unit tests, and a fresh-clone rerun that "reproduced every committed result" with the cache (`README.md`).
- 3a ground-truth source and process: **partly met** — crew `control_condition` codes, pairing windows and label mapping documented (`docs/run_it_yourself.md`, `docs/limitations_draft.md` items 1–3); but the "photo truth" layer is Claude's verdicts, not yet human-checked (`docs/results_summary.md`, `docs/depth_results.md` header).
- 3b–3f sampling frame, outcome stats, missingness: **met** — counts by set and class (`docs/results_summary.md` Data table), camera selection rules (`docs/run_it_yourself.md`), QC removal rates by class (`docs/limitations_draft.md` item 6), FDD missingness (item 8).
- 3g evaluation data represents target population: **partly met** — 39 unseen gages ≥10 km away (`docs/results_summary.md`), but 58% of images are Wisconsin, one network, two classes only, no April ice in test (`docs/limitations_draft.md` items 3–4, 14).
- 4a–4c exclusions and transformations: **met** — QC thresholds, crop rules, crew-free windows (`docs/run_it_yourself.md` table); no flow chart (REFORMS suggests one).
- 5a–5f models, selection, tuning, baselines: **met** — month-only and FDD baselines (`docs/results_summary.md`), pre-registered selection rules (`docs/phase3_protocol.md`, `docs/improvement_protocol.md`, `docs/methods_plan.md`), hyperparameters fixed in plan for ACAN (`docs/methods_plan.md` Amendment 1). Caveat: Phase 2 comparisons were not pre-registered (`docs/limitations_draft.md` item 11).
- 6a preprocessing on train only: **met** — Platt, conformal and Learn-then-Test fitted on dev out-of-fold only (`docs/depth_results.md` "What was adopted"); inner grouped CV for tuning (`docs/methods_plan.md`).
- 6b dependencies/duplicates: **met** — gages within 10 km merged into groups; 0 shared image/site/group/camera/visit between dev and test; near-duplicate cosine check (`docs/depth_results.md` section 0); random-vs-grouped leakage demo (`docs/results_summary.md`, `results/phase3_leakage.csv`).
- 6c feature legitimacy (L2): **met** — overlay text cropped, crew-free frames, month and background shortcut tests, same-site swaps (`docs/results_summary.md` "Checks", `docs/limitations_draft.md` item 14); label-permutation control 0.496 (`docs/depth_results.md` section 0).
- 7a metrics: **met** — balanced accuracy justified for 21% prevalence; full metric suite in method round (`docs/methods_plan.md`; `methods-base:docs/methods_diagnosis.md`).
- 7b uncertainty: **met** — 95% CIs by gage-group bootstrap throughout (`docs/results_summary.md`).
- 7c tests and assumptions: **partly met** — Holm on the two pre-registered test comparisons (`docs/results_summary.md`); but some tests treat photos as independent (Learn-then-Test dev bound "photos treated as independent", `docs/depth_results.md` A; ACAN "McNemar 53 fixed vs 19 broken (p < 0.001)", `methods-base:docs/methods_diagnosis.md`) despite measured between-gage clustering (permutation p 0.004, `docs/depth_results.md` H).
- 8a/8b external validity: **partly met** — new-winter test 2022-23 (mostly seen rivers), temporal split 0.915, a pre-registered 2026-27 confirmation (`docs/winter_2026_27_protocol.md`); limits listed in `docs/limitations_draft.md`.

**Leakage taxonomy (Kapoor & Narayanan)**: L1.1 met (locked test, scored once, stamp file: `results/phase3_test_SCORED.txt`); L1.2/L1.3 met (above); L1.4 met (`docs/depth_results.md` section 0); L2 met (above); L3.1 **partly met** — the locked test is a spatial split over the *same* winters as dev, so a later-winter test only exists for seen rivers (2022-23) and the 2026-27 winter is still pending (`docs/limitations_draft.md` item 18, `docs/winter_2026_27_protocol.md`); L3.2 met (10 km grouping, nearest dev gage 10.25 km, `docs/depth_results.md` section 0); L3.3 **partly met** (disclosed regional skew, above).

**Documentation**: datasheet **missing** (`data/README.md` lists folders only); model card **missing** (no file found by grep for "model card"/"datasheet"; scope sentence in `README.md` covers only intended-use); disaggregated evaluation **met** in substance (by state, month, gage: `docs/depth_results.md` section H; per-month and per-site test files `results/phase3_test_per_month.csv`, `results/phase3_test_per_site.csv`).

### Inferences
- The leakage/split side of REFORMS (modules 5–7) is at or above the level of most published applied-ML papers; filling in the REFORMS checklist or a model info sheet would mostly be transcription from existing files, and is cheap insurance with reviewers.
- The weakest REFORMS module is 2 (computational reproducibility: no public code, no data snapshot) and item 3a (ground-truth process for the "photo truth" layer).
- The absence of a climate-impact pathway paragraph would be a near-automatic weakness at CCAI regardless of rigor.

### Gaps
- I could not retrieve the full REFORMS appendix template or the Kapoor & Narayanan 21-question model info sheet text, only their summaries.
- I found no published reviewer rubric for the CCAI Papers track beyond the call text, and did not search WACV-applications or AIES reviewer guides specifically.

## 2. Statistical rigor: multiple comparisons, test-set reuse, effect sizes, seeds and variance

### Takeaway
The project does the hard things (pre-registration, Holm on primary comparisons, paired gage-bootstrap CIs, power
and ceiling analysis, disclosure of "second/third look" results). The open issues are (a) the locked test has been
consulted many times and the method round plans another look, (b) many variants and post-hoc refinements have been
tried on the same 1,350 dev photos without a full comparison ledger or family-wise framing, (c) a few tests ignore
gage clustering, and (d) seed spread for trained heads is not consistently reported.

### Cited Findings
**External**
- Reusing a holdout adaptively "can easily lead to overfitting to the holdout set itself"; Dwork et al. give a mechanism (Thresholdout) that preserves validity, with capacity growing with holdout size — [arXiv 1506.02629](https://arxiv.org/abs/1506.02629); [Google Research blog](https://research.google/blog/the-reusable-holdout-preserving-validity-in-adaptive-data-analysis/) (the blog says the work appears in *Science*; I did not fetch the Science page)
- Recht et al. rebuilt CIFAR-10 and ImageNet test sets and saw 3–15% and 11–14% accuracy drops, but concluded these come from harder images (distribution shift), not from adaptive overfitting to the reused test set — [arXiv 1902.10811](https://arxiv.org/abs/1902.10811)
- Kapoor & Narayanan's closest remedy for test reuse is a secret holdout under a common-task framework — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
- NeurIPS asks authors to state what variability error bars capture (splits, initialization, etc.), how computed, and assumptions — [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)
- Pineau checklist asks for "the exact number of training and evaluation runs" and central tendency plus variation — [Pineau checklist PDF](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf)
- Bouthillier et al. (MLSys 2021): data sampling, initialization and hyperparameter choice all "impact markedly the results"; randomizing more sources of variation improves the estimator — [arXiv 2103.03098](https://arxiv.org/abs/2103.03098)
- Demšar (JMLR 2006) recommends Wilcoxon signed-rank for two classifiers and Friedman with post-hoc tests for several, over multiple datasets — [JMLR](https://jmlr.org/papers/v7/demsar06a.html)
- Northcutt et al.: test-set label errors can reverse model rankings (e.g. ResNet-18 beats ResNet-50 on corrected ImageNet labels once the mislabeled share rises 6%) — [arXiv 2103.14749](https://arxiv.org/abs/2103.14749)

**Project: test-set reuse ledger (my count from the files)**
1. Phase 3: one scoring of all pre-specified candidates on the locked test (v1 primary, month, FDD, ResNet probe, LP-FT ×3 seeds) — `results/phase3_test_SCORED.txt`, `docs/results_summary.md`.
2. Improvement round: v2 scored as "second look, test set reused: optimistic" — `docs/improvement_protocol.md` lines 58–59, `results/improve_confirm_SCORED.txt`.
3. Photo-truth re-scoring of held-out clear photos: "third look; post hoc" — `docs/results_summary.md`.
4. Depth round: calibration, conformal, Learn-then-Test, label-noise, usability gate all evaluated on held-out labels ("Held-out labels are reused here; disclosed", `docs/depth_protocol.md` line 47).
5. Depth round D/G: season tracker run on new daily frames from the 39 test cameras, against USGS daily records (`docs/depth_results.md` D, G).
6. Depth round H: test predictions pooled into the between-gage analysis (`docs/depth_results.md` H).
7. Planned: each final method round model "scored once on the locked test + winter 2022-23, disclosed as a reused test" (`docs/methods_plan.md` lines 51–53).
- Mitigations already present: stamp files that make scoring scripts refuse a rerun (`README.md` step 21); a pre-registered fresh-winter confirmation with four amendments all dated before any 2026-27 data (`docs/winter_2026_27_protocol.md`); the fresh recovered-visit set scored once (`docs/fresh_visits_protocol.md`).

**Project: multiple comparisons and forking paths on dev**
- Primary test comparisons: Holm-corrected, both p < 0.001 — `docs/results_summary.md`. **Met.**
- Dev selection rule for the method round requires mean ΔBA ≥ +0.005, positive in all 3 fold assignments, and CI lower bound > 0 — `docs/methods_plan.md`. A conjunctive rule like this limits false wins but is not a family-wise correction.
- Number of dev comparisons is large: Phase 2 models; improvement stage 1/2 candidates; temporal (3); weather fusion; depth A–H; method round M1 a/b/c + post-hoc refinement, M2 runs 1–2 (run 1 had a bug) + post-hoc 3-state model, M3/M5 combo, M4 a/b/c + post-hoc refinement 2 — `docs/results_summary.md`, `docs/methods_plan.md`, git log of `method/*` branches (e.g. commits d5a222b, fc83747, 49a896a labelled "post-hoc").
- Post-hoc steps are labelled as such and the plan says they "must pass all 3 fold assignments again" — `docs/methods_plan.md` "Refinement". **Partly met.**
- M4-a (anchored attention network): ΔBA +0.0095, CI [−0.0024, +0.0341] (commit 7414bab) — so the frozen "better" rule is **not** met, while the diagnostics report McNemar p < 0.001 on photos — `methods-base:docs/methods_diagnosis.md`. The McNemar test treats 1,350 photos as independent despite error clustering by gage (`docs/depth_results.md` H: permutation p 0.004; error ICC 0.079 in `methods-base:docs/methods_diagnosis.md`).
- Effect sizes: every comparison is reported as a difference with a paired gage-bootstrap CI, not just a p-value — `docs/results_summary.md`. **Met.**
- Power/ceiling: smallest detectable ΔBA (80% power) 0.042 on the locked test vs 0.025 room left; "no image model could show a significant gain against the USGS label here" — `docs/results_summary.md`, `results/ceiling_power.csv`. **Met, and rare.**
- Seeds/variance: v1 is a deterministic logistic probe on frozen features; variability captured is gage resampling plus 3 fold assignments (`docs/methods_plan.md`). LP-FT: 3 seeds, test spread 0.867–0.896, pre-specified seed 0 was the lowest — disclosed (`docs/limitations_draft.md` item 16). ACAN: "5 seeds averaged" (`docs/methods_plan.md`); I did not find the per-seed spread reported. **Partly met.**
- Negative results are reported (temporal context, weather fusion, noise-robust training, usability gate, HMM dates, a withdrawn Menon-corrected 0.983) — `docs/results_summary.md`, `docs/depth_results.md` B. **Met.**

### Inferences
- With n = 209 photos / 39 gages, the locked test is small enough that repeated adaptive use is a real risk (Dwork's capacity argument scales with holdout size); Recht's reassurance comes from very large ImageNet-scale test sets and is weaker evidence here. A reviewer would treat everything after look 1 as exploratory and would want the method round's claims to rest on dev + the 2026-27 winter, not on another locked-test look.
- A one-paragraph "test-set use ledger" (the 7 looks above) in the paper would turn a likely reviewer objection into a strength.
- For the method round, the cleanest framing is: pre-declared main variants are confirmatory candidates, everything else (variants b/c, refinements) is exploratory; report all of them in one table with the number of comparisons stated. Optionally apply Holm across the pre-declared main variants (M1-a, M2-a, M3, M4-a).
- Replace photo-level McNemar with a gage-clustered test (e.g. a gage-level sign/Wilcoxon test on per-gage ΔBA, consistent with Demšar's paired non-parametric approach, or the existing paired gage bootstrap) wherever a p-value is quoted.
- Because ΔBA CIs for M4-a include 0 and the frozen rule is not met, any "best accuracy" wording in `methods_diagnosis.md` would draw a reviewer's objection.

### Gaps
- I did not find a published, field-standard threshold for "how many looks is too many" on a small test set; the Dwork bound is theoretical.
- I could not read Gelman & Loken's "garden of forking paths" paper (PDF would not render), so it is not cited.
- I did not verify whether `results/methods_acan_dev*.csv` contain per-seed rows; only the header and v1/placebo rows were inspected.

## 3. Reproducibility: code release, environment lock, data availability, compute

### Takeaway
Internal reproducibility is excellent (exact re-derivation of 0.941, 62 pipeline checks, 32 unit tests, an
independent fresh-clone rerun). External reproducibility is not yet there: the repo is private and unlicensed, the
data are not archived, the DINOv2 weights are pulled from an unpinned `torch.hub` branch, and compute is not
totalled.

### Cited Findings
- NeurIPS: provide code, data and exact commands/environment; release is not mandatory but reasons must be stated; report hardware, time per run and total compute including failed experiments; cite licences of existing assets and document new assets — [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)
- Pineau: dependencies, training code, evaluation code, pretrained models, README with results table and precise commands, downloadable dataset link, runtime, infrastructure — [Pineau checklist PDF](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf)
- REFORMS 2a/2b ask for dataset and code links or DOIs "to the exact version" — [arXiv HTML](https://arxiv.org/html/2308.07832)
- EDS requires a data availability statement with persistent identifier and licence and expects code deposit for statistical results — [EDS research transparency](https://resolve.cambridge.org/core/journals/environmental-data-science/information/journal-policies/research-transparency)
- Project: environment lock with exact versions and CPU torch index (`requirements-lock.txt`). **Met.**
- Project: DINOv2 loaded by `torch.hub.load("facebookresearch/dinov2", ...)` without a commit/tag in `src/phase2_models.py` line 128, `src/depth_phenology_run.py` line 147, `src/improve_embed_local.py` line 36. **Gap** (weights/code could change upstream).
- Project: v1 model file reproduces scored predictions exactly (`README.md`); refit from cached embeddings gives max probability difference 0.00001, 0 flips (`docs/depth_results.md` section 0); two independent audits recomputed the depth-round numbers and fixed 8 + several problems (`ai_log.md` lines 67–68). **Met.**
- Project: data not in git; live API refetch "can differ"; cache in `data/raw/cache/` is local only (`README.md`, `.gitignore`). USGS data are public, but no snapshot (image keys + labels + splits) is archived with a DOI. **Missing.**
- Project: GitHub remote `connor-cui/river-ice-webcams` is private, no licence (checked with `gh repo view`). **Missing** for a venue that expects code.
- Project: compute — Colab T4 "~25 min" for one step, laptop CPU elsewhere (`README.md`); no per-experiment runtime table or total including failed runs (e.g. the buggy M2 run 1). **Partly met.**
- Project: licences of existing assets (DINOv2, SegFormer/ADE20K masks, IEM weather) are not listed in the files I read. **Missing** (NeurIPS item 12).

### Inferences
- Pinning DINOv2 to a commit (or shipping the exact weights hash), archiving a "data snapshot" CSV of image keys, timestamps, labels and splits on Zenodo, making the repo public with a licence, and adding a compute table would close REFORMS module 2 almost entirely; none needs new experiments.
- Because USGS images are public-domain and re-downloadable by key, a key-level manifest is enough for a data DOI; the images themselves need not be re-hosted (sibling note `dataset_release.md` in this folder covers this in more depth; not read here).

### Gaps
- I did not verify the licence terms of DINOv2 weights, SegFormer, or Iowa Environmental Mesonet data from primary sources in this pass.

## 4. Human-label ground truth: are AI-made photo verdicts acceptable, and what agreement evidence is expected?

### Takeaway
No. A reviewer would accept the USGS crew labels as the primary (noisy, documented) ground truth, but every
"photo truth" number (0.975 / 0.989, α = 0.127, the ceiling analysis, the M2 targeted check) currently rests on
Claude's verdicts with **no human agreement measured**. Published practice validates LLM annotation against human
labels task by task, and validates suspected label errors with independent human raters. Until Connor's blind
checks are done and agreement statistics computed, those numbers are not research-grade.

### Cited Findings
- LLM annotation quality is "highly contingent on both the dataset and the type of annotation task", so automated annotation must be validated against human labels for each task — Pangakis, Wolken & Fasching — [arXiv 2306.00176](https://arxiv.org/abs/2306.00176)
- Northcutt et al. flagged candidate test-label errors algorithmically, then had humans (crowdsourcing) confirm them; only 51% of flagged candidates were confirmed — [arXiv 2103.14749](https://arxiv.org/abs/2103.14749)
- Pineau checklist: for new data, give "instructions to annotators and methods for quality control" — [Pineau checklist PDF](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf); REFORMS 3a: ground-truth annotation source and process — [arXiv HTML](https://arxiv.org/html/2308.07832)
- NeurIPS item 16: declare LLM use when it is an important or non-standard part of the core method — [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist); Cambridge (EDS publisher): AI use must be declared and explained — [Cambridge AI research ethics policy](https://www.cambridge.org/news-and-insights/cambridge-launches-ai-research-ethics-policy)
- Recent (preprint-stage) practice: report human–human and human–LLM κ, use prevalence-robust statistics such as Gwet's AC1 alongside Cohen's κ when one class dominates, and have humans relabel independently rather than accept/reject LLM labels (anchoring) — [NeurIPS 2026 poster on kappa vs AC1](https://neurips.cc/virtual/2026/162643); [arXiv 2607.22445](https://arxiv.org/pdf/2607.22445); [arXiv 2602.17053](https://arxiv.org/pdf/2602.17053). These are not established standards.
- Project: primary labels are crew `control_condition` codes paired with a photo 45–80 min before or 20–80 min after the visit; the code describes the control section, which may not be what the camera shows — `docs/limitations_draft.md` item 1.
- Project: 764 photo verdicts made by Claude (`docs/isef_compliance_check.md` table; `results/photo_verdicts.csv`); the label check G1b was done by the AI (93% agreement on clear crew-free frames) — `docs/limitations_draft.md` item 2, `notebook.md` line 125.
- Project: every depth-round "verdict" is "Claude's blind photo verdict, not yet checked by a person" — `docs/depth_results.md` header; same caveat in `docs/results_summary.md`.
- Project: Claude also labelled 117 + 10 noise-audit photos with parallel labelling agents (`ai_log.md` lines 70–71; `checks/noise_audit_claude*.csv`).
- Project: human checks are built but **not done** — no `*_connor.csv` exists in `checks/` (`checks/label_check.html`, `checks/noise_audit.html` [217 photos incl. 33 blind checks of Claude's certain labels], `checks/error_review.html`). Design is good: the noise-audit page shows "no labels, scores or verdicts" (`docs/depth_results.md` B notes), which avoids anchoring.
- Project: label-noise estimates differ by method — α 0.127 from AI verdicts vs 0.02–0.035 from confident learning (`docs/depth_results.md` B), so the choice of ground-truth source changes conclusions.
- Project: the method round's M2 targeted check and its ceiling argument both use Claude's verdicts (`docs/methods_plan.md` "Targeted check"; `methods-base:docs/methods_diagnosis.md` "Ceiling").

### Inferences
- Minimum a reviewer would expect: (1) at least one human rater (ideally two, independent, blind) on a stratified sample such as the 311-photo noise audit; (2) human–AI Cohen's κ and Gwet's AC1 with raw agreement and class prevalence; (3) human–human κ on an overlap subset if a second person is available (a teacher/mentor), since a single student rater is itself unvalidated; (4) written labelling instructions with examples of "ice / open / partial / unusable"; (5) an adjudication rule; (6) re-reporting α, β, the ceiling and photo-truth BA from human labels, with AI-verdict numbers moved to a supplement.
- If human agreement with Claude is high, the AI verdicts can be described as a validated pre-screen; if it is modest, the "photo truth" results must be dropped. Either outcome is publishable; unvalidated is not.
- The time-offset and "control section vs camera view" mismatch could be quantified with the existing ≤30-min "high-confidence" subset (`docs/run_it_yourself.md`), giving a label-quality sensitivity analysis independent of any verdicts.
- Separately from venue rules: `docs/isef_compliance_check.md` documents that the AI ran data collection, experiments and labelling before ISEF forms existed. Any venue submission must declare the AI's role in the core method (LLM labelling) and in conduct; authorship and accountability must sit with humans (Cambridge policy above).

### Gaps
- I found no peer-reviewed standard specifying a minimum κ or sample size for validating LLM image labels in environmental remote sensing; the cited LLM-annotation work is mostly text and mostly preprints.

## 5. Overall: ranked gap analysis (what a strong reviewer would require, most important first)

### Takeaway
The top three gaps are about **evidence validity**, not modelling: human-validated ground truth, honest
accounting of test-set reuse and dev-side forking paths, and AI-use disclosure. The next tier is release and
documentation. Most leakage and uncertainty requirements are already met.

### Cited Findings
Ranked list (status — project evidence — standard):
1. **Human validation of photo verdicts + inter-rater agreement** — Missing — `checks/` has no human answer files; `docs/depth_results.md` header — [Pangakis et al.](https://arxiv.org/abs/2306.00176), [Northcutt et al.](https://arxiv.org/abs/2103.14749), [Pineau](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf)
2. **Test-set reuse accounting; no further selection on the locked test; confirm on 2026-27** — Partly met (disclosed looks, stamps, pre-registered fresh winter) — `docs/improvement_protocol.md`, `docs/depth_protocol.md` l.47, `docs/methods_plan.md` l.51–53, `docs/winter_2026_27_protocol.md` — [Dwork et al.](https://arxiv.org/abs/1506.02629), [REFORMS 5d](https://arxiv.org/html/2308.07832)
3. **AI/LLM-use declaration (core-method labelling and conduct) and human accountability** — Partly met (`ai_log.md`, per-file marks, `docs/isef_compliance_check.md`) but no paper-level statement — [NeurIPS item 16](https://neurips.cc/public/guides/PaperChecklist), [Cambridge policy](https://www.cambridge.org/news-and-insights/cambridge-launches-ai-research-ethics-policy)
4. **Multiple comparisons on dev: full comparison ledger, confirmatory vs exploratory split, clustered tests instead of photo-level McNemar** — Partly met — `docs/methods_plan.md`, `methods-base:docs/methods_diagnosis.md` — [REFORMS 7c](https://arxiv.org/html/2308.07832), [Demšar](https://jmlr.org/papers/v7/demsar06a.html)
5. **Public code with licence and archived version; pin DINOv2** — Missing/partly — private repo, unpinned `torch.hub` — [REFORMS 2b](https://arxiv.org/html/2308.07832), [NeurIPS items 5, 12](https://neurips.cc/public/guides/PaperChecklist)
6. **Data snapshot with DOI and data availability statement** — Missing — `README.md`, `.gitignore` — [REFORMS 2a](https://arxiv.org/html/2308.07832), [EDS policy](https://resolve.cambridge.org/core/journals/environmental-data-science/information/journal-policies/research-transparency)
7. **Climate-impact pathway paragraph** (CCAI) / impact statement (EDS) — Missing in files read — [CCAI](https://climatechange.ai/events/neurips2025), [EDS](https://cambridge.org/core/journals/environmental-data-science/information/author-instructions/preparing-your-materials)
8. **External validity statement and bounded claims** (one network, 58% WI, two classes, daylight, Nov–Apr; L3.1 temporal test pending) — Partly met — `docs/limitations_draft.md` — [REFORMS 3g, 8a–8b](https://arxiv.org/html/2308.07832), [leakage L3.1/L3.3](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
9. **Seed/run variance for trained heads (ACAN, LP-FT) and exact run counts** — Partly met — `docs/limitations_draft.md` item 16, `docs/methods_plan.md` — [NeurIPS item 7](https://neurips.cc/public/guides/PaperChecklist), [Bouthillier et al.](https://arxiv.org/abs/2103.03098)
10. **Datasheet for the paired webcam–field-note dataset** — Missing — `data/README.md` — [Gebru et al.](https://arxiv.org/abs/1803.09010), [CCAI dataset provenance](https://climatechange.ai/events/neurips2025)
11. **Model card** (intended use, disaggregated results already exist) — Missing as a document — `docs/depth_results.md` H — [Mitchell et al.](https://arxiv.org/abs/1810.03993)
12. **Compute reporting incl. failed runs** — Partly met — `README.md` — [NeurIPS item 8](https://neurips.cc/public/guides/PaperChecklist)
13. **Filled REFORMS checklist / model info sheet** — Missing (easy) — [REFORMS](https://reforms.cs.princeton.edu/), [model info sheets](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
14. **Licences of reused assets; broader impacts** — Missing, low stakes — [NeurIPS items 10, 12](https://neurips.cc/public/guides/PaperChecklist)

Already met (strengths to foreground): site-grouped CV with 10 km merging and a locked test of 39 unseen gages (`results/locked_groups.csv`, `docs/results_summary.md`); pre-registered protocols committed before runs (`docs/phase3_protocol.md`, `docs/depth_protocol.md` commit a4e9ed0, `docs/methods_plan.md` commit dccf3f4); Holm on primary comparisons; paired gage-bootstrap CIs; month and FDD baselines; random-vs-grouped leakage demo; shortcut and permutation controls; power/ceiling analysis; calibration, class-conditional conformal and Learn-then-Test with stated exchangeability limits; placebo tests for the season tracker; disaggregated error analysis; two independent audits that corrected errors; reported nulls and a withdrawn number; locked environment; 62 pipeline checks and 32 unit tests.

### Inferences
- Items 1–4 change what claims survive; items 5–14 are mostly writing and packaging. A workshop (CCAI) reviewer would likely accept the paper with items 1, 3, 5 and 7 fixed and the locked-test claim kept to v1's single pre-registered look; a journal (EDS) reviewer would additionally expect 6, 10 and the 2026-27 confirmation.
- The project's strongest, least-contested claim is v1's pre-registered locked-test BA 0.941 [0.901, 0.975] vs month 0.768 and FDD 0.626 (Holm p < 0.001); method-round results should be pitched as dev-only exploratory until the 2026-27 winter.

### Gaps
- Venue-specific reviewer forms for WACV Applications and AIES were not retrieved; the ranking relies on general checklists plus CCAI and EDS calls.
- Whether the sibling notes in this folder (`dataset_release.md`, `validity_future_work.md`) already cover items 6 and 8 was not checked, to stay in scope.
