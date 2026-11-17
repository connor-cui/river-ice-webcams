# Protocol for scoring a locked, held-out test set exactly once (ice vs open water, 209 images / 62 ice / 39 unseen gages)

Context used for these notes: dev set of about 1,350 images with 5-fold GroupKFold by site; locked test set of 209 images (62 ice, 147 open water) from 39 sites never seen in development. Candidates: month-only LR, FDD physics LR, frozen DINOv2 probe + LR, DINOv2 + FDD fusion LR, ResNet-18 LP-FT (3 seeds). LRs are class-weighted, threshold 0.5, C chosen by inner group CV. The project plan (`docs/plan.md`) already fixes balanced accuracy and macro-F1 as the primary metrics (line 201), a site-level bootstrap of 1,000–2,000 resamples with paired differences on the same resampled sites (line 206), and gate G3: "Protocol frozen; locked held-out sites scored once ... no re-tuning on the test set" (line 262). Everything below is checked against that plan.

Labels used: **[Evidence]** = stated in a cited source; **[Rec]** = my recommendation for this project; **[Calc]** = my own arithmetic, reproducible from the numbers shown.

---

## Q1. Final model: refit on all dev vs average of fold models; how to fix C and the threshold without touching test

### Takeaway
Refit each candidate once on all ~1,350 dev images, using hyperparameters (C, LP-FT epochs and learning rates) chosen only by group CV on dev, keep the threshold fixed at the pre-stated 0.5, and score that single refit model on test. This is the standard workflow in Raschka's review and scikit-learn's docs. A fold-model ensemble is a defensible alternative, mainly for LP-FT where a refit has no validation set for early stopping, but it has to be named before the test run.

### Cited Findings
- [Evidence] Raschka's k-fold model-selection workflow: (1) split off an independent test set and "tuck away the test set for the final model evaluation step at the end"; (2) run k-fold CV on the training set for each hyperparameter setting; (3) "Taking the hyperparameter settings that produced the best results in the k-fold cross-validation procedure, we can then use the complete training set for model fitting with these settings"; (4) evaluate that model on the test set; (5) optionally refit on train+test for deployment (Sec. 3.7, Fig. 16) — [Raschka 2018, arXiv:1811.12808](https://arxiv.org/abs/1811.12808)
- [Evidence] Raschka's reason for refitting: estimates from smaller training sets are pessimistically biased, so "we can merge the training and validation set after model selection and use the best hyperparameter settings ... to fit a model to this larger dataset." He also warns that "Re-using this test set may result in an overoptimistic bias" (Sec. 3, three-way holdout, Steps 4–5) — [Raschka 2018](https://arxiv.org/abs/1811.12808)
- [Evidence] Raschka (Sec. 1.6) on pessimistic bias: if a model has not reached its capacity, an estimate from a smaller training set will be pessimistically biased — [Raschka 2018](https://arxiv.org/abs/1811.12808)
- [Evidence] scikit-learn: "A test set should still be held out for final evaluation, but the validation set is no longer needed when doing CV." Tuning against the test set risks overfitting it: "knowledge about the test set can 'leak' into the model and evaluation metrics no longer report on generalization performance" — [scikit-learn User Guide, Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Evidence] scikit-learn: `cross_val_predict` "simply returns the labels (or probabilities) from several distinct models undistinguished. Thus, cross_val_predict is not an appropriate measure of generalization error." `GroupKFold` "ensures that the same group is not represented in both testing and training sets" — [scikit-learn, Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Evidence] Bates, Hastie & Tibshirani prove (for OLS) that CV "estimates the average prediction error of models fit on other unseen training sets" from the same population, not the error of the specific model fit to your data. They argue the same holds for data splitting and the bootstrap. Naive CV confidence intervals can cover well below the nominal level, and they propose nested CV to estimate the variance — [Bates, Hastie, Tibshirani 2021/2023, arXiv:2104.00673](https://arxiv.org/abs/2104.00673)
- [Evidence] Cawley & Talbot: when the model-selection criterion (e.g., a CV score) has non-negligible variance, model selection can overfit that criterion. The resulting loss can be "comparable to differences" between learning algorithms, and evaluation protocols that reuse the selection data suffer selection bias — [Cawley & Talbot 2010, JMLR 11:2079–2107](https://jmlr.org/papers/v11/cawley10a.html)
- [Evidence] Varma & Simon: using CV to estimate the error of a classifier that was itself tuned by CV gives a significantly biased (optimistic) estimate. Nested CV gives an "almost unbiased" estimate, close to an independent test set — [Varma & Simon 2006, BMC Bioinformatics 7:91](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-7-91)
- [Evidence] Threshold tuning: scikit-learn's default positive-class cut-off is P(y|X) > 0.5. `TunedThresholdClassifierCV` tunes the threshold "using an internal cross-validation" (5-fold stratified by default). The docs warn: "You should never use the same data for training the classifier and tuning the decision threshold due to the risk of overfitting." `cv="prefit"` should be used only with a *new validation set* — [scikit-learn, Tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [Evidence] Fold-ensemble vs refit is a recognised choice without a definitive empirical answer. One practitioner essay presents "the CV models are the final model, average their predictions" as a valid option alongside refitting ([Molnar, Mindful Modeler](https://mindfulmodeler.substack.com/p/how-to-get-from-evaluation-to-final), opinion). A forum discussion of spatial-block CV in species-distribution modelling argues that fold models are deliberately trained on incomplete data, so averaging them is unlikely to beat a full-data model ([MaxEnt Google Group](https://groups.google.com/g/maxent/c/ocS2lcKephA), opinion, not a study). A UEA time-series-ensemble paper reports that skipping the full retrain can keep accuracy, but I did not verify its numbers ([Large, Lines, Bagnall, CAWPE preprint](https://ueaeprints.uea.ac.uk/72158/1/MixingCAWPE.pdf))
- [Evidence, TRIPOD+AI glossary] Evaluation data should be distinct from the data used to train, "tune hyperparameters, or do model selection" and should have "no overlap in participants" with the training data — [Collins et al. 2024, TRIPOD+AI, BMJ 385:e078378](https://www.bmj.com/content/385/bmj-2023-078378)
- [Evidence, secondary copy of TRIPOD+AI checklist] Item 9b asks authors to describe all model-building steps, "including any hyperparameter tuning, and method for internal validation". Item 12a asks how the data were used (e.g., partitioned) — [TRIPOD+AI checklist template (secondary host)](https://www.journalmetrics.org/tripod-ai-checklist); primary source [BMJ](https://www.bmj.com/content/385/bmj-2023-078378). I confirmed the item numbers only through a search summary of checklist copies, not the official PDF.

### Inferences
- [Rec] **Logistic-regression models (month, FDD, DINOv2 probe, fusion):** for each, run one `GridSearchCV` / `LogisticRegressionCV`-style search with `GroupKFold(5)` by site on *all dev*. Refit with the selected C (scikit-learn's search classes refit on the full data by default; I did not fetch the GridSearchCV page to quote this) and freeze. Scalers/PCA fit inside the pipeline on dev only. This is Raschka Step 3 exactly. C is chosen with no test data, so test stays clean.
- [Rec] **C selection rule:** the selection rule is itself a choice that can overfit (Cawley & Talbot). Fix it in advance, e.g., "C maximising mean group-CV balanced accuracy over the grid {…}". If the CV curve is flat, take the most regularised C within one SE (the one-standard-error rule is a common convention; I did not fetch a source for it). Write the selected C values into the frozen protocol before opening test.
- [Rec] **Threshold:** keep 0.5 with class weights, because that is what dev CV evaluated. Tuning a threshold now would be a new model choice. If you want a tuned threshold, it must come from group CV on dev only (scikit-learn's `TunedThresholdClassifierCV` with a `GroupKFold` splitter) and be reported as a secondary analysis. Never tune it on test.
- [Rec] **LP-FT (ResNet-18):** a refit on all dev has no held-out data for early stopping. So fix the epoch count (and LR schedule) to the value chosen in dev CV, e.g., the median best epoch across folds, then train on all dev for each of the 3 seeds. The alternative is to use the 5 fold models × 3 seeds that already exist and average their probabilities. Either is defensible. Pick one in writing before the test run. Refit is the more standard choice and matches what you do for the LR models.
- [Inference] Bates et al. imply the dev-CV number describes "a model of this type trained on ~1,080 images from similar sites", not your specific refit model. The test set is the only direct estimate of the frozen model's performance on new sites, so don't present the dev CV mean as a test result.
- [Inference] With class-weighted LR and a fixed threshold, refitting on 25% more data (1,350 vs ~1,080 per fold) should change predictions only slightly. Dev CV will be roughly the right ballpark, slightly pessimistic (Raschka 1.6).

### Gaps
- I could not read the full text of Varma & Simon (PMC returned a CAPTCHA, Springer required login), so the exact null-data numbers (how often tuned CV error looked far below the true 50%) are not quoted here.
- I found no controlled study comparing "average of K fold models" against "refit on all data" for small grouped image datasets. The sources above are opinions or unverified.
- I did not fetch the scikit-learn GridSearchCV API page; the claim that `refit=True` is the default comes from my knowledge, not a fetched source.

---

## Q2. Which models to score, how to pre-specify a primary model and comparison, multiple comparisons, reporting guidelines

### Takeaway
Score every candidate that reached the dev-stage results table, all at once, in a single frozen run, so nothing is cherry-picked. Before opening test, though, write down one primary model, one primary metric (balanced accuracy, per plan) and one or two primary comparisons. Everything else is labelled secondary/descriptive, reported with CIs and no claims of significance (or Holm-adjusted if you do test). TRIPOD+AI and CLAIM 2024 are the reporting checklists. Both ask for CIs, a clear description of partitions and tuning, and protocol availability.

### Cited Findings
- [Evidence] Raschka Sec. 4.5: testing many pairwise model comparisons on one test set is a "multiple hypotheses testing" problem. A common approach is an omnibus test (Cochran's Q for ≥3 classifiers), then post-hoc pairwise tests "with adjustments for multiple comparisons". Post-hoc procedures that "do not require any prior plan" have a reputation as "fishing expeditions" — [Raschka 2018](https://arxiv.org/abs/1811.12808)
- [Evidence] Raschka Sec. 4.3–4.4, citing Dietterich (1998): to compare two classifiers on the *same* test set, a paired test (McNemar) is preferred over a difference-of-proportions test. When the discordant counts B and C are small (Raschka uses 50 as the line), an exact binomial test should replace the chi-squared approximation — [Raschka 2018](https://arxiv.org/abs/1811.12808)
- [Evidence] TRIPOD+AI (2024) replaces TRIPOD 2015. Each item is tagged D (development), E (evaluation) or D;E. Its open-science section, item 18, includes protocol availability (18c), study registration (18d), data sharing (18e) and code sharing (18f). For studies that accounted for clustering, authors are pointed to TRIPOD-Cluster — [Collins et al. 2024, BMJ](https://www.bmj.com/content/385/bmj-2023-078378)
- [Evidence, secondary checklist copy] TRIPOD+AI item 23a: report model performance estimates *with confidence intervals*, including for key subgroups. Item 23b: heterogeneity in performance across clusters, if examined. Item 21: number of participants and outcome events in each analysis (development, tuning, evaluation) — [TRIPOD+AI checklist template](https://www.journalmetrics.org/tripod-ai-checklist); verify against [BMJ supplementary checklist](https://www.bmj.com/content/385/bmj-2023-078378)
- [Evidence] CLAIM 2024 Update (Tejani et al., *Radiology: Artificial Intelligence* 2024) revised the 2020 checklist through a Delphi process. It recommends the term "external testing" over "external validation" and "reference standard" for the ground truth. It is meant as a reporting/educational tool, not a quality score — [CLAIM 2024, PMC11304031](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031); [EQUATOR entry](https://www.equator-network.org/reporting-guidelines/checklist-for-artificial-intelligence-in-medical-imaging-claim-a-guide-for-authors-and-reviewers/)
- [Evidence] Roelofs et al. analysed 120 Kaggle competitions and found "little evidence of substantial overfitting" from public-leaderboard reuse when comparing public vs private (single-use) test splits. Competitions keep a private test split scored once at the end for exactly this reason — [Roelofs et al., NeurIPS 2019](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning)
- [Evidence, project] The plan already fixes balanced accuracy and macro-F1 as primary metrics, with ROC-AUC, PR-AUC, per-class recall, a per-site dot plot and hit rate/FAR/CSI as secondary — [`docs/plan.md` line 201](../../docs/plan.md)

### Inferences
- [Rec] **Score all 5 model families on test** in one script run, from frozen artifacts with hashes logged. Hiding weaker models after seeing test is the real "garden of forking paths" risk. Reporting all of them is what makes the result credible.
- [Rec] **Pre-specify, in a dated git commit before the test run** (this commit *is* the student-scale pre-registration that TRIPOD+AI 18c/18d asks about):
  1. Primary metric: balanced accuracy at threshold 0.5 (macro-F1 co-primary per plan; with two primaries, either name one as primary or split α, e.g., Holm across the two).
  2. Primary model: the one that won dev CV under the pre-stated rule. If the rule was "best dev-CV balanced accuracy", name it now.
  3. Primary comparison(s), at most 2, chosen for the science question, e.g., (a) best image model vs month-only baseline ("do images add anything beyond season?"), (b) DINOv2 + FDD fusion vs FDD physics alone ("do images add to physics?").
  4. Secondary: all other pairwise differences, per-month tables, per-site plots, AUCs. Report effect sizes with CIs, labelled exploratory.
  5. Inference method: site-level paired bootstrap (Q3), 2,000 resamples, fixed seed, percentile 95% CI.
- [Rec] **Multiple comparisons:** with 1–2 pre-specified primary comparisons, either no adjustment (one) or Holm over the two. For the ~10 possible pairwise comparisons among 5 models, don't run significance tests. Report paired-difference CIs and call them descriptive. If you must test them, use Holm (step-down Bonferroni; Holm 1979, [Scand. J. Statist. 6:65–70, JSTOR 4615733](https://www.jstor.org/stable/4615733), not fetched in this session). Holm is uniformly at least as powerful as plain Bonferroni and makes no extra assumptions.
- [Rec] McNemar/Cochran's Q assume independent test items. Here images are clustered within 39 sites, so treat McNemar as a sensitivity check at most. The site-level paired bootstrap is the primary comparison tool (already in plan line 206).
- [Rec] Terminology: per CLAIM 2024, call the 39-site evaluation "held-out-site testing" or "site-level external testing". Avoid "validation". Be clear that the sites come from the same data source and network (USGS gages), so it is not fully independent external data.
- [Rec] Fill in both checklists (TRIPOD+AI and CLAIM 2024) as a one-page appendix. Judges and reviewers read them as evidence of rigour.

### Gaps
- I could not open the official TRIPOD+AI checklist PDF or the CLAIM 2024 item table (PMC CAPTCHA). The item numbers quoted (9b, 12a, 21, 23a/b, 18c–f) come from the BMJ article text and secondary copies. The official CLAIM 2024 item numbers for "data partitions", "statistical measures of significance/uncertainty" and "ensembling" are not quoted here and need checking against the RSNA PDF ([doi:10.1148/ryai.240300](https://pubs.rsna.org/doi/10.1148/ryai.240300)).
- I did not fetch Holm 1979 or Dietterich 1998 directly. Both are cited through Raschka or from bibliographic knowledge.

---

## Q3. Confidence intervals with 62 positives and site clustering; paired comparisons; expected CI width

### Takeaway
Use a site-level (cluster) bootstrap: resample the 39 test sites with replacement and recompute pooled metrics. For model differences, apply the same resampled sites to both models (paired). Wilson intervals are fine for single proportions only if images are treated as independent, which they aren't, so treat them as a lower bound on width. Expect sensitivity CIs of roughly ±8–11 points and balanced-accuracy CIs of roughly ±6–8 points. Only fairly large model differences (about 8–10+ points of balanced accuracy, less if the models' errors are highly correlated) are likely to be clearly resolved.

### Cited Findings
- [Evidence] Field & Welsh (2007) studied bootstrap methods for one-way clustered data. Whether a bootstrap gives consistent variance estimates depends on the assumed model. The *cluster bootstrap* (resample whole clusters) is consistent under both the random-effect model and the transformation model, while the residual bootstrap is consistent only under the transformation model — [Field & Welsh 2007, JRSS-B 69(3):369–390, doi:10.1111/j.1467-9868.2007.00593.x](https://ideas.repec.org/a/bla/jorssb/v69y2007i3p369-390.html)
- [Evidence] Brown, Cai & DasGupta (2001) show the standard Wald interval for a binomial proportion behaves poorly and recommend the Wilson (score) interval or the equal-tailed Jeffreys interval for small n, with Agresti–Coull for larger n — [Brown, Cai, DasGupta 2001, Statistical Science 16(2):101–133, doi:10.1214/ss/1009213286](https://projecteuclid.org/euclid.ss/1009213286)
- [Evidence] Varoquaux (2018): with typical small samples, CV error bars are large, "around ±10% for 100 samples", and the standard error across CV folds "strongly underestimates" the real uncertainty — [Varoquaux 2018, NeuroImage 180:68–77, arXiv:1706.07581](https://arxiv.org/abs/1706.07581)
- [Evidence] Bates et al.: naive CV intervals undercover because fold accuracies are correlated (each point is used for training and testing) — [arXiv:2104.00673](https://arxiv.org/abs/2104.00673)
- [Evidence] Raschka Sec. 1.7 and abstract: normal-approximation CIs for holdout accuracy assume independent predictions. Bootstrapping is an alternative when computationally feasible — [Raschka 2018](https://arxiv.org/abs/1811.12808)
- [Evidence, project] The plan already states that site-level bootstrap is required, that paired differences should be bootstrapped on the same resampled sites, and that "Resampling individual images instead gives falsely narrow intervals, because images from one camera are correlated" — [`docs/plan.md` line 206](../../docs/plan.md)
- [Calc] Wilson 95% intervals, treating images as independent (best case):

  | Quantity | n | Observed | Wilson 95% CI | Width |
  |---|---|---|---|---|
  | Sensitivity (ice recall) | 62 | 0.69 (43/62) | 0.57–0.79 | 0.22 |
  | Sensitivity | 62 | 0.81 (50/62) | 0.69–0.89 | 0.19 |
  | Sensitivity | 62 | 0.90 (56/62) | 0.81–0.96 | 0.15 |
  | Specificity (open recall) | 147 | 0.80 | 0.73–0.86 | 0.13 |
  | Specificity | 147 | 0.90 | 0.84–0.94 | 0.10 |
  | Accuracy | 209 | 0.80 | 0.74–0.85 | 0.11 |

  Balanced accuracy ≈ (sens + spec)/2 with sens 0.80, spec 0.85 → SE ≈ 0.029 → 95% half-width ≈ ±0.058 under independence.
- [Calc] Clustering penalty, using the usual design-effect approximation DEFF = 1 + (m − 1)·ICC with mean cluster size m = 209/39 ≈ 5.4: ICC 0.05 → DEFF 1.22 (CI ~1.10× wider); ICC 0.10 → DEFF 1.44 (~1.20× wider); ICC 0.20 → DEFF 1.87 (~1.37× wider). So the site-bootstrap balanced-accuracy CI will plausibly be ±0.06–0.08. Ice images are probably concentrated in fewer sites, which makes it wider for sensitivity.

### Inferences
- [Rec] **Primary CI method:** percentile site bootstrap, B = 2,000, fixed seed, resampling the 39 sites with replacement and pooling all images of the drawn sites, then computing balanced accuracy / macro-F1 / sensitivity / specificity. Report the point estimate on the actual test set, not the bootstrap mean.
- [Rec] **Paired differences:** in each bootstrap replicate, compute metric(A) − metric(B) on the same resampled image set, and report the 95% percentile CI of the difference. This keeps the positive correlation between models' errors (they see the same hard images), which makes the paired CI narrower than the two separate CIs suggest. If the CI excludes 0, the difference is resolved at that level.
- [Rec] **Edge cases to handle in code:** some resamples may contain very few ice images (if ice is concentrated in a handful of sites). Guard against division by zero, use a stratified cluster bootstrap if needed (resample ice-bearing and ice-free sites separately), and report how many of the 39 sites contribute any ice image.
- [Rec] **Also report Wilson CIs** for sensitivity and specificity as a secondary, independence-assuming lower bound, and say so explicitly. If the site-bootstrap CI is much wider than Wilson, that itself shows the clustering matters.
- [Inference] Percentile cluster bootstrap with only 39 clusters (fewer with ice) may undercover slightly. A BCa interval or a leave-one-site-out jackknife can serve as a sensitivity check. The interval should be read as approximate.
- [Inference] Power: with 62 positives, a 5-point difference in balanced accuracy between two image models is unlikely to be resolved unless their predictions agree on almost everything else. Differences against the month-only baseline may be large enough to resolve. Plan the poster wording around "estimated difference [95% CI]", not "significant / not significant".

### Gaps
- I did not fetch Efron & Tibshirani (1993) or Davison & Hinkley (1997) directly. The BCa and percentile-bootstrap recommendations above are standard but not sourced in this session.
- No source was fetched on cluster-bootstrap undercoverage with few clusters (e.g., Cameron, Gelbach & Miller 2008), so that point stays an inference.
- The design-effect formula (Kish) is my own arithmetic with an assumed ICC. The real ICC of correctness within site is unknown until test (and should not be estimated from test to decide anything).

---

## Q4. What to do and report if test results disagree with dev results

### Takeaway
Don't re-tune, re-select or re-threshold. Report dev-CV and test numbers side by side with their own uncertainty, say whether the test CI overlaps the dev estimate, and discuss plausible causes (site/distribution shift, small-n noise, pessimistic or optimistic CV bias). If a genuine bug is found after unblinding, fix it, report both the original and corrected results, and flag it as a protocol deviation. Kaggle's private leaderboard and the TRIPOD+AI emphasis on protocols and CIs both point to this approach.

### Cited Findings
- [Evidence] Reusing the test set for selection or tuning produces optimistic estimates: "the test set leaks information" (Raschka Sec. 3) — [Raschka 2018](https://arxiv.org/abs/1811.12808); "knowledge about the test set can 'leak' into the model" — [scikit-learn](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Evidence] Selection on a noisy criterion overfits that criterion. The dev-CV winner's CV score is therefore optimistically biased as an estimate of its own performance (winner's curse), and the bias can match the size of between-algorithm differences — [Cawley & Talbot 2010](https://jmlr.org/papers/v11/cawley10a.html); [Varma & Simon 2006](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-7-91)
- [Evidence] Small-sample CV error bars are around ±10% at n ≈ 100, and fold SEs underestimate them, so a gap of several points between dev CV and test is within ordinary sampling noise — [Varoquaux 2018](https://arxiv.org/abs/1706.07581)
- [Evidence] Kaggle-style practice of a private, single-use test split: Roelofs et al. found the public-vs-private gap across 120 competitions small, i.e., disciplined single-use holdouts give reliable estimates — [Roelofs et al. 2019](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning)
- [Evidence] TRIPOD+AI requires evaluation data distinct from tuning data, representative of the target population, and reported with CIs (items 23a/23b on performance and cross-cluster heterogeneity), plus protocol/registration statements (18c/18d) — [Collins et al. 2024](https://www.bmj.com/content/385/bmj-2023-078378); item wording via [checklist copy](https://www.journalmetrics.org/tripod-ai-checklist)
- [Evidence, project] Plan G3: "Report honestly whichever model wins; no re-tuning on the test set" — [`docs/plan.md` line 262](../../docs/plan.md)

### Inferences
- [Rec] **Pre-write the interpretation rules** in the frozen protocol, e.g.: "If the primary model's test balanced accuracy CI includes its dev-CV estimate, we call dev and test consistent. If the ranking of models on test differs from dev, we report the test ranking with paired CIs and do not switch the primary model."
- [Rec] **Results table layout:** one row per model, with columns for dev group-CV mean (with a range or SD across folds, labelled as underestimating uncertainty per Varoquaux), test point estimate, test site-bootstrap 95% CI, and test − dev.
- [Rec] **Diagnostics allowed after unblinding (descriptive only, no model changes):** compare test vs dev distributions of month, latitude/FDD, ice prevalence and camera type; per-site accuracy dot plot (already planned); per-month confusion; failure gallery (a few false positives and false negatives with reasons). These explain a gap without exploiting test.
- [Rec] **Bug rule:** if a pipeline bug (e.g., wrong label join, wrong preprocessing) is found after the test run, fix it, re-run once, and report both the original and corrected numbers with a dated deviation note. Do not change models, C, threshold or features in that rerun. The existing README already records "honest pre-registration notes" and a test-size deviation, so keep using that format.
- [Inference] The most likely reasons for a dev/test gap here are (a) new sites with different camera angles or river widths (covariate shift), (b) a different month mix or ice prevalence (62/209 ≈ 30% ice; compare with dev prevalence), and (c) noise from about 39 clusters. Name these as hypotheses, not conclusions.

### Gaps
- I found no specific journal policy (beyond TRIPOD+AI/CLAIM reporting items) that prescribes what to do when held-out test disagrees with internal validation. The recommendations above are synthesis.
- Registered-report formats (e.g., journals that accept Stage-1 protocols) were not researched in this session.

---

## Q5. Should the 3 LP-FT seeds be averaged into one final model?

### Takeaway
Either is valid, but decide before the test run. The cleanest choice for a small study: report each seed's test metric plus the mean and range (this shows training randomness, which the plan says seeds are for), and name **one** pre-specified "LP-FT" entry for the primary/secondary comparisons. That entry should be the 3-seed probability-averaged ensemble only if dev CV also evaluated the ensemble. Otherwise use the per-seed mean of metrics.

### Cited Findings
- [Evidence] Deep ensembles: training several networks from different random initialisations and averaging their predictions is simple, parallelisable, and gives as-good-or-better accuracy and better uncertainty than approximate Bayesian NNs on the benchmarks studied — [Lakshminarayanan, Pritzel, Blundell, NeurIPS 2017](https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html)
- [Evidence] Later work cited in surveys found the ensemble advantage narrows once individual members are well calibrated (Rahaman & Thiery 2021, via secondary summary) — [search summary of survey arXiv:2607.28248](https://arxiv.org/pdf/2607.28248) (secondary, not verified)
- [Evidence, project] "Re-running with three seeds addresses training randomness" — [`docs/plan.md` line 206](../../docs/plan.md)
- [Evidence] Selecting the best of several seeds on any data and then reporting that seed's score is a form of selection on a noisy criterion — [Cawley & Talbot 2010](https://jmlr.org/papers/v11/cawley10a.html)

### Inferences
- [Rec] **Never pick the best seed by test score.** Picking the best seed by dev score is also discouraged, because seed choice is noise and the dev score would be biased by the selection.
- [Rec] Recommended LP-FT reporting on test:
  1. Per-seed test balanced accuracy and macro-F1 (3 numbers), plus mean and min–max: this is "seed variability".
  2. One pre-specified "LP-FT model" for comparisons. If dev CV reported the probability-averaged 3-seed ensemble, use the ensemble. If dev CV reported per-seed numbers only, use per-seed metrics averaged, and list the ensemble as an explicitly labelled post-hoc secondary.
  3. For paired site-bootstrap comparisons, the ensemble is easier: one prediction per image. With per-seed models, compute the paired difference for each seed and average within each bootstrap replicate.
- [Inference] With a 3-seed ensemble, the LP-FT entry has the advantage of averaging three models while the LR baselines are single deterministic fits. That's a fair comparison if stated, but note it in the methods.
- [Inference] Seed variance on dev (if available from the existing Phase 2 runs) tells you whether this matters. If the three seeds' dev balanced accuracies differ by less than 1–2 points, the choice will barely change conclusions relative to the ±6–8-point test CIs.

### Gaps
- I found no source specific to "seed ensemble vs single seed for final held-out reporting" in small applied studies. The recommendation is synthesis.
- I did not check whether Phase 2 dev results already include an ensembled LP-FT score. The coordinator should check `notebook.md` / the Phase 2 analysis outputs before freezing the protocol.

---

### Source list (all cited above)
- Collins GS et al. TRIPOD+AI. BMJ 2024;385:e078378 — https://www.bmj.com/content/385/bmj-2023-078378
- TRIPOD+AI checklist (secondary template host) — https://www.journalmetrics.org/tripod-ai-checklist
- Tejani AS et al. CLAIM 2024 Update. Radiol Artif Intell 2024 — https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031 ; https://pubs.rsna.org/doi/10.1148/ryai.240300 ; EQUATOR: https://www.equator-network.org/reporting-guidelines/checklist-for-artificial-intelligence-in-medical-imaging-claim-a-guide-for-authors-and-reviewers/
- Cawley GC, Talbot NLC. JMLR 2010;11:2079–2107 — https://jmlr.org/papers/v11/cawley10a.html
- Varma S, Simon R. BMC Bioinformatics 2006;7:91 — https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-7-91
- Raschka S. arXiv:1811.12808 (2018) — https://arxiv.org/abs/1811.12808
- Varoquaux G. NeuroImage 2018 (arXiv:1706.07581) — https://arxiv.org/abs/1706.07581
- Bates S, Hastie T, Tibshirani R. arXiv:2104.00673 — https://arxiv.org/abs/2104.00673
- scikit-learn Cross-validation guide — https://scikit-learn.org/stable/modules/cross_validation.html
- scikit-learn Decision-threshold tuning — https://scikit-learn.org/stable/modules/classification_threshold.html
- Field CA, Welsh AH. JRSS-B 2007;69(3):369–390 — https://ideas.repec.org/a/bla/jorssb/v69y2007i3p369-390.html
- Brown LD, Cai TT, DasGupta A. Statistical Science 2001;16(2) — https://projecteuclid.org/euclid.ss/1009213286
- Roelofs R et al. NeurIPS 2019 — https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning
- Lakshminarayanan B et al. NeurIPS 2017 — https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html
- Holm S. Scand J Stat 1979;6:65–70 (not fetched) — https://www.jstor.org/stable/4615733
- Fold-ensemble vs refit opinions: https://mindfulmodeler.substack.com/p/how-to-get-from-evaluation-to-final ; https://groups.google.com/g/maxent/c/ocS2lcKephA ; https://ueaeprints.uea.ac.uk/72158/1/MixingCAWPE.pdf
