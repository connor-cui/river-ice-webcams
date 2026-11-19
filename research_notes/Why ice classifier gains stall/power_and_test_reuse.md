# Statistical power, sample size and evaluation design for comparing two classifiers on small, clustered test sets, and test-set reuse

Scope note: literature research plus back-of-envelope arithmetic only. All "worked numbers" below were computed with a 40-line Python script (standard library only) from the project figures given in the brief (CIs, photo counts). No project data or models were touched. Formulas assume a two-sided alpha = 0.05 and 80% power (z_0.975 + z_0.80 = 1.960 + 0.842 = 2.802).

## Q1. Sample size and power for detecting a 0.01-0.03 difference between two paired classifiers

### Takeaway
For paired classifiers only the discordant images (one model right, the other wrong) carry information, so power depends on the difference, the discordant fraction, and the number of independent units, not on baseline accuracy as such. At ~0.94 accuracy, a 0.01 difference needs thousands of independent images, 0.02 needs roughly 800-2,000, and 0.03 needs roughly 350-900 (before any clustering penalty). The project's current test sets can reliably detect only differences of about 0.03-0.04 in balanced accuracy, so the observed +0.005 to +0.007 is far below the minimum detectable effect.

### Cited Findings
- McNemar's test is "the standard statistical test for comparing classifiers on paired data"; it uses only the off-diagonal (discordant) cells, chi^2 = (p10 - p01)^2 / (p10 + p01) — [Card et al. 2020, EMNLP, "With Little Power Comes Great Responsibility"](https://arxiv.org/abs/2010.06595)
- Card et al. parameterize power by three quantities: test-set size n, expected agreement rate Pa (both right or both wrong), and expected accuracy difference; baseline accuracy is not needed for McNemar power because the test ignores the diagonal — [Card et al. 2020](https://arxiv.org/abs/2010.06595) (Section 3.1 and Appendix C)
- Worked example in Card et al. Appendix C: n = 500, accuracy difference 0.02, agreement 0.90 (so 6% "only new model right", 4% "only old model right") gives power ~0.25 and a Type-M (exaggeration) factor of 1.9, i.e. significant results would on average overstate a true 0.02 gap as ~0.04; with n = 2,000 power is "nearly 80%" and Type-M factor ~1.1 — [Card et al. 2020](https://arxiv.org/abs/2010.06595)
- Card et al. Table 2 (minimum detectable effect at 80% power using a regression-predicted agreement rate): WNLI n=147 -> MDE 5.26 points; MRPC n=1,725 -> 1.62; SST-2 n=1,821 -> 1.02; RTE n=3,000 -> 1.23; QNLI n=5,463 -> 0.55; MNLI ~9,800 -> ~0.67; QQP n=390,965 -> 0.11. Typical reported gains on WNLI, MRPC, SST-2 (1.72, 0.63, 0.57 points) were well below the MDE — [Card et al. 2020](https://arxiv.org/abs/2010.06595)
- In a leave-one-out reanalysis of reported GLUE comparisons, only 46% of comparisons would have had adequate power and ~51% would have been significant — [Card et al. 2020](https://arxiv.org/abs/2010.06595)
- Their agreement regression on GLUE leaderboard pairs: expected overlap = 0.41 + 0.58·(min accuracy) − 0.47·(expected accuracy difference), R^2 = 0.966 over 270 pairs — [Card et al. 2020](https://arxiv.org/abs/2010.06595) (Appendix E.2.1). They used the exact unconditional McNemar test (Suissa & Shuster 1991) via the R package MESS, citing Fagerland et al. 2013 for its good properties — same source.
- Card et al. note that "for all cases examined in this paper, simulations take only minutes on a laptop" and released notebooks for power simulations — [Card et al. 2020](https://arxiv.org/abs/2010.06595)
- Card et al. recommend: run a power analysis before evaluating against a baseline; underpowered experiments "do not provide convincing evidence of progress"; choose test size by the minimum detectable effect; expand or retire under-powered test sets — [Card et al. 2020](https://arxiv.org/abs/2010.06595) (Section 6)
- Connor (1987) approximate sample size (number of pairs) for McNemar: n = [z_{α/2}·sqrt(p_d) + z_β·sqrt(p_d − δ^2)]^2 / δ^2, where p_d = p10 + p01 is the discordant fraction and δ = p10 − p01 is the accuracy difference. Citation: Connor RJ, Biometrics 43(1):207-211, 1987, doi 10.2307/2531961. Formula taken from secondary calculator documentation, not the original paper — [pwrss documentation](https://rdrr.io/cran/pwrss/man/proportions.mcnemar.html); [NIVEDI McNemar calculator](https://nivedi.res.in/Nadres_v2/sample_size_calculator/mcnemar.php)
- Dietterich (1998, Neural Computation 10:1895-1923): of five approximate tests, the difference-of-proportions test and the resampled paired t-test have high Type I error and "should never be used"; for algorithms that can be run only once, McNemar's test is the only test with acceptable Type I error; if algorithms can be run 10 times, the 5x2cv t-test is recommended (slightly more powerful than McNemar) — [Dietterich 1998 PDF](https://web.engr.oregonstate.edu/~tgd/publications/dietterich-approximate-statistical-tests-nc1998.pdf); Alpaydin (1999) proposed a combined 5x2cv F test with lower Type I error — [typeset.io copy](https://typeset.io/pdf/combined-5-2-cv-f-test-for-comparing-supervised-1wq8lejop3.pdf)
- Bouthillier et al. (2021, MLSys): for classification, test-set sampling noise is well modeled by a binomial (std = sqrt(τ(1−τ)/n)); "if errors are correlated, not i.i.d., the degrees of freedom are smaller and the distribution is wider"; bootstrapping the data was the single largest source of variance in their case studies, with weight initialization typically under 50% of it — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)
- Bouthillier et al.: this data-sampling variance "is not negligible compared to typical published improvements"; "improvements smaller than this variance observed on a given test set will not generalize" — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)
- Bouthillier et al.'s simulations: a single-point comparison (one train, one test) had ~10% false positives and ~75% false negatives; comparing averages over k = 50 runs against a typical-improvement threshold had <5% false positives but ~90% false negatives; their "probability of outperforming" criterion P(A>B) with threshold γ = 0.75 (plus bootstrap CI, requiring the lower bound > 0.5) had ~5% false positives and ~30% false negatives — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)
- Bouthillier et al. recommend randomizing as many sources of variation as possible (initialization, data splits, augmentation, hyperparameter search), using multiple data splits (out-of-bootstrap) rather than one fixed held-out set "to improve capacity of detecting small improvements", and reporting all methods within the significance bounds, not only the best — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)

### Worked numbers for this project (my arithmetic; formulas above)
Connor formula, number of independent image pairs for 80% power, accuracy difference δ, discordant fraction p_d (at 0.94 accuracy each model errs on ~6% of images, so p_d is somewhere between |δ| and ~0.12; two similar fine-tuned models plausibly sit at 0.03-0.08):

| p_d (discordant) | δ = 0.01 | δ = 0.02 | δ = 0.03 |
|---|---|---|---|
| 0.02 | 1,567 | 390 | – |
| 0.04 | 3,137 | 783 | 346 |
| 0.06 | 4,707 | 1,175 | 521 |
| 0.08 | 6,277 | 1,567 | 695 |
| 0.10 | 7,847 | 1,960 | 870 |

Cross-check: p_d = 0.10, δ = 0.02 gives 1,960, matching Card et al.'s "n = 2,000 gives nearly 80% power".

Balanced accuracy (BA = (sensitivity + specificity)/2). The BA difference is half the sum of the per-class accuracy differences, so its variance (i.i.d. approximation) is ≈ ¼·[p_d,ice / n_ice + p_d,water / n_water]. Because n_ice is small (62, 37, 21; 120 pooled), the ice class dominates the noise. Example: if the whole BA gain comes from ice recall, BA +0.02 means ice recall +0.04; with 8% discordance among ice photos, Connor gives ~390 ice photos; BA +0.01 (ice recall +0.02) needs ~1,560 ice photos. Pooled has 120.

Naive (i.i.d.) SE of the pooled BA difference (n_ice 120, n_water 453) for assumed discordance: p_d,ice 0.03 -> SE ≈ 0.008; 0.05 -> ≈ 0.011; 0.08 -> ≈ 0.013; 0.12 -> ≈ 0.016 (water discordance 0.01-0.04 barely matters).

Back-solving from the project's own bootstrap CIs (SE ≈ CI width / 3.92; MDE80 = 2.80·SE):

| Set | photos (ice) | implied SE | MDE at 80% power | power for true +0.01 | for +0.02 | for +0.028 | photos needed for +0.01 / +0.02 / +0.03 (same structure, scaled) |
|---|---|---|---|---|---|---|---|
| Locked test | 209 (62) | 0.0148 | 0.041 | 0.10 | 0.27 | 0.47 | ~3,600 / ~900 / ~400 |
| Pooled held-out | 573 (120) | 0.0097 | 0.027 | 0.18 | 0.54 | 0.82 | ~4,200 / ~1,060 / ~470 |
| Dev CV | 1,350 (286) | 0.0097 | 0.027 | 0.18 | 0.54 | 0.82 | (CV; not a fixed test set) |

The "photos needed" column assumes that more data comes with proportionally more site groups (SE scales as 1/sqrt(n)); if extra photos come from the same gages, the gain is much smaller (see Q2).

### Inferences
- The locked-test result (+0.005 [−0.022, +0.036]) and pooled result (+0.007 [−0.012, +0.026]) are "uninformative" rather than "no effect": both CIs include the dev-CV estimate of +0.028 except at the edge, and both include zero. A true effect of +0.01 would be detected only ~10-18% of the time on these sets.
- The dev-CV +0.028 was obtained on the data used to pick v2, so it is subject to winner's-curse/Type-M inflation (Card et al.'s point applied to selection); a plausible true effect is smaller, which makes the held-out power even lower.
- To claim a +0.01 BA improvement, the project would need on the order of 1,500+ independent ice photos from many new sites; +0.02-0.03 is reachable with ~400-1,000 photos (~80-250 ice) if they come from many new gages.
- Rather than a one-sided "is v2 better" test, a student can pre-state an equivalence/"practically negligible" margin (e.g., ±0.01) and report whether the CI excludes it (ROPE idea; see Q3 Benavoli).

### Gaps
- I could not read Connor (1987) itself; the formula is from calculator documentation (all three secondary sources agree algebraically).
- No source gives power formulas specifically for balanced accuracy; the variance decomposition above is my derivation (each class is an independent paired comparison; ignores the small δ^2 terms).
- Actual discordance rates for v1 vs v2 are unknown to me; the student should count them per class on dev CV (allowed) and plug them in.

## Q2. Clustered data: design effect, ICC, effective sample size; cluster bootstrap vs GEE/mixed models

### Takeaway
Photos from the same gage/site group are correlated, so the effective number of independent observations is n / [1 + (m − 1)·ICC], and power grows much faster by adding sites than by adding photos per site. A paired cluster bootstrap over site groups (what the project uses) is reasonable, but with ~30-40 groups and few ice-bearing groups it can under-cover; a cluster-level sign-flip permutation test, GEE with site clusters, or a logistic mixed model on correctness are laptop-feasible cross-checks.

### Cited Findings
- Design effect for equal-size clusters: DEFF = 1 + (m − 1)·ρ (m = cluster size, ρ = intracluster correlation); effective sample size = n / DEFF. Worked example: 1,500 people in 60 clusters of 25 with ICC 0.05 -> DEFF ≈ 2.2, ESS ≈ 682. For unequal cluster sizes, sources differ (Kish's weighted mean size Σm²/Σm vs. (1 + CV²)·m̄) — [DMAR design_effect docs](https://www.rdocumentation.org/packages/DMAR/versions/1.0.0/topics/design_effect); [metricgate design-effect explainer (secondary)](https://metricgate.com/blogs/design-effect-deff-clustered-surveys/)
- ICC compares within-cluster to between-cluster variance; ESS should be used for power in the design phase; "increasing the number of clusters enhances power more efficiently than does increasing the number of subjects within a cluster"; using simple-random-sample statistics on clustered data overestimates the effective sample size — [Killip, Mahfoud & Pearce 2004, Ann Fam Med 2(3):204-208](https://www.annfammed.org/content/2/3/204.full.pdf)
- Bouthillier et al.: correlated (non-i.i.d.) errors mean fewer effective degrees of freedom and a wider sampling distribution than the binomial predicts — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)
- Roelofs et al. flag one Kaggle competition whose ~4,000 test examples came from only 7 human subjects as effectively a small test set — an example of clustering collapsing effective size — [Roelofs et al. 2019, NeurIPS](https://papers.nips.cc/paper_files/paper/2019/file/ee39e503b6bedf0c98c388b7e8589aca-Paper.pdf)
- Cluster-robust inference with few clusters: standard asymptotic tests over-reject with few clusters (5-30); Cameron, Gelbach & Miller (2008) proposed cluster bootstrap-t / wild cluster bootstrap and tested examples with as few as 5 clusters — [Cameron, Gelbach & Miller 2008 (NBER WP t0344)](https://www.nber.org/papers/t0344.pdf); later work (MacKinnon & Webb) finds wild cluster bootstrap can badly under- or over-reject when very few clusters carry the "treatment" — [MacKinnon & Webb, Queen's QED WP 1315](https://ageconsearch.umn.edu/record/274640/files/qed_wp_1315.pdf)
- Clustered AUC: Obuchowski (1997, Biometrics 53:567-578) extends DeLong's structural-components method to clustered ROC data (two correlated AUCs on the same clustered cases), borrowing design-effect ideas from Rao & Scott; it is implemented in the R package clusteredROC (example: two readers, 65 arteries from 36 patients, AUC difference 0.0014, SE 0.0066, p = 0.83) — [clusteredROC help, Cleveland Clinic](https://www.lerner.ccf.org/quantitative-health/documents/clusteredROC_help.pdf); [Obuchowski clustered AUC calculator (secondary)](https://metricgate.com/calculator/obuchowski-clustered-roc)
- Mixed models on item-level correctness: binomial GLMM with logit link (lme4 glmer), model as fixed effect, random intercept per item, with Wilcoxon/Friedman as nonparametric backups, is an established pattern in recent model-evaluation papers; NIST AI 800-3 (Feb 2026) argues GLMMs estimate generalized benchmark accuracy while quantifying uncertainty more efficiently — [NIST AI 800-3](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.800-3.pdf) (via search summary; full text not read)

### Worked numbers (my arithmetic)
- Locked test: 209 photos / 39 gages ≈ 5.4 photos per gage (fewer, larger units after 10-km grouping). With ICC 0.2 for "model correctness differences", DEFF ≈ 1 + 4.4·0.2 ≈ 1.9 -> effective n ≈ 110; ICC 0.5 -> DEFF ≈ 3.2 -> effective n ≈ 65. Ice photos are probably concentrated in fewer groups, so the effective ice count may be a few dozen.
- The student can estimate the realized DEFF directly: DEFF ≈ (cluster-bootstrap SE / naive image-level bootstrap SE)^2 for the same BA difference. Multiply any i.i.d. sample size from Q1 by this DEFF.
- Pooled vs dev: pooled (573 photos) and dev CV (1,350 photos) give the same implied SE (0.0097). If sites per photo were similar, one would expect pooled SE ≈ 1.5x dev SE; equality suggests either fewer discordant pairs on held-out data or different clustering structure (not resolvable from the numbers given).

### Inferences
- Methods, ranked for this project (all run in seconds on a laptop with numpy/pandas/statsmodels):
  1. Paired cluster bootstrap over site groups (current method): fine as primary; report the number of site groups and the number containing ice. With <~30 ice-bearing groups the percentile interval may be too narrow; a BCa or bootstrap-t interval, or more resamples (10,000), is cheap.
  2. Cluster sign-flip (permutation) test: compute per-group sums of the paired per-class correctness differences, randomly flip the sign of each group's contribution (equivalent to swapping model labels within a group), recompute the BA difference; exact under the null of exchangeable models and does not need many clusters.
  3. GEE (logistic, exchangeable working correlation, cluster = site group) on image-level correctness with terms model × class; gives a sandwich-SE test of the model effect within each class. Same few-cluster caveat.
  4. GLMM: correct ~ model × class + (1 | site group) + (1 | image); the image random intercept captures pairing. Harder to map back to BA but useful as a sensitivity check.
- More sites beat more photos per site: per Killip et al., power for new data collection should be planned in number of independent site groups (and ice-bearing groups), not photo count.

### Gaps
- I found no paper on cluster-bootstrap coverage specifically for paired classifier comparisons with ~30-40 clusters; the few-clusters evidence comes from econometrics regression settings.
- No published ICC values for webcam-site correctness exist that I could find; must be estimated from the project's own data.
- Did not verify Field & Welsh (2007) or other clustered-bootstrap theory papers directly.

## Q3. Metrics with more power than thresholded balanced accuracy

### Takeaway
Thresholded accuracy/BA throws away information: an image only counts if it crosses 0.5, so most probability changes are invisible. Paired tests on per-image continuous scores (log loss, Brier, probability of the true class) or a paired (clustered) AUC comparison generally use more of the data, but they measure different things (calibration and ranking), so the choice must be stated before looking at test data, and a gain in log loss does not by itself show a gain in BA at 0.5.

### Cited Findings
- Accuracy is a "discontinuous scoring rule": moving one prediction across the threshold changes accuracy by a full 1/N; it is "not a strictly proper scoring rule"; Harrell calls log-likelihood "the gold standard" and prefers the Brier score for interpretability, also recommending the c-index (AUC) and smooth calibration curves. In his 400-subject simulation, likelihood-ratio chi-square and c-index flagged age and sex as important while accuracy was highest when sex was ignored — [Harrell, "Damage Caused by Classification Accuracy and Other Discontinuous Improper Accuracy Scoring Rules"](https://www.fharrell.com/post/class-damage/)
- Brier score and log loss are strictly proper; accuracy is not; log loss is unbounded for confident errors while Brier is bounded (less sensitive to a few extreme mistakes) — [metricgate scoring-rule comparison (secondary)](https://metricgate.com/docs/scoring-rule-comparison-proper/)
- Paired AUC comparison: DeLong, DeLong & Clarke-Pearson (1988, Biometrics 44:837-845) nonparametric test for correlated ROC curves; Sun & Xu (2014, IEEE Signal Processing Letters 21(11):1389-1393) give a fast algorithm; pROC uses it by default since version 1.9 — [pROC manual](https://cran.csiro.au/web/packages/pROC/refman/pROC.html); [Sun & Xu 2014](https://ieeexplore.ieee.org/document/6851192); Python implementations exist — [agartland delong_auc.py](https://github.com/agartland/utils/blob/master/delong_auc.py). Clustered version: Obuchowski 1997 (see Q2).
- Caution on AUC tests: for nested risk models, testing improvement via AUC differences is "extremely conservative" with low power compared with the likelihood-ratio test, and estimation of the improvement is more important than testing — [Pepe, Kerr, Longton & Wang 2013, Stat Med 32(9)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3625503) (applies to nested regression models; only loosely transferable to two separately trained CNNs)
- Card et al. note that metrics other than accuracy require their own power simulation (they did BLEU: 2,000-sentence MT test sets have ~75% power for a 1-BLEU difference) — [Card et al. 2020](https://arxiv.org/abs/2010.06595)
- I found no source directly quantifying that Brier/log loss tests have more power than accuracy for classifier comparison (search summary explicitly found none).

### Inferences
- Practical options, in order of how much they keep the BA story intact:
  1. Paired per-image difference in log loss or Brier score, class-weighted (average within ice and within water, then average the two, mirroring BA), tested with the same cluster bootstrap / sign-flip. Every image contributes, not only discordant ones.
  2. Paired clustered AUC difference (threshold-free ranking quality).
  3. Thresholded BA at 0.5 as the decision-relevant metric.
- Cons: log loss can be dominated by a few confidently wrong photos (e.g., snow-covered banks); a model can improve log loss through calibration alone without changing any 0.5 decision; AUC ignores the fixed threshold the project actually uses. A continuous-metric win is evidence that the models differ, not that BA at 0.5 improved.
- The power gain is checkable on dev CV only (where looking is allowed): compute the bootstrap z-score (estimate/SE) for BA vs class-weighted log loss vs Brier for the v1-v2 difference.

### Gaps
- No primary study found that compares the statistical power of accuracy vs Brier vs log loss for paired classifier comparison; the claim rests on the discontinuity argument (Harrell) and would need simulation.

## Q4. Test-set reuse, adaptive overfitting, forking paths, pre-registration

### Takeaway
The theory says each data-dependent look at a holdout leaks information and can bias it (Dwork et al.); empirically, large benchmarks (ImageNet, CIFAR-10, 100+ Kaggle competitions) show little adaptive overfitting, but the exceptions are small or non-i.i.d. test sets of about this project's size. For a 209-photo test set looked at 2-3 times, the bigger risk is not leaderboard-style overfitting but forking paths: choosing which metric, subset or comparison to emphasize after seeing results.

### Cited Findings
- Dwork et al. (Science 2015; arXiv 1506.02629, "Generalization in adaptive data analysis and holdout reuse"): reusing a standard holdout adaptively can overfit; Thresholdout answers queries with the training-set value unless it differs from the holdout value by more than a noisy threshold, charging an "overfitting budget" B each time; the number of queries it can answer is "exponential in n as long as the number of times that the analyst overfits is at most quadratic in n"; their synthetic experiment (feature selection checked against the holdout) shows standard holdout reuse producing spurious accuracy even with no signal — [Dwork et al. 2015](https://arxiv.org/abs/1506.02629)
- Blum & Hardt (ICML 2015) "The Ladder": leaderboard mechanism that only reports a new score when it improves by a meaningful step, with guarantees under fully adaptive use — [Blum & Hardt 2015](https://proceedings.mlr.press/v37/blum15.html); a 2016 follow-up reports a Ladder vulnerability that induces severe leaderboard overfitting when the sample size is small — [ar5iv 1607.00091](https://ar5iv.arxiv.org/html/1607.00091)
- Recht et al. (ICML 2019) rebuilt CIFAR-10 and ImageNet test sets: accuracy dropped 3-15% (CIFAR-10) and 11-14% (ImageNet), but the drops were attributed not to adaptivity but to the new images being slightly "harder"; accuracy gains on the original test sets translated to larger gains on the new ones — [Recht et al. 2019](https://arxiv.org/abs/1902.10811)
- Roelofs et al. (NeurIPS 2019), 120 Kaggle competitions: "little evidence of substantial overfitting"; effect sizes of potential overfitting "typically small (e.g., less than 1% classification accuracy)"; outlier competitions had non-i.i.d. splits or "(effectively) small test sets", including private test sets of size 209 and 100 and a public test set of 90; "at least 10,000 examples is a reasonable minimum test set size to protect against adaptive overfitting" (their tentative recommendation) — [Roelofs et al. 2019](https://papers.nips.cc/paper_files/paper/2019/file/ee39e503b6bedf0c98c388b7e8589aca-Paper.pdf)
- Gelman & Loken, "The garden of forking paths": researcher degrees of freedom can create a multiple-comparisons problem "even in settings where researchers perform only a single analysis", because the analysis chosen depends on the data; multiverse analysis (Steegen et al. 2016) maps all reasonable analysis paths — [Gelman & Loken (Columbia PDF via Wikipedia summary)](https://en.wikipedia.org/wiki/Forking_paths_problem)
- Pre-registration in ML: NeurIPS 2020 and 2021 workshops (Bertinetto, Henriques, Albanie et al.) ran a pilot in which papers were reviewed on the experimental protocol before results existed, to counter benchmark-chasing and the omission of negative results; proceedings PMLR vol. 148 and 181 — [NeurIPS 2020 workshop](https://neurips.cc/virtual/2020/workshop/16158); [PMLR v148](https://proceedings.mlr.press/v148/bertinetto21a.html)
- Benavoli, Corani, Demšar & Zaffalon (JMLR 2017) argue ML should move from null-hypothesis tests to Bayesian analysis of classifier differences (Bayesian correlated t-test, signed-rank) — [JMLR v18 16-305](https://jmlr.org/papers/v18/16-305.html); the scmamp implementation uses a region of practical equivalence, e.g. [−0.01, 0.01] for accuracy — [scmamp vignette](https://rdrr.io/github/b0rxa/scmamp/f/vignettes/Bayesian_analysis_of_the_differences.Rmd)
- Bouthillier et al. recommend highlighting all methods within the significance bounds, not only the best one — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)

### Inferences
- Two different problems for this project:
  - Adaptive overfitting (model changed in response to test scores): with 2-3 looks and no tuning on test results, expected bias is likely small, but the test set is in the size range Roelofs et al. flag as fragile. If any design choice after a look was influenced by test results, the test set is no longer a clean confirmatory set.
  - Forking paths (many metrics compared after the fact): this inflates the chance that some metric looks "significant". Those comparisons should be labelled exploratory; the confirmatory claim stays with the single pre-specified primary metric (BA at 0.5) and its CI. If several post-hoc metrics are reported, a Holm/Bonferroni correction or simply presenting all of them (multiverse style) is honest.
- How to treat an already-viewed test set: report its results with the viewing history ("looked at 3 times; no model changes made after looks 2-3" or whatever is true), stop using it for any decisions, and treat a never-viewed future set as the only confirmatory test. A dated, committed analysis plan (the project's 2026-27 plan amendment is this kind of document) is a student-scale pre-registration.

### Gaps
- No empirical study found on adaptive overfitting for test sets of a few hundred images viewed a handful of times; the evidence base is large benchmarks and Kaggle.
- I did not read Gelman & Loken's PDF directly (Wikipedia/search summary only).

## Q5. Practical designs so real improvements can be shown without reuse bias

### Takeaway
The most effective lever is more independent sites, especially ice-bearing ones, collected and locked before modeling; combine that with one pre-registered primary metric, a minimum-detectable-effect calculation done on dev data first, and confirmatory testing on a set used once (or in pre-planned stages).

### Cited Findings
- Power analysis before evaluation; choose test-set size from the minimum detectable effect; underpowered comparisons should not be run as confirmatory — [Card et al. 2020](https://arxiv.org/abs/2010.06595)
- Use multiple random splits / out-of-bootstrap and randomize seeds and hyperparameter search to compare pipelines with more power; a probability-of-improvement criterion (γ = 0.75) balances false positives (~5%) and false negatives (~30%) better than single-split comparisons — [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)
- More clusters, not more subjects per cluster, raises power most efficiently — [Killip et al. 2004](https://www.annfammed.org/content/2/3/204.full.pdf)
- For algorithms that can be retrained ~10 times, 5x2cv is preferred over single-run McNemar — [Dietterich 1998](https://web.engr.oregonstate.edu/~tgd/publications/dietterich-approximate-statistical-tests-nc1998.pdf)
- Thresholdout / Ladder offer reusable-holdout mechanisms with limited budgets — [Dwork et al. 2015](https://arxiv.org/abs/1506.02629); [Blum & Hardt 2015](https://proceedings.mlr.press/v37/blum15.html)
- Pre-registration (protocol fixed before results) as a publication model — [NeurIPS 2020 pre-registration workshop](https://neurips.cc/virtual/2020/workshop/16158)

### Inferences (concrete design for a student, all laptop-scale)
1. Power first, on dev data only: count per-class discordant pairs for v1 vs v2 in dev CV, estimate DEFF (cluster vs naive bootstrap SE), and compute how many new site groups and ice photos are needed for the smallest improvement worth claiming. From the table in Q1, +0.02 BA needs ~1,000 photos with ~200+ ice at today's structure; +0.03 needs ~450-500.
2. Collect a new, larger, never-viewed test set: many new gages (outside the 10-km groups already used), deliberately oversampling ice-season photos so n_ice is not the bottleneck (BA is prevalence-independent, so oversampling ice does not bias it). Label it, freeze it with a hash/commit before running any model.
3. One primary metric and one primary comparison, written down and committed: e.g., "BA at 0.5, v2 − v1, paired cluster bootstrap 95% CI, claim improvement only if lower bound > 0". Secondary metrics (open-water recall, log loss, AUC) listed in advance and labelled secondary.
4. Staged/sequential option: if data arrive in batches (e.g., by month), pre-specify an interim look with a strict alpha split (e.g., test at the interim only with a much stricter threshold and keep most alpha for the final look). This avoids "peeking until significant". (Standard group-sequential designs such as O'Brien-Fleming are the clinical-trial template; not sourced here — see Gaps.)
5. Blocking by site: keep comparisons paired at image level and grouped at site level (already done); report per-site-group differences in a plot so readers see whether the gain is broad or driven by one or two sites.
6. Report negative/uninformative results honestly with MDE: "With 209 photos (62 ice) from 39 gages, the minimum detectable BA difference at 80% power is ~0.04; the observed +0.005 [−0.022, +0.036] cannot distinguish no gain from a gain of the size seen in development."
7. If a test set has been viewed, demote it to "secondary validation" and say so; do not combine it with the new set for the confirmatory test unless that pooling was pre-specified.

### Gaps
- Group-sequential/alpha-spending designs (O'Brien & Fleming 1979; Pocock 1977; Lan-DeMets) were not researched in this pass; no source cited here for their exact boundaries.
- No source found on how much oversampling ice affects cluster-level variance; worth checking by simulation on dev data.
- I did not find clinical-trial references for clustered paired binary outcomes beyond Connor 1987 (via secondary sources) and Obuchowski 1997.
