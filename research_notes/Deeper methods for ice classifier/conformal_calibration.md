# Conformal prediction, selective classification and calibration for a site-shifted binary ice classifier

Setting recap (from the assignment, not from sources): logistic-regression probe on frozen DINOv2/SigLIP embeddings; dev set 1,350 photos (286 ice) from about 246 gages in 5 site-grouped CV folds; held-out sets of 209, 256 and 108 photos; about 8% of ice labels wrong; a margin-based review flag catches about 44% of errors while flagging 8% of photos. Photos within a camera are correlated, so the site is the exchangeable unit.

Note on sourcing: claims marked "[fetched]" were checked against the paper's abstract or HTML page during this research. Claims marked "[known, not re-fetched]" are standard results cited from prior knowledge, with the canonical link given; verify the exact theorem wording before quoting it in a paper. Numbers marked "[computed]" are illustrative calculations I ran in Python (exact binomial and Beta formulas). They are not taken from any source.

## 1. Split, cross- and Mondrian conformal for binary classification; what breaks under camera shift; results for grouped data

### Takeaway
Split conformal gives marginal coverage of at least 1−α only if calibration and test points are exchangeable. Mondrian (class- or group-conditional) conformal gives the same guarantee within each class or group. CV+ and cross-conformal give a weaker 1−2α floor. With cameras, photo-level exchangeability fails. The defensible fix is to treat sites as the exchangeable unit: either sample one photo per site (Dunn et al.) or use the hierarchical exchangeability results of Lee, Barber and Willett. Coverage on new cameras degrades by an amount bounded by a total-variation term (Barber et al. 2023), and that term cannot be estimated from the data. Empirical per-site coverage on held-out gages is the only honest evidence.

### Cited Findings
- **Split (inductive) conformal.** Guarantee: P(Y ∈ C(X)) ≥ 1−α, marginal over the calibration draw and the test point, under exchangeability. Coverage conditional on the calibration set is random, distributed Beta(n+1−l, l) with l = ⌊(n+1)α⌋. — [Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction..." arXiv 2107.07511](https://arxiv.org/abs/2107.07511) [known, not re-fetched]
- [computed] Using that Beta law at α = 0.05: n = 100 gives mean coverage 0.950 with SD 0.022; n = 246 gives SD 0.014; n = 1,350 gives SD 0.006. If sites were the effective unit (n ≈ 246), coverage would vary by about ±1.4 points from one calibration draw to the next.
- **Mondrian / class-conditional conformal** runs the quantile separately within each label (or category) and gives per-category validity. Vovk introduced the idea; the standard reference is Vovk 2012. — [Vovk, "Conditional validity of inductive conformal predictors," ACML 2012 / arXiv 1209.2673](https://arxiv.org/abs/1209.2673) [known, not re-fetched]
- **Class-conditional conformal with scarce data.** Classwise calibration splits the data until "very few calibration examples" remain per class, and the resulting sets get large. Ding et al. propose clustering classes with similar score distributions. With an oracle clustering in which scores are exchangeable within each cluster, the method gives class-conditional coverage. Published at NeurIPS 2023. — [Ding, Angelopoulos, Bates, Jordan, Tibshirani, arXiv 2306.09335](https://arxiv.org/abs/2306.09335) [fetched via search snippets]
- **Group-conditional coverage over a finite collection of groups.** "Given a collection of subgroups, our prediction sets guarantee coverage over each group." The guarantee is exact in finite samples over a finite-dimensional class of covariate shifts, and the method plugs into split-conformal pipelines. — [Gibbs, Cherian, Candès, "Conformal Prediction With Conditional Guarantees," arXiv 2305.12616](https://arxiv.org/abs/2305.12616) [fetched]
- **Jackknife+ / CV+.** Jackknife+ coverage is at least 1−2α under exchangeability alone, and the factor 2 cannot be removed in the worst case. The K-fold CV+ bound is reported as ≥ 1−2α−√(2/n). Annals of Statistics 49(1), 2021. — [Barber, Candès, Ramdas, Tibshirani, "Predictive inference with the jackknife+"](https://arxiv.org/abs/1905.02928); CV+ form quoted in [arXiv 2205.03647](https://arxiv.org/abs/2205.03647) [fetched via search snippets]
- **Cross-conformal predictors** (Vovk) pool p-values across folds. They are valid empirically, but the formal guarantee is weaker, with up to roughly a factor 2 in α. — [Vovk, "Cross-conformal predictors," arXiv 1208.0806](https://arxiv.org/abs/1208.0806) [known, not re-fetched]
- **Beyond exchangeability.** For nonexchangeable split or full conformal with fixed weights w_i, coverage is at least 1 − α − Σ w̃_i · d_TV(R(Z), R(Z^i)). Here w̃_i = w_i/(Σw + 1), and R are residual (score) vectors, with Z^i the data after swapping point i and the test point. The raw-data version d_TV(Z, Z^i) is a looser corollary. — [Barber, Candès, Ramdas, Tibshirani, "Conformal prediction beyond exchangeability," arXiv 2202.13415](https://arxiv.org/abs/2202.13415) (theorem text read from the [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2202.13415)) [fetched]. I believe the published version appeared in the Annals of Statistics in 2023; the page I read did not confirm the venue.
- **Weighted conformal under covariate shift.** Calibration scores are reweighted by the likelihood ratio dP_test(x)/dP_cal(x), and the method is exact if that ratio is known. — [Tibshirani, Barber, Candès, Ramdas, "Conformal Prediction Under Covariate Shift," NeurIPS 2019, arXiv 1904.06019](https://arxiv.org/abs/1904.06019) [known, not re-fetched]
- **Two-layer hierarchical models (Dunn, Wasserman, Ramdas).** Groups come from distinct distributions, so plain exchangeability fails. The paper offers three methods. CDF pooling gives asymptotic coverage and is recommended for its balance of coverage and set size. Single subsampling and repeated subsampling (draw one observation per group) give finite-sample guarantees, and repeated subsampling is recommended when a guarantee is needed. Published in JASA 118(544):2491–2502, 2023. — [Dunn, Wasserman, Ramdas, arXiv 1809.07441](https://arxiv.org/abs/1809.07441); [RePEc record](https://ideas.repec.org/a/taf/jnlasa/v118y2023i544p2491-2502.html) [fetched via search snippets]
- **Hierarchical exchangeability (Lee, Barber, Willett).** The paper derives a hierarchical form of exchangeability that extends conformal prediction and jackknife+ to grouped data, with marginal coverage. With independent repeated measurements it gives a stronger "second-moment coverage," which controls conditional miscoverage better. The cost is wider sets when the model is poorly calibrated, and very mild when it is accurate. arXiv preprint, v4 August 2025. — [Lee, Barber, Willett, "Distribution-free inference with hierarchical data," arXiv 2306.06342](https://arxiv.org/abs/2306.06342) [fetched]
- **Symmetry-based framework.** Predictive inference under general distributional symmetries (clustered and network data) compares favorably to standard conformal and to Dunn et al. — [SymmPI, arXiv 2312.16160](https://arxiv.org/abs/2312.16160) [search snippet only]
- **Applied geospatial evidence.**
  - Localized/multi-source conformal under geographic shift on FMoW reached about 88.6% overall coverage at a 90% target. — [arXiv 2609.14531](https://arxiv.org/pdf/2609.14531) [search snippet only]
  - Land-cover conformal with local (regional) calibration was argued to beat global calibration for uncertainty maps. — [Valle et al., NSF PAR 10581474](https://par.nsf.gov/servlets/purl/10581474) [search snippet only]
  - A thesis on hyperspectral mineral mapping found that standard conformal under shift produced many empty sets: 22.9% of pixels at 95% nominal coverage. — [Politecnico di Milano thesis 2026](https://www.politesi.polimi.it/retrieve/bbffbd57-5530-4cac-8f89-5e8d68434966/2026_03_Bernardini_Tesi.pdf) [search snippet only]

### Inferences
- **What a binary conformal set means here.** For a binary problem, the set is {ice}, {water}, {ice, water} or ∅. The {ice, water} set is an abstention. So binary conformal is selective classification with a threshold chosen to hit a coverage target, and it adds little beyond the existing margin flag except a coverage guarantee and a principled threshold.
- **What fails with cameras.**
  - If calibration photos and test photos share cameras, the scores are correlated. Coverage holds marginally, but its variance is much larger than the Beta law above implies (effective n is closer to the number of sites).
  - If test cameras are new, exchangeability holds only at the site level, and only if dev and held-out gages are draws from the same population of gages.
  - The held-out "other winters" set breaks even that, because it is a temporal shift and Barber's TV term is nonzero and unknown.
- **The right claim is site-level.** "If the new gage is exchangeable with dev gages, then coverage is ≥ 1−α averaged over gages and photos." Getting a guarantee requires one-photo-per-site subsampling (Dunn et al.) or the Lee/Barber/Willett hierarchical construction. Pooled photo-level split conformal on out-of-fold scores is a reasonable approximation when the model is fit without the test site, which is what the site-grouped CV folds give, but it is not a theorem.
- **Class-conditional (Mondrian by label) is the most important variant.** Ice is the minority (21%) and the class whose labels are noisy. The marginal guarantee can hide under-coverage of ice. With 286 ice photos (perhaps 60–100 sites with ice, unknown), per-class quantiles are feasible. Group-conditional by camera is not, because there are too few photos per site; Gibbs et al. over coarse groups (region, camera model, night/day) would be the feasible version.
- **Weighted conformal (Tibshirani 2019) is a poor fit.** Embedding-space density ratios estimated from about 1,350 points in hundreds of dimensions are unreliable, and camera shift is not pure covariate shift, since label noise and annotation conventions differ by site.

### Gaps
- No paper found that evaluates conformal specifically on fixed-camera (webcam / camera-trap) imagery with leave-site-out calibration. The closest are the geospatial papers above.
- I did not verify whether Lee, Barber and Willett or SymmPI have been published in a peer-reviewed venue as of late 2026.
- Couldn't confirm the exact CV+ bound wording in the published Annals version.

## 2. Conformal risk control and Learn-then-Test for choosing an abstention threshold

### Takeaway
Conformal risk control (CRC) bounds the expected value of a monotone loss and does not fit selective error, which is not monotone in the threshold. Learn-then-Test (LTT) and its predecessor SGR (Geifman & El-Yaniv) give a high-probability bound P(selective risk ≤ α) ≥ 1−δ through binomial tests on the accepted subsample. With about 1,000 accepted photos and true selective error around 3%, the Clopper–Pearson upper bound sits about 1 point above the empirical rate, but only if photos are independent. Clustering by site can easily double or triple that margin.

### Cited Findings
- **CRC.** It controls "the expected value of any monotone loss function," tight up to O(1/n). The guarantee is in expectation, not high-probability. arXiv 2208.02814 (v4 June 2025). I believe it appeared at ICLR 2024; the arXiv page lists no venue. The known bound form is E[L] ≤ (n/(n+1))·α + B/(n+1), with B the loss bound. — [Angelopoulos, Bates, Fisch, Lei, Schuster, "Conformal Risk Control"](https://arxiv.org/abs/2208.02814) [fetched abstract; bound form known, not re-fetched]
- **LTT.**
  - Idea: "learn a base model and then test which parameter values lead to risk control." Each threshold λ is turned into a p-value with an exact binomial tail bound, then family-wise error is controlled (e.g. fixed-sequence testing), giving P(R(λ̂) ≤ α) ≥ 1−δ.
  - Selective classification is an explicit example: predict when confidence ≥ λ, abstain otherwise, with risk measured on the non-abstained points. In their ImageNet experiment they drop λ with fewer than 25 predictions. ICML 2022 talk.
  - — [Angelopoulos, Bates, Candès, Jordan, Lei, arXiv 2110.01052](https://arxiv.org/abs/2110.01052) [fetched via search snippets]
- **SGR (Selection with Guaranteed Risk).**
  - Given a classifier, a target risk r* and confidence δ, it outputs a threshold such that selective test risk ≤ r* with probability ≥ 1−δ.
  - It uses a numerical binomial (Clopper–Pearson-type) bound, which the paper calls the tightest possible in the setting, and binary-searches at most ⌈log₂ m⌉ thresholds with δ/⌈log₂ m⌉ per step.
  - Reported result: 2% top-5 error at about 53.5% coverage on ImageNet with VGG-16.
  - — [Geifman & El-Yaniv, "Selective Classification for Deep Neural Networks," NeurIPS 2017, arXiv 1705.08500](https://arxiv.org/abs/1705.08500) [fetched via search snippets]
- **Selective error is non-monotone.** Non-monotone losses need LTT or extensions rather than CRC. — [Conformal Risk Control for Non-Monotonic Losses, arXiv 2602.20151](https://arxiv.org/pdf/2602.20151) [title from search only]
- [computed] Exact one-sided 95% Clopper–Pearson upper bounds:

  | Accepted photos | Errors | Empirical rate | 95% upper bound |
  |---|---|---|---|
  | 1,242 | 38 | 3.06% | 3.99% |
  | 1,242 | 25 | 2.01% | 2.80% |
  | 300 (effective n with design effect ≈ 4) | 9 | 3.0% | 5.18% |
  | 209 | 7 | 3.35% | 6.20% |
  | 256 | 8 | 3.12% | 5.57% |
  | 108 | 4 | 3.70% | 8.27% |

### Inferences
- **Recommended tool for choosing the review threshold: LTT/SGR with fixed-sequence testing over a descending grid of margin thresholds.** Calibrate on dev out-of-fold scores and test on held-out sets. Example target: "selective error ≤ 5% with δ = 0.1."
- **Make the binomial test cluster-aware.** Either:
  - (a) compute the p-value on site-level aggregates, for example a one-photo-per-site subsample repeated and combined, following the Dunn et al. idea; or
  - (b) use a cluster bootstrap or design-effect-adjusted effective n, which is a heuristic and loses the formal guarantee; or
  - (c) treat sites as the units and apply a bound on the mean of bounded site-level error rates (Hoeffding or Bentkus with n = number of sites). This is valid if sites are exchangeable but very loose with about 246 sites. A Hoeffding 1−δ half-width of sqrt(log(1/δ)/(2n)) at n = 246 and δ = 0.1 is about 0.068, which is useless for a 5% target. The general Hoeffding formula is standard; this specific number is my calculation.
- **Option (c) shows the core tension:** honest site-level guarantees are too loose at this sample size. So the paper should report photo-level LTT bounds clearly labelled as assuming independence, plus a cluster-bootstrap sensitivity analysis.
- **The ~8% ice label noise biases measured selective error.** Some "errors" are label errors. The threshold certified against noisy labels therefore controls disagreement with noisy labels, not true error (see section 4).
- CRC suits monotone targets such as a "false-negative rate on ice ≤ x" style constraint (miss rate for ice as the set shrinks). It is not the natural fit for selective error.

### Gaps
- No source found that quantifies LTT/SGR behavior under clustered (non-i.i.d.) calibration data. Cluster-aware LTT appears to be unaddressed in the literature I found.
- Did not verify the CRC publication venue.

## 3. Selective classification metrics: risk–coverage, AURC vs AUGRC, working-point selective risk

### Takeaway
Report (1) the risk–coverage curve, (2) AUGRC (Traub et al., NeurIPS 2024) rather than AURC as the threshold-free summary, and (3) selective risk and coverage at the operational working point (the 8% review budget), each with cluster-bootstrap confidence intervals. Also report the fraction of errors caught within the review budget, which is the existing "44% of errors in 8% of photos" number.

### Cited Findings
- Traub et al. define 5 requirements for multi-threshold selective classification metrics (task alignment, interpretability, flexibility) and show current approaches fail them. — [Traub et al., "Overcoming Common Flaws in the Evaluation of Selective Classification Systems," NeurIPS 2024 (spotlight), arXiv 2407.01032](https://arxiv.org/abs/2407.01032) [fetched via search snippets]
- AURC is "based on Selective Risk, a concept for working point evaluation that is not suitable for aggregation over rejection thresholds." — same source
- AUGRC "can be directly interpreted as the average risk of undetected failures." It changes metric rankings substantially on 5 of 6 datasets (13 confidence scoring functions), and adds no compute overhead over AURC. The generalized risk is errors among accepted divided by total n, so AUGRC is the area under (coverage × selective risk) versus coverage. That last definition is from my recollection of the paper; verify it. — same source
- Geifman & El-Yaniv use risk–coverage curves and (risk, coverage) working points as the basic objects of selective classification. — [arXiv 1705.08500](https://arxiv.org/abs/1705.08500) [fetched via search snippets]

### Inferences
- AUGRC is preferable here. AURC overweights the low-coverage end, where very few photos are accepted and selective risk is noisy. With 1,350 photos and about 70 errors, the lowest-coverage part of the curve rests on a handful of points.
- **Working point to report:** coverage = 92% (8% flagged). Report selective risk on accepted photos, the share of total errors flagged (recall of errors), and precision of flags (what fraction of flagged photos are errors). The base error rate (~5%) and the flagged fraction (8%) imply that a random flag would catch 8% of errors, so 44% is about 5.5× random. That ratio is a clean effect size.
- **Compare against simple baselines:** |logit| margin (the current flag), max-softmax probability (identical to the margin for a binary probe), disagreement between the DINOv2 and SigLIP probes, and kNN distance in embedding space as an out-of-distribution signal. Only a different score family can change the ranking. For a binary logistic probe, margin, MSP and entropy are monotone in each other and give identical risk–coverage curves.
- **Compute every metric per held-out set and with site-level bootstrap intervals.** AUGRC differences between scoring functions will likely be within CI at n = 108–256.

### Gaps
- I did not verify the exact AUGRC formula against the paper text.
- No source found on AUGRC confidence-interval construction under clustered data.

## 4. Label noise and conformal coverage

### Takeaway
Under "benign" noise, conformal sets calibrated on noisy labels are conservative: they over-cover the true labels, so coverage measured against noisy labels understates true coverage (Einbinder et al., JMLR 2024). This is not guaranteed. Sesia et al. show standard methods can over- or under-cover under contamination, and class-dependent noise like this project's (noise concentrated in ice labels) is exactly the case where class-conditional behavior can go either way.

### Cited Findings
- "Naive conformal prediction covers the noiseless ground truth label unless the noise distribution is adversarially designed." The mechanism: noise "spreads out" the score distribution, so the noisy quantile stochastically dominates the clean one. — [Einbinder, Feldman, Bates, Angelopoulos, Gendler, Romano, "Label Noise Robustness of Conformal Prediction," JMLR 25 (2024)](https://jmlr.org/papers/v25/23-1549.html); [arXiv 2209.14295](https://arxiv.org/abs/2209.14295) [fetched via search snippets]
- The JMLR version extends the analysis to risk-controlling methods, for example controlling the false-negative proportion under noisy labels. It notes that noise that makes sets too small can lower coverage. — same source
- Sesia, Wang and Tong show label contamination in calibration data can cause over- or under-coverage, and propose a method that "adapts automatically to random label contamination" without knowledge of the classifier internals. — [Sesia, Wang, Tong, "Adaptive conformal classification with noisy labels," arXiv 2309.05092](https://arxiv.org/abs/2309.05092) (published version listed by [NSF PAR](https://par.nsf.gov/export/format:xml/osti-id:10625815); I did not confirm the journal)
- A follow-up targets marginal (not label-conditional) coverage under noise and tests on CIFAR-10H and BigEarthNet, a remote-sensing benchmark. — [Bortolotti, Sesia et al., "Noise-Adaptive Conformal Classification with Marginal Coverage," arXiv 2501.18060](https://arxiv.org/abs/2501.18060) [search snippet only]
- Conformal coverage correlates with expert-labeler disagreement on Local Climate Zone imagery. — [Koller et al. 2024, DLR elib](https://elib.dlr.de/208182/) [search snippet only]

### Inferences
- **Binary case with noise concentrated in ice labels** (some true-water photos labelled ice, or the reverse; the assignment says "~8% of ice labels wrong"):
  - Marginal coverage against true labels is probably at least as high as measured. The Einbinder regime is plausible because the probe's scores on mislabeled photos are typically high-nonconformity.
  - Class-conditional coverage for the "ice" class computed against noisy labels mixes in water photos. That can push the ice quantile up (conservative) but also shifts the population being certified. So per-class claims should be stated as "against reference labels."
- **Selective error measured against noisy labels overstates true selective error** for errors that are really label errors, but only if the model is right on those photos. The margin flag preferentially catches confident disagreements, many of which are label errors. So "errors caught" mixes model errors and label errors. Recommend a small relabel audit of flagged photos to split the 44% into "model wrong" versus "label wrong." This is probably the most informative single experiment, and an agreement statistic (e.g. Cohen's κ on a re-annotated subset) would quantify it.
- **Do not claim conformal guarantees "on true labels."** Claim them against reference labels and cite Einbinder for why the true-label coverage is plausibly conservative.

### Gaps
- No source found for binary class-conditional noise in which noise rate differs by class and the noisy class is the minority. Einbinder and Sesia cover general cases, but I did not read their binary-specific examples.
- The direction of bias in AUGRC and selective risk under label noise is not addressed by any source I found.

## 5. Calibration under shift: methods, need for recalibration, small-sample ECE, Brier decomposition, cluster bootstrap

### Takeaway
Logistic regression trained on log-loss is usually well calibrated in-distribution. But a regularized probe on high-dimensional embeddings with class imbalance, evaluated on new cameras, can be miscalibrated, so measure before fixing.
- **Method choice:** with about 1,350 photos, Platt or temperature scaling, fit on out-of-fold scores, is the safe default. Isotonic overfits with scarce data. Venn-Abers gives calibrated probability intervals with a validity guarantee.
- **Measurement:** use equal-mass bins, the debiased ECE (Kumar et al.) or ECE_sweep (Roelofs et al.), plus Brier score with its Murphy decomposition, and cluster-bootstrap confidence intervals over sites.

### Cited Findings
- Isotonic regression "is more prone to overfitting, and thus performs worse than Platt Scaling, when data is scarce." Max-margin methods distort probabilities sigmoidally. — [Niculescu-Mizil & Caruana, "Predicting Good Probabilities with Supervised Learning," ICML 2005](https://mlanthology.org/icml/2005/niculescumizil2005icml-predicting) [fetched via search snippets]
- "LogisticRegression returns well calibrated predictions by default as it directly optimizes log-loss." This is scikit-learn documentation, not a peer-reviewed source. — [scikit-learn calibration docs](https://scikit-learn.org/0.22/modules/calibration.html)
- Temperature scaling (one parameter) is an effective post-hoc calibrator for neural networks. — [Guo et al., "On Calibration of Modern Neural Networks," ICML 2017, arXiv 1706.04599](https://arxiv.org/abs/1706.04599) [known, not re-fetched]
- Calibration degrades under dataset shift, and post-hoc calibration on in-distribution data does not fix it. — [Ovadia et al., "Can You Trust Your Model's Uncertainty?" NeurIPS 2019, arXiv 1906.02530](https://arxiv.org/abs/1906.02530) [known, not re-fetched]
- **Debiased ECE.** Plugin ECE needs samples linear in the number of bins B; the debiased estimator (from meteorology) scales with √B. For scaling methods one can only lower-bound calibration error. The released library provides bootstrap CIs. — [Kumar, Liang, Ma, "Verified Uncertainty Calibration," NeurIPS 2019, arXiv 1909.10155](https://arxiv.org/abs/1909.10155); [code](https://github.com/p-lambda/verified_calibration) [fetched via search snippets]
- **ECE_bin bias and alternatives.** ECE_bin is systematically biased, worst for perfectly calibrated models. Equal-mass bins have lower bias than equal-width bins. The recommended estimators are the debiased estimator (Bröcker 2012; Ferro & Fricker 2012) and ECE_sweep, which uses the largest bin count that keeps the calibration function monotone. AISTATS 2022. — [Roelofs, Cain, Shlens, Mozer, PMLR 151](https://proceedings.mlr.press/v151/roelofs22a.html) [fetched via search snippets]
- **Venn-Abers predictors** output a pair of probabilities (p0, p1) from two isotonic fits. Under exchangeability one of them is calibrated, and the pair can be merged into a single probability. — [Vovk & Petej, "Venn-Abers predictors," UAI 2014, arXiv 1211.0025](https://arxiv.org/abs/1211.0025) [known, not re-fetched]
- **Brier decomposition** (Murphy 1973): Brier = reliability − resolution + uncertainty. This is a standard result; I did not fetch a source this session.

### Inferences
- **Fitting protocol.** Fit the calibrator on dev out-of-fold scores (all 5 folds pooled; each score comes from a model that did not see that site) and apply it to held-out-set scores from the final model trained on all dev data. Caveat: the final model's score scale differs slightly from fold models, because it is trained on 25% more data with the same regularization. Temperature scaling absorbs most of that. A stricter alternative is to average the 5 fold models' logits on held-out sets so the scale matches the out-of-fold scores.
- **Expected effect: small.** For a logistic probe, the probe already is a Platt model on its own features, so post-hoc Platt is mostly a slope/intercept correction for regularization (C) and class prior. The expected gain is a modest drop in ECE and log-loss, plus a larger effect if prevalence on held-out winters differs from the 21% dev prevalence. Prior shift calls for an intercept (prior) correction, not temperature.
- **Small-sample ECE.**
  - With 108–256 photos and 10 equal-mass bins, each bin holds 11–26 photos, so plugin ECE has a noise floor of several points even for a perfectly calibrated model (Roelofs). Report the debiased ECE or ECE_sweep, use ≤ 10 equal-mass bins, and show reliability diagrams with per-bin Wilson intervals.
  - Prefer Brier and log-loss as primary proper scores, with the Murphy decomposition, because they need no binning.
  - With 21% ice, also report class-wise or "ice-probability" reliability rather than top-label confidence only, since top-label ECE for binary problems is dominated by the confident-water mass.
- **Cluster bootstrap.** Resample sites with replacement (all photos of a sampled site come along), recompute every metric, and take percentile intervals over 2,000 reps (CPU cost trivial). The number of distinct sites in each held-out set sets the effective n. If a held-out set has few gages (e.g. 108 photos from about 10 gages), intervals will be wide, and that should be said.

### Gaps
- No source found that specifically tests whether linear probes on DINOv2/SigLIP embeddings are calibrated under domain shift. This is an empirical question for the project.
- No source found giving a formal cluster-bootstrap theory for ECE. Percentile cluster bootstrap is standard practice but not specifically validated for calibration metrics in what I found.

## 6. Recommended protocol, plausible effect sizes, and whether it adds a new claim

### Takeaway
The most defensible protocol is site-grouped out-of-fold scores, then three steps on those scores:
1. Class-conditional (Mondrian-by-label) split conformal, plus an LTT/SGR-certified review threshold.
2. Temperature/Platt recalibration.
3. Evaluation on the three held-out sets with site-cluster bootstrap CIs, per-site coverage dispersion, and AUGRC.

The new claim this enables is not "conformal guarantees for river ice." It is: "a review flag with a pre-registered, statistically certified error/coverage trade-off, and a measured answer to whether that certificate transfers to unseen cameras and winters." That is modestly new and appropriate for a CCAI workshop. The label-noise relabel audit is the most likely source of a genuinely new finding.

### Cited Findings
- The site-level exchangeability framing and subsampling are justified by [Dunn et al. 2023 (JASA)](https://arxiv.org/abs/1809.07441) and [Lee, Barber, Willett](https://arxiv.org/abs/2306.06342).
- The shift penalty is the d_TV term of [Barber et al., beyond exchangeability](https://arxiv.org/abs/2202.13415).
- The threshold certification comes from [LTT](https://arxiv.org/abs/2110.01052) / [SGR](https://arxiv.org/abs/1705.08500).
- The metrics follow [Traub et al. 2024](https://arxiv.org/abs/2407.01032).
- The calibration measurement follows [Kumar et al. 2019](https://arxiv.org/abs/1909.10155) and [Roelofs et al. 2022](https://proceedings.mlr.press/v151/roelofs22a.html).
- The label-noise interpretation follows [Einbinder et al. 2024](https://jmlr.org/papers/v25/23-1549.html) and [Sesia et al.](https://arxiv.org/abs/2309.05092).

### Inferences
**Concrete protocol (all CPU, on existing scores):**
1. **Scores.** Use dev out-of-fold logits from the 5 site-grouped folds. For held-out sets, use the average of the 5 fold models' logits (keeps the scale consistent) or the final model.
2. **Calibration.** Fit a temperature (or Platt slope and intercept) on dev out-of-fold logits. Report log-loss, Brier with its decomposition, debiased ECE and ECE_sweep, before and after, on dev (nested: fit on 4 folds, evaluate on the 5th) and on each held-out set. Expect a small effect, for example a 0–2 point ECE change. That guess is unsupported and should be stated as a hypothesis.
3. **Conformal.**
   - Nonconformity score = 1 − p̂(y). Run Mondrian-by-label split conformal at α ∈ {0.05, 0.10}.
   - Calibrate on dev out-of-fold scores and test on each held-out set.
   - Report marginal and per-class coverage, the fraction of {ice, water} (abstain) sets, the fraction of empty sets, and the distribution of per-site coverage on held-out gages (histogram or quantiles).
   - Run a robustness variant: one-photo-per-site repeated subsampling calibration (Dunn et al.), averaged over 200 subsamples. Show the result agrees with pooled calibration; if it does, that supports using pooled calibration.
4. **Leave-one-fold-out conformal check on dev.** Calibrate on 4 folds' out-of-fold scores and test on the 5th fold. This gives 5 estimates of site-shift coverage, which shows the variance across site groups.
5. **Selective.**
   - Certify the review threshold with LTT (fixed-sequence over a descending margin grid, exact binomial p-values, δ = 0.1) at a target selective error, say 5% or 3%.
   - Report the certified coverage, then check realized selective error on each held-out set.
   - Report the risk–coverage curve, AUGRC (and AURC for comparability) with cluster-bootstrap CIs, plus the working point (8% flagged): error recall, flag precision and lift over random (currently about 5.5×).
6. **Label audit.** Re-annotate all flagged photos plus a random sample of unflagged ones blind to the model's prediction. Split "errors caught" into label errors and model errors, and recompute coverage and selective error against audited labels for the audited subset. This directly tests the Einbinder conservativeness claim in a real binary environmental setting, which is a small but genuinely new empirical contribution.
7. **Uncertainty.** Site-cluster bootstrap (2,000 reps) for every metric. State the number of distinct gages per held-out set.

**Plausible effect sizes and what to expect** (expectations, not sourced findings):
- Marginal coverage on held-out gages within about ±2–3 points of nominal. Larger deficits are likely on the "other winter" set (temporal shift) and for the ice class.
- Per-site coverage will be widely dispersed, with some cameras at 70–80% coverage. Showing this dispersion is more honest than a single marginal number.
- The LTT certified threshold at a 5% target will probably flag a similar or somewhat larger fraction than the current 8%. With about 1,200 accepted photos, the certification costs about 1 point of selective error under independence (Clopper–Pearson table in section 2), more under clustering.
- Recalibration gains are probably small for a logistic probe, unless prevalence shifts.

**Claims the paper can and cannot make:**
- Can claim: "Under site-level exchangeability, the review rule achieves ≥ 1−α coverage / ≤ α selective error w.p. ≥ 1−δ (photo-level independence assumed for the binomial test). Empirically on N unseen gages coverage was X [CI]."
- Cannot claim: guarantees on new winters or new regions, guarantees against true (unobserved) labels, or per-camera guarantees.

**Is it new?** Conformal or LTT on a frozen-embedding probe is methodologically standard. The new parts are:
- an honest leave-site-out evaluation of whether the certificate transfers across cameras and winters (applied evidence is sparse; see gaps in section 1);
- the label-noise audit quantifying how much of the "caught error" is label error;
- framing the review flag as a certified human-in-the-loop budget for hydrological ice monitoring.

These suit a CCAI workshop as an "operational reliability" contribution, not a methods contribution.

### Gaps
- No direct precedent found for conformal or selective classification on river-ice or webcam hydrology imagery; this gap may itself be worth stating in the paper.
- The effect-size guesses above are not sourced and should be treated as hypotheses to check on the existing scores.
- The number of distinct gages in each held-out set was not given; it determines how wide every CI will be.
