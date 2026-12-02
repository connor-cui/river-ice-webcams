# Group, slice and distribution-shift diagnostics for the river-ice webcam classifier

Scope note: setting is settled (about 250 gages/cameras, many photos each, site-grouped CV, seasonal shift with freeze-up in Nov and breakup in Mar-Apr, unusable photos from fog/night/snow on the lens, partial ice, plus per-camera anchor features and attention pooling over patches). These notes collect sourced facts. The "Inferences" subsections map them onto the ice setting and are my reasoning, not claims made by the sources.

## 1. Worst-group accuracy, per-group distributions, between-group variance and small-group reporting

### Takeaway
Benchmarks for grouped data report a tail statistic (worst group, or a low percentile of per-group accuracy) next to the average, because average accuracy hides poorly served groups. With ~250 gages of uneven size, use the 10th-percentile per-gage accuracy as the headline tail metric (as WILDS does for per-user data) rather than the raw minimum. Test whether between-gage variation exceeds chance with a random-intercept logistic model of errors (latent ICC). Report per-gage numbers after empirical-Bayes shrinkage so small gages are not ranked on noise.

### Cited Findings
- WILDS separates two shift types. In **domain generalization**, test domains are disjoint from training domains and the goal is average performance on unseen domains. In **subpopulation shift**, test domains are seen in training in different proportions, and the goal is good performance on all of them, typically by minimising the maximum error over domains. — [WILDS, Koh et al. 2021 (full text)](https://ar5iv.labs.arxiv.org/html/2012.07421)
- WILDS uses tail metrics. Amazon-WILDS reports the **10th percentile of per-user accuracy** because the authors want "consistently high performance across users". FMoW-WILDS reports accuracy on the worst geographic region. PovertyMap-WILDS reports the lower of its urban and rural Pearson correlations. CivilComments reports the lowest TPR/TNR across 8 demographic groups. iWildCam (camera traps, the closest analogue to fixed webcams) uses macro F1, which weights rare classes heavily. — [WILDS full text](https://ar5iv.labs.arxiv.org/html/2012.07421)
- WILDS also reports that standard training gives substantially lower out-of-distribution than in-distribution performance. The gap remains with methods designed for distribution shift. Its shifts include shifts across camera traps for wildlife monitoring. — [WILDS abstract](https://arxiv.org/abs/2012.07421)
- On protocol, WILDS measures in-distribution (ID) performance separately from out-of-distribution (OOD) performance and selects models with an OOD validation set that "reflects a distribution shift similar to, but distinct from, the test set". Its ID sets "are not used for model selection nor official evaluation". The authors found OOD-based selection gave comparable or better OOD performance than ID-based selection. This contrasts with Gulrajani and Lopez-Paz's DomainBed findings, which favoured ID validation. — [WILDS full text](https://ar5iv.labs.arxiv.org/html/2012.07421)
- GroupDRO minimises worst-case training loss over predefined groups. Models can learn correlations that hold on average but fail on atypical groups. Naive group DRO fails on overparameterised networks because they fit the training data perfectly, so worst-group training loss is near zero while worst-group test accuracy stays poor. Stronger L2 regularisation or early stopping raised worst-group accuracy by 10 to 40 percentage points on one NLI task and two image tasks, with average accuracy staying high. — [Sagawa et al. 2020, GroupDRO](https://arxiv.org/abs/1911.08731)
- For a binary outcome (here, error vs correct) in a random-intercept logistic model, the latent-scale ICC is σ²_u / (σ²_u + π²/3). π²/3 ≈ 3.29 is the variance of the standard logistic distribution, and the probit analogue uses 1. — [Langworthy et al., ICC for ordinal data](https://ar5iv.labs.arxiv.org/html/2211.01170); [Stata listserver, StataCorp confirmation of π²/3](https://www.stata.com/statalist/archive/2005-08/msg00603.html)
- A caveat on interpretation: the logistic ICC is a latent-scale quantity, distinct from the observed (manifest) probability scale, and ratios built from several variance components plus π²/3 can be hard to interpret. — [R-sig-mixed-models discussion](https://stat.ethz.ch/pipermail/r-sig-mixed-models/2014q3/022536.html); [Rodríguez & Elo, Stata Journal](https://ageconsearch.umn.edu/record/116030/files/sjart_st0031.pdf)
- Empirical-Bayes shrinkage estimates each provider's rate as a weighted average of its raw rate and the grand mean. Small-sample providers are pulled most strongly toward the mean. In hospital profiling ("reliability adjustment"), low-caseload hospitals' mortality rates are less reliable and shrunk more. — [Dimick, Staiger & Birkmeyer, HSR 2010](https://sites.dartmouth.edu/dstaiger/files/2019/06/DimickStaigerBirkmeyerHSR2010.pdf); [PMC2804637](https://pmc.ncbi.nlm.nih.gov/articles/PMC2804637)
- Rankings based on shrunken estimates depend on sample sizes as well as the observed statistic, and shrunken and raw estimators have been shown to give different quality rankings. — [PMC6400472](https://pmc.ncbi.nlm.nih.gov/articles/PMC6400472); [PMC4231585](https://pmc.ncbi.nlm.nih.gov/articles/PMC4231585)
- The James-Stein / multilevel-normal version of shrinkage is motivated with a hospital-profiling (NY CABG) example. — [Shrinkage estimation in multilevel normal models](https://ar5iv.arxiv.org/html/1203.5610)

### Inferences
- **Checklist item: per-gage accuracy distribution.** Compute accuracy (or balanced accuracy / macro F1 if classes are imbalanced, following iWildCam) per gage on its held-out fold. Report the mean, median, 10th percentile and minimum, and plot a histogram or ECDF. *Reveals* whether the model is uniformly OK or has a tail of bad cameras. *Fix pointer:* a heavy tail points to per-camera adaptation (the anchor features), GroupDRO-style reweighting, or per-camera calibration. With ~250 gages, the raw minimum is mostly noise, so the WILDS 10th-percentile choice transfers well.
- **Checklist item: is between-gage variance more than chance?** Fit `error ~ 1 + (1 | gage)`, optionally with month and quality covariates, as a logistic GLMM. Report σ²_u and the latent ICC = σ²_u/(σ²_u+π²/3). Test σ²_u = 0 with a likelihood-ratio test (boundary-corrected) or a parametric bootstrap. A simpler alternative is a **permutation test**: shuffle gage labels across photos (or within strata such as month) and compare the observed variance of per-gage accuracy with the permutation null. *Reveals* how much of the error is site-level rather than photo-level. *Fix pointer:* a large ICC means site-level fixes (anchor features, per-camera calibration) should pay off. The anchor-feature method's claim can be tested directly as a **reduction in σ²_u / ICC** between the baseline and the new model, with model as a fixed effect and a random slope by gage if needed.
- **Checklist item: shrunken per-gage accuracy.** Use beta-binomial empirical Bayes (fit a Beta(α,β) prior to per-gage correct/total counts, then posterior mean = (correct+α)/(n+α+β)), or read per-gage BLUPs from the GLMM. *Reveals* which gages are really bad after accounting for small n. *Fix pointer:* flag gages whose shrunken accuracy is still low for manual review (camera angle, lens issues, label noise). Do not rank gages on raw accuracy.
- **Worst-group model selection.** Because cross-validation is site-grouped, each fold's held-out gages are "unseen domains" (WILDS' domain-generalization case). Select hyperparameters on held-out-gage performance (ideally a tail metric), not on in-gage validation. GroupDRO's finding means a group-robust objective needs strong regularisation or early stopping to help at test time.

### Gaps
- I did not retrieve a primary source for the beta-binomial formula specifically, though hospital profiling sources describe empirical-Bayes shrinkage generally. Efron & Morris (1975) and Laird & Louis (1987) are the classic references but were not fetched.
- I found no source that prescribes a permutation test for per-group accuracy variance in ML evaluation. The procedure above is standard statistical reasoning, not a sourced recommendation.
- I did not verify the exact boundary correction for the LRT on a variance component (often a 50:50 mixture of χ²₀ and χ²₁) against a source here.

## 2. Slice analysis (season, class, image quality, partial ice) and automated slice discovery

### Takeaway
Hand-defined slices (month, label class, usability flag, partial-ice flag), each with its own confusion matrix, cover the known failure axes. Automated slice discovery (Domino, Spotlight) finds coherent error clusters nobody thought to label, for example a camera's glare angle or a particular bridge pier. Domino recovered 36% of planted slices in its benchmark, so it is a useful aid, not a complete audit.

### Cited Findings
- Domino frames the problem as finding "slices", subsets where a model with high overall accuracy underperforms. Useful slices must be both underperforming and coherent, meaning they share a human-understandable concept. — [Eyuboglu et al. 2022, Domino](https://arxiv.org/abs/2203.14960)
- Domino uses cross-modal (image-text, e.g. CLIP-style) embeddings and an error-aware mixture model to discover slices and describe them in natural language. Across 1,235 slice-discovery settings (natural images, medical images, time series), it identified 36% of slices, 12 percentage points better than prior methods. It generated the exact slice name in 35% of settings. — [Domino abstract](https://arxiv.org/abs/2203.14960); [Stanford AI blog on Domino](https://ai.stanford.edu/blog/domino)
- The Spotlight (d'Eon et al., FAccT 2022) finds systematic errors on rare subsets even when the shared feature was "not anticipated by the practitioner". It assumes similar inputs have similar final-hidden-layer representations and searches the embedding space for contiguous high-loss regions, using a kernel centred at a point with a learned precision matrix. The authors note it can only show that a systematic error exists, not prove that a model has none. — [Spotlight, arXiv 2107.00758](https://arxiv.org/abs/2107.00758); [FAccT PDF](https://www.cs.ubc.ca/~kevinlb/papers/2022-FAccT-Spotlight.pdf)
- Domino's authors point out that Spotlight's objective is loss-based, so it cannot tell false positives from false negatives under cross-entropy. — [Domino paper](https://arxiv.org/pdf/2203.14960)
- Google's ML Test Score rubric (Breck et al., IEEE Big Data 2017) lists 28 specific tests and monitoring needs for production ML. Its checklist format exists because model behaviour is hard to specify in advance. — [ML Test Score, Google Research](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)

### Inferences
- **Checklist item: per-month / per-season slice.** Report accuracy and a confusion matrix for freeze-up (Nov), mid-winter, breakup (Mar-Apr) and open water. *Reveals* seasonal difficulty and which confusion dominates (e.g. open↔partial at freeze-up, ice↔open at breakup). *Fix pointer:* if errors track a change in class mix, try prior correction (Section 4). If they track appearance (slush, wet ice), try seasonal augmentation or more labelled transitional examples.
- **Checklist item: per-class slice.** Report per-class recall/precision and the full confusion matrix, plus macro F1 as in iWildCam. *Fix pointer:* low recall on a rare class points to class reweighting or threshold tuning.
- **Checklist item: usability slice.** Split by usable vs unusable (fog, night, snow on lens). *Reveals* whether the model confidently guesses on images that carry no information. *Fix pointer:* add an abstain/"unusable" class or a separate quality gate, and report accuracy on usable images with coverage stated.
- **Checklist item: partial-ice slice.** *Reveals* label-boundary ambiguity. *Fix pointer:* if errors here are mostly adjacent-class confusions, consider ordinal labels, soft labels, or reporting with partial ice merged and unmerged. Attention pooling over patches may help, since partial ice is spatially local. Check this by comparing the two methods on this slice specifically.
- **Checklist item: slice × gage interaction.** A slice that is hard only at certain gages (e.g. night only at unlit sites) points to a camera-specific fix rather than a global one.
- **Checklist item: automated discovery.** Run Domino (CLIP embeddings plus error-aware mixture) or a Spotlight-style high-loss region search on held-out predictions, then inspect the top clusters visually. Because Domino is error-aware, it separates false-positive and false-negative slices, which matters when "ice" vs "open" errors have different costs. If a discovered slice is mostly one or two gages, that suggests a spurious background feature (Section 6).

### Gaps
- I could not extract the ML Test Score PDF text, so I cannot quote its slice-specific test (commonly cited as "model quality is sufficient on all important data slices"). That wording is unverified here.
- I found no published slice analysis specific to river-ice camera classifiers.

## 3. Error overlap and model disagreement between two methods

### Takeaway
Cross-tabulate per-photo correctness for method A and method B (both right, A-only right, B-only right, both wrong). The off-diagonal counts drive both the paired test (Section 5) and the case for ensembling. Classic diversity statistics (Yule's Q, disagreement) summarise the table. Their link to ensemble gains is weak in practice, so confirm by actually building the ensemble under grouped CV.

### Cited Findings
- Kuncheva & Whitaker (2003) studied ten diversity statistics for classifier ensembles, four of them pairwise, including the Q statistic and the disagreement measure. — [Kuncheva & Whitaker 2003, Machine Learning 51(2)](https://research.bangor.ac.uk/en/publications/measures-of-diversity-in-classifier-ensembles-and-their-relations/); [author PDF](https://www.lucykuncheva.co.uk/papers/lkml.pdf)
- Yule's Q for two classifiers is computed from counts of objects both classifiers get right or wrong, and the ensemble value is averaged over classifier pairs. — [Kuncheva PDF](https://www.lucykuncheva.co.uk/papers/lkml.pdf)
- Lower Q means more diversity, and disagreement (how often exactly one classifier is correct) is higher when diversity is greater. — [arXiv 2208.10996](https://arxiv.org/pdf/2208.10996); [arXiv 2412.11543](https://arxiv.org/pdf/2412.11543)
- Kuncheva & Whitaker questioned how useful diversity measures are for building ensembles on real-world problems, despite links to accuracy in special cases. — [Kuncheva PDF](https://www.lucykuncheva.co.uk/papers/lkml.pdf)

### Inferences
- **Checklist item: 2×2 error-overlap table, overall and per slice/gage.** *Reveals* whether attention pooling and anchor features fix the same photos or different ones. If B-only-right photos cluster in partial-ice or particular gages while A-only-right cluster elsewhere, the errors are complementary. *Fix pointer:* complementary errors suggest ensembling or stacking (averaging probabilities, or a gated combination using quality or season). Mostly nested errors (B fixes A's errors and adds few new ones) mean B simply replaces A.
- **Checklist item: "both wrong" photos.** Inspect them. They are often label noise, unusable images or truly ambiguous partial ice. *Fix pointer:* relabelling, adding an abstain class, or an ambiguity flag. No model change will fix them.
- **Checklist item: disagreement as an uncertainty flag.** Disagreement rate per gage and month can serve as an unlabeled drift or uncertainty signal at deployment.
- Evaluate any ensemble with the same site-grouped folds so its gain is not overstated.

### Gaps
- I did not find a source giving a quantitative rule for when overlap statistics predict ensemble gains. Kuncheva & Whitaker's conclusion is that the relationship is unreliable.

## 4. Score / feature distribution shift between groups and between folds

### Takeaway
The best simple detector in Rabanser et al. was "BBSD": run the classifier's softmax outputs through per-dimension KS tests with Bonferroni correction. That makes per-gage and per-fold score-distribution comparisons a cheap, well-founded first diagnostic. Label (prior) shift across seasons can be estimated and corrected from unlabeled predictions with the Saerens EM procedure or BBSE/MLLS, assuming the appearance of each class is stable.

### Cited Findings
- Rabanser, Günnemann & Lipton ("Failing Loudly", NeurIPS 2019) compared dimensionality reductions (none, PCA, sparse random projections, untrained/trained autoencoders, BBSDs = classifier softmax, BBSDh = hard predictions, and a domain classifier) with two-sample tests (MMD with permutation p-value, per-dimension KS with Bonferroni, χ² on predicted-class counts, and a binomial test of domain-classifier accuracy). — [Failing Loudly full text](https://ar5iv.labs.arxiv.org/html/1810.11953)
- BBSDs (softmax outputs) with univariate KS + Bonferroni was best overall. Univariate tests with Bonferroni performed comparably to multivariate MMD despite the conservative correction. — [Failing Loudly](https://ar5iv.labs.arxiv.org/html/1810.11953)
- Detection depends strongly on sample size. Univariate BBSDs detection accuracy was 0.19 / 0.47 / 0.70 / 0.79 at 10 / 100 / 1,000 / 10,000 target samples. Large shifts were detectable with about 20 samples, while small and medium shifts need far more. — [Failing Loudly](https://ar5iv.labs.arxiv.org/html/1810.11953)
- A domain classifier (source vs target) helps characterise shift. Its most confidently "target" samples are the most anomalous exemplars, and labelling a small number of them gives an estimate of how harmful the shift is. It performs poorly with 100 or fewer samples. — [Failing Loudly](https://ar5iv.labs.arxiv.org/html/1810.11953)
- BBSD relies on label-shift theory, which assumes an invertible confusion matrix, but it worked "surprisingly well" even when the label-shift assumption did not hold. — [Failing Loudly](https://ar5iv.labs.arxiv.org/html/1810.11953)
- Saerens, Latinne & Decaestecker (2002) give an EM procedure that estimates new class priors from unlabeled data and rescales a classifier's posteriors without retraining. It maximises the likelihood of the new data. The adjusted classifier always performed better in accuracy when priors differed between training and deployment. — [Neural Computation 14(1):21-41](https://mlanthology.org/neco/2002/saerens2002neco-adjusting); [PDF](https://dipot.ulb.ac.be/dspace/bitstream/2013/68391/1/Decaestecker_NeuralComp02.pdf)
- The EM fixed-point iteration may not reach a unique optimum. — [Improving CNN classifiers by estimating test-time priors, arXiv 1805.08235](https://arxiv.org/pdf/1805.08235)
- BBSE (Lipton, Wang & Smola, ICML 2018) estimates the label-shift weights w(y) = q(y)/p(y) by solving a linear system built from the confusion matrix on source data and the mean prediction on target data. It assumes p(x|y) is unchanged and the confusion matrix is invertible, and it works even with biased or uncalibrated predictors. The paper also gives a statistical test for shift. — [Lipton et al. 2018](https://proceedings.mlr.press/v80/lipton18a.html); [arXiv 1802.03916](https://arxiv.org/abs/1802.03916v2)
- A later unified analysis found the maximum-likelihood label-shift estimator (MLLS, essentially the EM approach) empirically dominates BBSE. — [Garg et al., A Unified View of Label Shift Estimation](https://pdf.arxiv.org/pdf/2003.07554)

### Inferences
- **Checklist item: per-gage score offsets.** For each gage, compare the distribution of P(ice) on true-ice photos and on true-open photos against the pooled distribution (KS per gage, or a GLMM with gage random intercepts on the logit score). *Reveals* systematic per-camera offsets, meaning a camera whose scores sit high or low for both classes. *Fix pointer:* per-camera calibration (a per-gage bias or temperature term, or the anchor features that should absorb exactly this). A good check of the anchor-feature method is whether it removes these offsets.
- **Checklist item: threshold drift per gage.** Find the per-gage threshold that maximises balanced accuracy (where both classes are present) and look at its spread. A wide spread with good per-gage AUC means the model ranks well within each camera but its scale is miscalibrated across cameras. *Fix pointer:* per-group calibration or threshold, not retraining. Low per-gage AUC means a representation problem.
- **Checklist item: fold-to-fold shift.** Apply BBSDs (KS + Bonferroni on softmax) between the training-fold and held-out-fold predictions, and between months. With per-gage samples in the hundreds, only moderate or large shifts will be detected (Rabanser's sample-size curve), so a non-significant test for a small gage does not mean no shift.
- **Checklist item: seasonal prior shift.** Estimate monthly class priors with EM (Saerens) or BBSE/MLLS on the held-out predictions and compare them with the true monthly priors. *Fix pointer:* if errors at freeze-up and breakup are mostly explained by the class mix, prior correction (rescaling posteriors by estimated q(y)/p(y), or by a known climatological month prior) is cheap. If p(x|y) itself changes (wet ice, slush), the label-shift assumption fails and appearance-level fixes are needed.
- **Checklist item: domain classifier between gages or seasons.** Train a classifier to predict gage ID (or month) from the backbone embedding. High accuracy is expected, since cameras differ. What matters is whether the error slices from Section 2 align with directions this classifier uses. That pattern suggests the model relies on camera-identity cues.

### Gaps
- I found no source on per-camera calibration specifically for webcam classifiers. The per-group calibration fix is my inference from the offset diagnostic.
- I did not fetch a primary source on temperature scaling (Guo et al. 2017) or group-wise calibration metrics.

## 5. Paired comparisons with clustered data

### Takeaway
Photos from the same gage are not independent, so photo-level McNemar or bootstrap tests overstate significance. Resample whole gages (cluster bootstrap) to get confidence intervals on accuracy differences, or use a clustered McNemar test (Obuchowski 1998, Durkalski 2003, available in R's `clust.bin.pair`). A per-gage paired test, such as a Wilcoxon signed-rank on per-gage accuracy differences, is a simple, robust complement.

### Cited Findings
- Field & Welsh (2007, JRSS-B 69(3):369-390) show that bootstrap consistency for clustered data depends on the assumed model. The **cluster bootstrap** (resample whole clusters) gives consistent variance estimates under both the transformation and random-effect models, while the residual bootstrap is consistent only under the transformation model. — [Field & Welsh 2007, IDEAS/RePEc](https://ideas.repec.org/a/bla/jorssb/v69y2007i3p369-390.html); [ANU record](https://researchportalplus.anu.edu.au/en/publications/bootstrapping-clustered-data/)
- In their terminology, resampling only clusters is the "cluster bootstrap", and resampling clusters then cases within clusters is the "two-stage bootstrap". — [R Journal 2023, RJ-2023-015](https://journal.r-project.org/articles/RJ-2023-015)
- The standard McNemar test assumes independent pairs. When several outcomes per cluster are measured by both procedures, adjusted tests are needed. The R package `clust.bin.pair` implements Eliasziw & Donner (1991), Obuchowski (1998), Durkalski et al. (2003) and Yang (2010), with plain McNemar (1947) for comparison. — [clust.bin.pair CRAN docs](https://search.r-project.org/CRAN/refmans/clust.bin.pair/html/clust.bin.pair.html); [CRAN README](https://cran.r-project.org/web/packages/clust.bin.pair/readme/README.html)
- In one worked example, the unadjusted McNemar test gave p = 0.034, the Obuchowski adjustment p = 0.090 and the Durkalski adjustment p = 0.128, flipping the conclusion. This is a single example, not a general rate. — [McCarthy preprint, core.ac.uk](https://core.ac.uk/download/61320493.pdf)
- Durkalski et al. (2003) is a McNemar-type test for clustered binary data. — [PubMed 12872299](https://pubmed.ncbi.nlm.nih.gov/12872299)
- Wu (2021) proposes an alternative adjustment factor that performs about as well as Eliasziw & Donner's in size and power. — [IDEAS/RePEc](https://ideas.repec.org/a/taf/lstaxx/v50y2021i6p1515-1529.html)

### Inferences
- **Checklist item: cluster bootstrap CI for Δaccuracy (B − A).** Resample the ~250 gages with replacement, recompute pooled Δaccuracy (and Δ10th-percentile, Δworst-month) on each resample, and report the 95% percentile interval. With 250 clusters, the cluster bootstrap should be well behaved.
- **Checklist item: clustered McNemar.** Use the per-photo 2×2 table from Section 3 with gage as the cluster, via `clust.bin.pair` (Obuchowski or Durkalski). Report it next to the naive McNemar to show how much clustering matters.
- **Checklist item: per-gage Wilcoxon signed-rank.** Compute per-gage accuracy for A and B, then a signed-rank test on the differences. This treats each gage equally regardless of photo count, so it answers "does B help the typical camera?" rather than "does B help the typical photo?". Report both answers.
- **Alternative:** a GLMM `error ~ method + (1 + method | gage)` gives a method effect with gage-level variation in that effect, and also tests the anchor-feature claim (Section 1) by comparing random-intercept variance across methods.
- Folds are also correlated (the same training data overlap), so differences across CV folds should not be treated as independent replicates either.

### Gaps
- I did not find a primary source recommending per-group Wilcoxon for ML model comparison. It is standard nonparametric practice, not sourced here.
- I did not retrieve sources on the variance of k-fold CV differences (e.g. Nadeau & Bengio's corrected resampled t-test, or Bates, Hastie & Tibshirani on CV inference), which bear on fold correlation.

## 6. Typical failure patterns and their fixes

### Takeaway
Each diagnostic maps to a fix. Site-level error variance and score offsets point to per-camera calibration or anchor features. Error slices confined to particular gages point to spurious background cues, so try feature normalisation, attention or GroupDRO-style training. Seasonal error that tracks the class mix points to prior correction. A noisy small-gage tail points to shrinkage in reporting and more labels, not model changes.

### Cited Findings
- Models can learn correlations that hold on average but fail on atypical groups (spurious correlations). Group DRO with strong regularisation raised worst-group accuracy by 10-40 points while keeping average accuracy high. — [GroupDRO](https://arxiv.org/abs/1911.08731)
- In WILDS, methods built for distribution shift did not close the ID-OOD gap on real-world shifts, including camera-trap shifts. — [WILDS abstract](https://arxiv.org/abs/2012.07421)
- Prior (label) shift can be corrected post hoc by re-weighting posteriors with EM-estimated priors (Saerens 2002) or BBSE/MLLS weights, provided p(x|y) is stable. — [Saerens et al. 2002](https://mlanthology.org/neco/2002/saerens2002neco-adjusting); [Lipton et al. 2018](https://proceedings.mlr.press/v80/lipton18a.html); [Garg et al. 2020](https://pdf.arxiv.org/pdf/2003.07554)
- Small-sample groups' observed rates are unreliable and should be shrunk toward the mean before ranking. — [Dimick, Staiger & Birkmeyer 2010](https://sites.dartmouth.edu/dstaiger/files/2019/06/DimickStaigerBirkmeyerHSR2010.pdf)
- Automated slice discovery surfaces coherent but unanticipated failure modes. — [Domino](https://arxiv.org/abs/2203.14960); [Spotlight](https://arxiv.org/abs/2107.00758)

### Inferences
Diagnostic-to-fix table. The mappings are my synthesis of the sources above.

| Failure pattern | Diagnostic that reveals it | Likely fix |
|---|---|---|
| Group-specific offset (camera scores shifted) | Per-gage score distributions; per-gage optimal threshold spread with high per-gage AUC; large gage random intercept | Per-camera calibration (bias/temperature per gage), or the per-camera anchor features. Verify by reduced σ²_u / ICC and a narrower threshold spread |
| Spurious background features (model keys on camera scene, not ice) | Domino/Spotlight slices dominated by single gages; domain classifier on embeddings aligns with error slices; errors persist under site-grouped CV but not random CV | Per-camera feature normalisation (subtract a camera's mean embedding, i.e. the anchors), patch attention to focus on the water region, GroupDRO or reweighting with strong regularisation |
| Seasonal prior shift (freeze-up/breakup class mix differs) | Monthly confusion matrices; EM/BBSE monthly prior estimates vs training priors; errors shift toward the majority class | Prior correction of posteriors (EM/MLLS or BBSE, or known monthly priors). If p(x\|y) also shifts (slush, wet ice), add transitional-season training data or augmentation |
| Unusable images inflating error | Usability slice; "both models wrong" set dominated by fog/night/lens snow | Abstain/quality-gate class; report accuracy with coverage |
| Partial-ice ambiguity | Partial-ice slice confusion matrix concentrated on adjacent classes | Ordinal or soft labels; patch attention; report merged and unmerged results |
| Small-group variance (apparent worst gages are tiny) | Raw vs shrunken per-gage accuracy; wide cluster-bootstrap CIs | Report shrunken estimates and the 10th percentile, not the minimum; label more data at those gages before drawing conclusions |
| Complementary errors between methods | 2×2 overlap table; disagreement concentrated in different slices | Ensemble or gated combination, evaluated under the same grouped CV |

### Gaps
- I found no published river-ice webcam study with these specific diagnostics, so the mapping to this setting is unverified by domain literature.
- The effect of attention pooling on spurious-background reliance is not established by any source gathered here. It is a hypothesis to test with the slice and domain-classifier diagnostics.
