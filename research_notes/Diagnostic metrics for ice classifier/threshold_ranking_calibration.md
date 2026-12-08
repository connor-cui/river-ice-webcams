# Threshold, ranking and calibration diagnostics for an imbalanced binary classifier (river ice vs open water)

Setting assumed throughout: about 21% positives (ice), balanced accuracy (BA) is the headline metric, and outputs are probabilities that feed a review flag and a temporal HMM. Models are class-weighted logistic regression and small neural heads on frozen DINOv2 features.

Notation: TP, FP, TN, FN; sensitivity (recall, TPR) = TP/(TP+FN); specificity (TNR) = TN/(TN+FP); prevalence pi = P/(P+N), about 0.21 here.

## Threshold-free vs threshold-dependent metrics: definitions, and when BA drops while AUROC holds vs both drop

### Takeaway
AUROC and average precision (AP) are computed from the ranking of scores only. Any strictly monotone rescaling of the scores leaves them unchanged. BA, MCC, kappa, F1 and Youden's J at a fixed threshold depend on where the cut-off sits. So BA falling while AUROC/AP hold points to a threshold or calibration problem, which recalibration or re-thresholding can fix. BA falling together with AUROC/AP points to a ranking (feature or representation) problem that no threshold change can fix.

### Cited Findings
**Definitions**
- Balanced accuracy is "the macro-average of recall scores per class". In the binary case BA = 1/2 (TP/(TP+FN) + TN/(TN+FP)), the mean of sensitivity and specificity. sklearn's `adjusted=True` rescales it so that chance scores 0 — [scikit-learn model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- sklearn calls binary balanced accuracy "also known as Youden's J statistic, or informedness". Strictly, J = sensitivity + specificity − 1 = 2·BA − 1, which is the binary `adjusted=True` value (derived from the formulas above). — [scikit-learn model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Binary MCC = (TP·TN − FP·FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)), ranging from −1 to +1. In the multiclass form the minimum lies between −1 and 0. — [scikit-learn model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Chicco & Jurman (2020): accuracy and F1 "can dangerously show overoptimistic inflated results, especially on imbalanced datasets". MCC scores high only if the prediction does well in all four confusion-matrix categories. F1 ignores true negatives and changes if the classes are swapped; MCC does not. — [Chicco & Jurman 2020, BMC Genomics (PMC6941312)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6941312/) (abstract-level claims, retrieved via search snippets; the full text was blocked by a browser check)
- Later work by the same authors compares MCC with balanced accuracy, informedness and markedness (BioData Mining 2021). A 2023 paper argues that MCC is "the only rate that maximizes all the four basic rates" and should replace ROC AUC. — [Chicco & Jurman 2023, BioData Mining](https://link.springer.com/content/pdf/10.1186/s13040-023-00322-4.pdf); [2021 BioData Mining record](https://api.crossref.org/works/10.1186%2FS13040-021-00244-Z)
- Cohen's kappa in sklearn "is intended to compare labelings by different human annotators, not a classifier versus a ground truth". It ranges from −1 to 1, and values above 0.8 are generally considered good agreement. — [scikit-learn model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Macro F1 is the arithmetic mean of the per-class F scores. Weighted F1 weights each class's F by its support, so under imbalance it is dominated by the majority class. Micro-averaged P/R/F over all labels equals accuracy. — [scikit-learn model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Binary `roc_auc_score` takes continuous scores (`predict_proba[:,1]` or `decision_function`). `max_fpr` gives a partial AUC when high FPR is not tolerable. — [scikit-learn model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html)

**PR curve and average precision**
- AP = Σ_n (R_n − R_{n−1}) P_n, a step-wise sum. "With random predictions, the AP is the fraction of positive samples." sklearn deliberately does not interpolate linearly: Davis & Goadrich (2006) and Flach (2015) show linear interpolation in PR space is "overly-optimistic", which is what trapezoidal `auc(recall, precision)` does. — [scikit-learn model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Saito & Rehmsmeier (2015): on imbalanced data, PR plots are more informative than ROC plots. The PR random baseline is y = P/(P+N) (0.5 balanced, about 0.09 at 1:10), so the AUC-PR of a random classifier equals prevalence, not 0.5. ROC curves do not move with class balance, which can make a poor classifier look acceptable. Interpolation between PR points is non-linear (following Davis & Goadrich 2006). — [Saito & Rehmsmeier 2015, PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432)

**Rank invariance (why AUROC can hold while BA drops)**
- sklearn notes that sigmoid (Platt) calibration is strictly monotonic and "keep[s] the ranking and thus AUC scores". Isotonic regression introduces ties and can change AUC slightly. — [scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html)
- DeLong et al. (1988) treat the nonparametric AUC as a generalized U-statistic (Mann–Whitney type) computed on case–control pairs. — [DeLong et al. 1988, Biometrics 44(3):837–845 (Duke record)](https://scholars.duke.edu/publication/712661)

### Inferences
- **Diagnostic rule A (calibration/threshold failure):** AUROC and AP are within noise of the baseline, but BA drops at the deployed threshold (for example 0.5). Look at sensitivity and specificity separately. If sensitivity rose and specificity fell, scores shifted up relative to the threshold. If the reverse happened, they shifted down. The ranking is intact. Fix: re-tune the threshold on held-out data, recalibrate (Platt/temperature), or apply a prior correction. Retraining is not needed.
- **Diagnostic rule B (ranking failure):** AUROC and AP both drop and BA drops. The best-threshold BA (from a sweep) drops too. The representation or head separates the classes less well. Fix: features, head capacity, regularisation, data or labels. Changing the threshold will not recover it.
- **Diagnostic rule C (AP drops, AUROC holds):** The two can disagree because AP is driven by the top of the ranking (precision among the highest-scored items), while AUROC weights all pairs equally. A drop in AP with stable AUROC suggests more high-scoring negatives, such as confident false alarms from snow, glare or fog. That matters for a review flag that ranks top-k.
- **Check "BA at the BA-optimal threshold" alongside "BA at the deployed threshold".** The gap between the two measures the threshold or calibration loss alone. If the best-threshold BA also fell, the problem is ranking.
- Report MCC next to BA. BA ignores precision, while MCC penalises a flood of false positives through the FP and FN terms. A variant that trades precision for recall can keep BA flat while MCC moves.
- Kappa and MCC depend on prevalence, while BA and J do not. If test folds differ in ice prevalence (different winters or sites), kappa, MCC and F1 move for that reason alone. Read BA and J for model quality and MCC for deployed usefulness at the true prevalence.
- Always print AP next to the prevalence baseline (about 0.21). An AP of 0.6 is about 2.9 times the baseline, while AUROC's chance level is always 0.5.

### Gaps
- I could not access the full text of Chicco & Jurman 2020 (PMC and Springer blocked automated fetch). Claims come from the abstract as quoted in search results.
- I found no single peer-reviewed source that states diagnostic rules A, B and C as an explicit decision table. They are inferred from the rank-invariance property and the definitions above.

## Threshold sweeps: BA-optimal threshold, drift across folds and from 0.5, cost curves, and what drift means

### Takeaway
For a binary classifier, the BA-optimal threshold is the point on the ROC curve that maximises Youden's J (sensitivity + specificity − 1). If the model's probabilities were calibrated to a 21% prior, that point would usually sit well below 0.5. With class weighting it moves toward 0.5. When the optimal threshold drifts between folds while AUROC is stable, the scores are being shifted or rescaled (prior shift or calibration shift) rather than reordered.

### Cited Findings
- sklearn predicts positive when P(y|X) > 0.5 (or decision_function > 0). The docs say these hard-coded rules "are most certainly not ideal for most use cases". — [scikit-learn: tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- `TunedThresholdClassifierCV` picks the threshold that maximises a chosen metric using internal cross-validation (5-fold stratified by default). By default the metric is balanced accuracy. The docs warn: "You should never use the same data for training the classifier and tuning the decision threshold due to the risk of overfitting." `cv="prefit"` should only be used with a separate validation set. — [scikit-learn: tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- `FixedThresholdClassifier` sets a manual threshold. `metric_at_thresholds` computes metrics at every unique score threshold, which is useful when several metrics matter. In a cost-sensitive example the tuned threshold came out around 0.02 instead of 0.5. — [scikit-learn: tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- Drummond & Holte (2006) introduced cost curves, which plot expected cost (or error rate) over the full range of class distributions and misclassification costs. Unlike ROC curves, they show performance directly on the y-axis. They also support confidence intervals and significance tests for performance differences. — [Drummond & Holte 2006, Machine Learning 65(1):95–130 (author PDF)](https://www.site.uottawa.ca/~cdrummon/pubs/ML_2006.pdf); [DOI](https://doi.org/10.1007/s10994-006-8199-5)
- Saerens, Latinne & Decaestecker (2002): when class priors at deployment differ from training, the posteriors "rely on the a priori probabilities of the training set" and are no longer valid. They give an EM procedure that rescales the outputs to the new priors without retraining, and it can estimate unknown new priors. — [Saerens et al. 2002, Neural Computation 14(1):21–41 (ULB PDF)](https://dipot.ulb.ac.be/dspace/bitstream/2013/68391/1/Decaestecker_NeuralComp02.pdf)
- King & Zeng (2001) give a "prior correction" for logistic regression: shift the intercept to account for the difference between the sample event rate and the population event rate. Weighting is the alternative. — [King & Zeng 2001, Political Analysis (Harvard)](https://gking.harvard.edu/publication/logistic-regression-in-rare-events-data/); [summary in Bayesian notes](https://jrnold.github.io/bayesian_notes/rare-events.html)
- SAS notes that intercept adjustment by weighting and by offset are "not equivalent", and that weighting seems to do better when the model is misspecified. — [SAS Usage Note 22601](https://support.sas.com/kb/22/601.html)

### Inferences
- **Class weighting moves the operating point.** With `class_weight='balanced'`, the loss treats the classes as if they were 50/50, so the effective training prior is 0.5 rather than 0.21. In logit terms, that shifts scores up by about log(0.79/0.21) ≈ 1.3 relative to an unweighted model. Threshold 0.5 on the weighted model then behaves roughly like threshold 0.21 on an unweighted, calibrated model. This is why a weighted model's BA-optimal threshold often sits near 0.5. This follows from the King & Zeng and Saerens prior arguments; it is not stated verbatim in either source.
- **What drift means:**
  - The fold-optimal threshold moves, but AUROC and the sens/spec curve shape are stable across folds. The score distribution is shifting, most likely from prior shift (folds or winters with more or less ice) or calibration shift (one fold's scores more extreme). The fix is a single threshold tuned on pooled out-of-fold predictions plus recalibration, or a per-deployment prior correction (Saerens EM).
  - The optimal threshold is far from 0.5 for an unweighted model. That is expected under 21% prevalence and is not a bug. For a class-weighted model, a large departure from 0.5 suggests the weighting and the model's calibration interact badly, for example an over-regularised head.
  - The threshold is flat across folds but BA differs. This is a ranking problem (fold-specific difficulty such as different cameras or lighting).
- **Practical recipe:** take out-of-fold probabilities from grouped CV and sweep the threshold over [0, 1]. Plot BA, sensitivity, specificity, precision and MCC against threshold. Record the argmax-BA threshold per fold and report its mean ± SD and its distance from 0.5. Also check how flat the BA curve is near its peak. A flat plateau means drift is harmless; a sharp peak means drift costs BA.
- Cost curves (or simply expected cost vs threshold) are the right view if review-flag false alarms and missed ice have known, unequal costs. They also show which of two models wins under which cost or prevalence.

### Gaps
- I found no published guidance on what amount of threshold drift between folds is "acceptable". It is application-specific. Use bootstrap CIs of the optimal threshold as an empirical yardstick.

## Calibration: Brier and Murphy decomposition, log loss, ECE variants, slope and intercept, reliability diagrams, and over- vs under-confidence downstream

### Takeaway
Calibration should be judged with a proper scoring rule (Brier or log loss), broken into reliability and resolution, plus a reliability diagram with equal-mass bins and a logistic recalibration fit (intercept ≈ 0, slope ≈ 1). Plain equal-width ECE is popular but flawed and binning-sensitive. Class-weighting and resampling are known to inflate minority-class probabilities, which pushes the calibration intercept away from 0.

### Cited Findings
**Brier score and the Murphy decomposition**
- Binary Brier score BS = (1/N) Σ (f_t − o_t)². Murphy (1973) decomposition: BS = REL − RES + UNC, where REL = (1/N) Σ_k n_k (f_k − ō_k)² (lower is better; 0 is perfectly calibrated), RES = (1/N) Σ_k n_k (ō_k − ō)² (higher is better), and UNC = ō(1 − ō), which depends only on outcomes. The two-term form is BS = CAL + REF, where REF = (1/N) Σ_k n_k ō_k(1 − ō_k) relates to discrimination/AUC. — [Wikipedia: Brier score](https://en.wikipedia.org/wiki/Brier_score), citing [Murphy 1973, J. Applied Meteorology 12(4):595–600](https://doi.org/10.1175/1520-0450(1973)012%3C0595:ANVPOT%3E2.0.CO;2)
- With pi ≈ 0.21, UNC = 0.21 × 0.79 ≈ 0.166. This is the Brier score of always predicting the base rate, the natural "skill = 0" reference (computed from the formula above).
- sklearn: Brier and log loss are strictly proper and mix calibration (reliability), discrimination (resolution) and data randomness (uncertainty). "A lower Brier loss … does not necessarily mean a better calibrated model, it could also mean a worse calibrated model with much more discriminatory power." — [scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html)
- Binary log loss = −(y log p̂ + (1 − y) log(1 − p̂)). It is non-negative and punishes confident errors without bound. — [scikit-learn model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html)

**ECE variants**
- Guo et al. (2017): modern neural networks are poorly calibrated. Depth, width, weight decay and batch norm affect calibration. Temperature scaling, a single-parameter variant of Platt scaling, is "surprisingly effective". They popularised equal-width-bin ECE and reliability diagrams. — [Guo et al. 2017, arXiv:1706.04599 / ICML](https://arxiv.org/abs/1706.04599)
- The standard ECE formula is Σ_m (|B_m|/n)·|acc(B_m) − conf(B_m)| over M equal-width confidence bins; MCE is max_m |acc − conf|. This is attributed to [Guo et al. 2017](https://arxiv.org/abs/1706.04599), but the formula could not be extracted from the PDF in this session (see Gaps).
- Nixon et al. (2019), "Measuring Calibration in Deep Learning": ECE has "numerous flaws". They study which class probabilities to score (all vs max), thresholding, class-conditional evaluation, bin count, adaptive (density-based, equal-mass) binning and the L1 vs L2 norm. They recommend conditioning on class, using L2, and using adaptive binning, which makes rankings more stable as the bin count changes. The choice of metric can "drastically" change which recalibration method looks best. — [Nixon et al. 2019, arXiv:1904.01685](https://arxiv.org/abs/1904.01685)
- In sklearn `calibration_curve`, `strategy='uniform'` gives "bins [that] have identical widths" and `'quantile'` gives bins with "the same number of samples". The default is `n_bins=5`, and empty bins are dropped. It returns `prob_true` (fraction of positives per bin) and `prob_pred` (mean predicted probability per bin). — [sklearn.calibration.calibration_curve](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html)
- Reliability diagram: the fraction of positives (y) against the mean predicted probability (x) per bin. Under-confident and over-confident models deviate in opposite directions; for example, GaussianNB "tends to push probabilities to 0 or 1". — [scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html)

**Calibration slope and intercept (logistic recalibration / Cox)**
- Van Calster et al. (2016) define a calibration hierarchy:
  - **mean** ("calibration-in-the-large": mean predicted risk vs observed rate)
  - **weak** (calibration intercept ≈ 0 and slope ≈ 1, from a logistic regression of the outcome on logit(predicted risk))
  - **moderate** (observed rate matches predicted risk at every risk level, checked with a flexible calibration curve)
  - **strong** (matches within every covariate pattern; "utopic")

  Moderate calibration is proven to guarantee non-harmful decision making. — [Van Calster et al. 2016, J Clin Epidemiol 74:167–176 (EUR repository)](https://repub.eur.nl/pub/87511); [SMDM abstract](https://smdm.confex.com/smdm/2015mo/webprogram/Paper9076.html); [CalibrationCurves R vignette](https://cran.r-project.org/web/packages/CalibrationCurves/vignettes/CalibrationCurves.html)
- Van Calster et al. (2019), "Calibration: the Achilles heel of predictive analytics", BMC Medicine, is the practical companion paper. — [PMC6912996](https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996/) (full text blocked to automated fetch; see Gaps)

**Recalibration methods**
- Platt/sigmoid: p = 1/(1 + exp(A·f + B)). It works best with small samples or when errors are symmetric. It can struggle under strong imbalance because the outputs "do not have equal variance". Isotonic corrects any monotonic distortion but overfits small data. It is roughly as good or better once you have more than about 1,000 samples. Temperature scaling learns a single T and "does not alter the accuracy". The calibrator must be fit on data disjoint from the classifier's training data; otherwise it is biased. — [scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html)

**Class-imbalance correction harms calibration**
- van den Goorbergh et al. (2022, JAMIA) compared no correction, random under-sampling, over-sampling and SMOTE in standard and ridge logistic regression. Corrections produced overestimated probabilities (miscalibration) and no AUROC gain. Carriero et al. (2025, Statistics in Medicine) extended this to ML models and found uncorrected models had "equal or better calibration" across scenarios. — [van den Goorbergh et al. 2022, JAMIA (PMC9382395)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9382395/); [arXiv:2202.09101](https://arxiv.org/abs/2202.09101); [arXiv:2404.19494 (Carriero et al.)](https://arxiv.org/abs/2404.19494v1)

### Inferences
- **Reading the slope and intercept.** Fit logit(P(y=1)) = a + b·logit(p̂) on held-out data.
  - Intercept a < 0 with b ≈ 1: the model systematically over-predicts ice. This is the expected signature of `class_weight='balanced'`. Fix with a prior or intercept correction, or recalibrate. Ranking is unaffected.
  - b < 1: predictions are too extreme (over-confident or overfit), which is typical of neural heads. Fix with temperature scaling or Platt.
  - b > 1: predictions are too moderate (under-confident or over-regularised).

  This is the standard reading in the Van Calster line of work. The fit itself is weak calibration in the 2016 hierarchy; the direction-of-slope interpretation comes from that literature, and the abstracts retrieved here confirm only the targets (≈0 and ≈1).
- **Use the decomposition to separate failure types between two models:**
  - REL up and RES flat: calibration regressed; recalibrate.
  - RES down: ranking or resolution regressed; this matches a drop in AUROC.
  - UNC changes only if the evaluation set's prevalence changed. If two models are compared on different splits, UNC differences make the raw Brier scores incomparable.
- **ECE choices for this project:**
  - Use equal-mass (quantile) bins. With 21% ice and a weighted model, equal-width bins can leave the high-probability bins nearly empty.
  - Report classwise ECE for ice and open water separately.
  - Show bin counts on the reliability diagram.
  - Prefer Brier/log loss plus slope/intercept as primary, with ECE as secondary (per Nixon et al.).
- **Downstream effects:**
  - **HMM.** If classifier probabilities are used as emission evidence, an over-confident model (b < 1) pushes posteriors toward 0 or 1. The emissions then overwhelm the transition matrix, so the HMM smooths less and passes through single-frame false alarms (glare or fog frames flipping state). An under-confident model (b > 1) lets the transition prior dominate, which over-smooths and delays detection of real freeze-up or break-up.
  - **Base-rate correction for the HMM.** A class-weighted model's inflated ice probabilities bias the HMM toward the ice state unless the probabilities are prior-corrected. In hybrid HMM practice, posteriors are usually divided by class priors to get scaled likelihoods (see Gaps on sourcing).
  - **Review flag.** If the flag fires on a probability band (for example 0.4–0.6 = "uncertain"), the band only means what it says if the model is calibrated. Over-confidence shrinks the uncertain band, so fewer frames get reviewed and errors are missed. Under-confidence floods review.
- Recalibrate after choosing the model but before tuning the HMM and the flag thresholds. Re-tune the BA threshold on the recalibrated scores. Platt and temperature scaling are monotone, so AUROC is unchanged.

### Gaps
- I could not extract the exact ECE/MCE formula text from Guo et al. 2017 (the PDF did not parse). The formula given is the widely used definition but was not verified against the paper text in this session.
- I could not access the full text of Van Calster 2019 (BMC Medicine) or Van Calster 2016 beyond abstracts and secondary summaries. Specific sample-size advice (for example, about 200 events and non-events for calibration curves) and the Hosmer–Lemeshow critique were not verified.
- Nixon et al.'s exact named metrics (SCE, ACE, TACE) were not visible in the abstract retrieved; only the design recommendations are cited.
- I found no peer-reviewed source here on using classifier posteriors as HMM emissions (hybrid HMM/ANN scaled likelihoods, for example Bourlard & Morgan). The HMM points are inference and need a source if they go in the final report.

## Score-distribution diagnostics: class-conditional histograms, separation and overlap, KS statistic

### Takeaway
Plot histograms or KDEs of p̂ (or the logit) separately for true-ice and true-water frames. The overlap region is where errors happen. The horizontal position of the threshold tells you about calibration and threshold placement, and the amount of overlap tells you about ranking. KS (the maximum vertical gap between the two class-conditional CDFs) summarises separation without a threshold.

### Cited Findings
- Two-sample KS statistic: "the maximum absolute difference between the empirical distribution functions of the samples". The null hypothesis is that the two distributions are identical. — [SciPy ks_2samp docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html)
- AUROC equals the Mann–Whitney/U-statistic probability that a random positive outscores a random negative, which DeLong's method builds on. It is therefore also a measure of overlap between the two class-conditional score distributions. — [DeLong et al. 1988 (Duke record)](https://scholars.duke.edu/publication/712661); [Stata Journal comparison of AUC methods](https://ageconsearch.umn.edu/record/116008/files/sjart_st0020.pdf)

### Inferences
- The KS statistic equals the maximum over thresholds of (TPR − FPR), which is the maximum Youden's J. So KS = 2·BA_max − 1, and the KS-maximising threshold is the BA-optimal threshold. This follows because the CDF of negatives at t is 1 − FPR(t) and the CDF of positives is 1 − TPR(t). One plot (two CDFs) therefore gives BA_max, the BA-optimal threshold and the overlap.
- **Patterns to look for:**
  - **Both class histograms shift right together** (water frames moving toward 0.3–0.5): calibration or prior shift. This is typical of class weighting. AUROC is unchanged and BA at 0.5 is affected.
  - **The histograms spread toward each other** (more water mass in the ice region): ranking loss. AUROC, AP and KS all drop.
  - **Bimodal negatives** (a cluster of open-water frames with high p̂): a specific confounder subgroup such as snow on the bank, glare, night or fog. Slice by metadata (camera, time of day, month) to find it. AUROC may hide this, but AP and precision at the top will show it.
  - **Mass piled at 0 and 1 with errors among them:** over-confidence. Expect calibration slope < 1, high log loss, and HMM over-trust.
- Plot on the logit scale as well as the probability scale. Differences near 0 and 1 are compressed on the probability scale.

### Gaps
- I did not retrieve a peer-reviewed source that explicitly proves KS = max Youden J for binary score distributions. It follows from the definitions above but should be cited (for example from a credit-scoring or ROC textbook) if used in the final report.

## Comparing two models on the same data: paired bootstrap, McNemar, DeLong, and grouped (cluster) versions

### Takeaway
Two models evaluated on the same frames are paired, so use paired tests. Use McNemar for the 2×2 disagreement table at fixed thresholds, DeLong for correlated AUROCs, and a paired bootstrap for BA, AP, Brier, ECE and threshold. Webcam frames are strongly autocorrelated within camera, day and season, so resample whole clusters (blocks of days or camera-seasons), not frames. Otherwise CIs will be far too narrow.

### Cited Findings
- Dietterich (1998) assessed five approximate tests for comparing learning algorithms. McNemar's test has acceptable Type I error when the algorithms can be run only once. With 10 runs, 5×2cv is preferred and slightly more powerful. The difference-of-proportions test and the paired t-test on random resampled splits had high Type I error and should not be used. — [Dietterich 1998, Neural Computation 10(7):1895–1923 (author PDF)](https://web.engr.oregonstate.edu/~tgd/publications/dietterich-approximate-statistical-tests-nc1998.pdf)
- Demšar (2006) notes the community moved from paired t-tests over CV folds to McNemar and 5×2cv after Dietterich. — [Demšar 2006, JMLR 7](https://jmlr2020.csail.mit.edu/papers/volume7/demsar06a/demsar06a.pdf)
- DeLong, DeLong & Clarke-Pearson (1988) give a nonparametric test for the difference between two or more correlated ROC AUCs measured on the same individuals. It uses generalized U-statistic theory to estimate the covariance matrix of the AUCs. — [DeLong et al. 1988, Biometrics 44(3):837–845, DOI 10.2307/2531595 (Duke record)](https://scholars.duke.edu/publication/712661); [Stata Journal comparison](https://ageconsearch.umn.edu/record/116008/files/sjart_st0020.pdf)
- Obuchowski (1997) extends DeLong's structural-components approach to clustered data (several correlated observations per unit). It uses Rao–Scott design-effect and effective-sample-size ideas and supports comparing two correlated ROC curves. An R implementation is available from the Cleveland Clinic. — [Obuchowski 1997, Biometrics 53:567–578 (clusteredROC help, Cleveland Clinic)](https://www.lerner.ccf.org/quantitative-health/documents/clusteredROC_help.pdf)
- Drummond & Holte note that cost curves allow confidence intervals and significance tests for differences in classifier performance. — [Drummond & Holte 2006](https://www.site.uottawa.ca/~cdrummon/pubs/ML_2006.pdf)

### Inferences
- **McNemar.** At each model's own deployed threshold, count b = (A right, B wrong) and c = (A wrong, B right). The test uses only discordant frames: (|b − c| − 1)²/(b + c), or an exact binomial test. It tests a difference in overall error, which under imbalance is dominated by the water class. To test BA, run McNemar separately on ice frames (a sensitivity difference) and on water frames (a specificity difference). That also shows whether a variant traded precision for recall.
- **DeLong.** Use it for "did the ranking change?". A non-significant AUROC difference combined with a significant BA difference is statistical support for diagnostic rule A (threshold or calibration problem).
- **Paired cluster bootstrap (recommended general tool).** Resample clusters (for example camera × week, or camera × season) with replacement. For each resample, compute the metric difference (BA_A − BA_B, AP, Brier, ECE, optimal threshold) on the same resampled set for both models. Report the 95% percentile CI of the difference. This handles any metric, including threshold-dependent ones and the BA-optimal threshold, and respects autocorrelation. If the threshold is tuned, re-tune it inside each bootstrap resample, or report that it was held fixed.
- **Grouped versions.** Plain McNemar and DeLong assume independent frames. With autocorrelated webcam frames, use Obuchowski's clustered AUC for AUROC and the cluster bootstrap for everything else. A cluster-level permutation test (swap A and B labels within each cluster) is another option for McNemar-style hypotheses.
- Keep the CV group splits used for model selection (camera or season) separate from the clusters used for bootstrap CIs on the final test set. If both use the same unit, results are easy to read.

### Gaps
- I did not retrieve a peer-reviewed source specifically on the clustered or block bootstrap for classifier metric differences, or on a clustered McNemar test (for example Eliasziw & Donner, or Durkalski et al.). Those recommendations are inference and should be sourced before going in the final report.
- I did not retrieve sources on multiple-comparison control when many variants are compared (for example Demšar's Friedman/Nemenyi approach applies across datasets, not variants on one dataset).
