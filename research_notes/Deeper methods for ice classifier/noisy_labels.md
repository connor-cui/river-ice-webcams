# Learning and evaluating with noisy weak labels (USGS ice-note labels, frozen DINOv2 + logistic regression)

Notation used throughout (my own, so derivations below are consistent):
- Y = true visible state (1 = ice, 0 = open), Ỹ = crew-note label, h = classifier prediction, x = image embedding, z = covariates (month, day of season, air temperature, site).
- "Inverse" or "backward" noise rates, which is what the blind visual check measured: α = P(Y=0 | Ỹ=1) ≈ 0.083 (ice notes showing open water) and β = P(Y=1 | Ỹ=0) ≈ 0.01 (open notes showing ice).
- "Forward" flip rates, which is what Natarajan, Patrini and similar papers use: ρ₊ = P(Ỹ=0 | Y=1) and ρ₋ = P(Ỹ=1 | Y=0).
- Converting with the dev numbers (noisy prevalence π̃ = 286/1350 = 0.212; my arithmetic, not from a source):
  - P(Y=0, Ỹ=1) = 0.083 × 0.212 = 0.0176, and P(Y=1, Ỹ=0) = 0.01 × 0.788 = 0.0079.
  - Clean prevalence π = 0.212 − 0.0176 + 0.0079 ≈ 0.202.
  - ρ₊ ≈ 0.0079 / 0.202 ≈ 0.039, and ρ₋ ≈ 0.0176 / 0.798 ≈ 0.022.
  - So the forward noise is small and roughly balanced, while the backward noise (α) on the ice class is what stands out.
- These figures hold only for usable photos. The 11% unusable photos have to be excluded or handled as a third outcome before any of this is applied.

## 1. Estimating the noise transition matrix (binary, class-conditional): confident learning, anchor points, mixture-proportion estimation; behavior at n≈1,350; checking against the verified subset

### Takeaway
All three estimator families rest on the same identifiability idea: some x are "pure" ice or "pure" open, so the noisy posterior P(Ỹ=1|x) tops out at 1−α and bottoms out at β. All three need out-of-fold predicted probabilities and are biased when noise depends on the image. At n≈1,350 with 286 positives, the small verified subset is the better estimator of α and β. Algorithmic estimates are best used as a cross-check: report them next to the verified-subset binomial CI, and treat agreement as evidence that the class-conditional model is adequate.

### Cited Findings
- Confident learning (CL) estimates the joint distribution of noisy and true labels under a class-conditional noise assumption. It builds a "confident joint" from out-of-sample predicted probabilities and noisy labels, then prunes. The paper gives sufficient conditions for exact error finding and exact joint estimation, and the method is implemented in the open-source `cleanlab` package. Northcutt, Jiang & Chuang, JAIR 70 (2021), doi 10.1613/JAIR.1.12125. — [arXiv 1911.00068](https://arxiv.org/abs/1911.00068v4); [MIT DSpace record](https://dspace.mit.edu/entities/publication/39b0f8e0-b673-42c6-99f6-0af829bef7f5)
- The joint, not just the noise rates, is what lets CL count the label errors in each (true, noisy) cell. — [arXiv 1911.00068 v3](https://web3.arxiv.org/pdf/1911.00068v3)
- In practice CL flags are noisy. When human reviewers checked CL-flagged test-set candidates across 10 benchmarks, 54% were confirmed as real label errors. — [Northcutt, Athalye & Mueller, NeurIPS 2021 D&B, arXiv 2103.14749](https://arxiv.org/abs/2103.14749)
- Anchor-point / loss-correction line of work:
  - Patrini et al. (CVPR 2017) estimate the flip probabilities from the data by extending an existing noise-estimation technique to multi-class.
  - Once T is known, their correction needs only a matrix inversion and a multiplication. — [Patrini et al., CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Patrini_Making_Deep_Neural_CVPR_2017_paper.html); [arXiv 1609.03683](https://arxiv.org/abs/1609.03683)
- Mixture-proportion estimation (MPE) and identifiability:
  - Scott, Blanchard & Handy (COLT 2013) give conditions under which the true class-conditional distributions are identifiable even with non-separable classes and unknown asymmetric noise.
  - They reduce the problem to MPE and show that a unique "maximally denoised" pair of distributions satisfies the conditions. An expanded journal version is in the Electronic Journal of Statistics, 2016. — [PMLR v30 Scott13](https://proceedings.mlr.press/v30/Scott13.html); [EJS 2016](https://projecteuclid.org/euclid.ejs/1474373835)
- Ramaswamy, Scott & Tewari (ICML 2016), MPE via kernel mean embeddings:
  - Implementation only requires solving a simple convex QP a few times, and the method comes with convergence rates under a "separability" condition.
  - It is comparable to or better than competing algorithms on most benchmark datasets.
  - ICML reviewers judged it simple and easy to implement but questioned its novelty. — [PMLR v48 ramaswamy16](https://proceedings.mlr.press/v48/ramaswamy16.html); [arXiv 1603.02501](https://arxiv.org/abs/1603.02501v1); [ICML reviews](https://icml.cc/2016/reviews/960.txt)
- Elkan & Noto (2008), positive-unlabeled learning:
  - Under the selected-completely-at-random assumption, a classifier trained on labeled vs. unlabeled data predicts probabilities off by a constant factor c.
  - c is estimated as the mean predicted score on held-out labeled positives, which requires well-calibrated probabilities. — [Elkan & Noto 2008 PDF](https://members.cbio.mines-paristech.fr/~jvert/svn/bibli/local/Elkan2008Learning.pdf); [Bekker & Davis PU survey, arXiv 1811.04820](https://arxiv.org/pdf/1811.04820)
  - A later analysis reports that some of these estimators underestimate c and therefore overestimate the class prior. — [Springer, s11634-021-00444-9](https://link.springer.com/article/10.1007/s11634-021-00444-9)
- Menon et al. (ICML 2015) show the corruption parameters can be estimated from corrupted data alone, using class-probability estimation, within the mutually-contaminated-distributions framework. — [PMLR v37 menon15](https://proceedings.mlr.press/v37/menon15.html); [full version PDF](https://users.cecs.anu.edu.au/%7Eakmenon/papers/corrupted-labels/corrupted-labels-paper.pdf)
- Instance-dependent noise is not identifiable without extra assumptions. This is why Xia et al. restrict it, approximating each instance's transition matrix as a weighted mix of "part-dependent" matrices learned from anchor points. — [Xia et al., NeurIPS 2020, arXiv 2006.07836](https://arxiv.org/abs/2006.07836)

### Inferences
- **Which estimator matches which rate.**
  - In Menon's mutually-contaminated setup, the noisy positive distribution is (1−α)·P(x|Y=1) + α·P(x|Y=0). The MCD parameters are therefore exactly the backward rates α and β that the visual check measured. An MPE estimate of α is directly comparable to the 8.3% figure.
  - The CL joint gives the same quantities. α̂ = C[Y=0, Ỹ=1] / Σ C[·, Ỹ=1], where C is the calibrated confident joint.
- **Anchor estimator in this setting.**
  - The noisy posterior is η̃(x) = (1−α)·η(x) + β·(1−η(x)) under class-conditional noise. So max over x of η̃ estimates 1−α, and min over x estimates β.
  - Mid-winter full-cover images are natural ice anchors and summer open water gives open anchors.
  - At about 286 positives, a raw max is unstable. A high quantile (for example the 97th percentile of out-of-fold η̃, as in Patrini's code) is the usual fix, but it biases α̂ in a direction set by the quantile choice, so report sensitivity across quantiles.
  - A DINOv2 probe that is well separated will tend to have near-anchor points, which helps.
- **Instance-dependent bias.** The 8.3% errors are not random. They cluster at breakup, in March, and probably at partial-cover images. Every estimator above assumes noise independent of x given Y. Two consequences follow:
  - CL and anchor estimators will tend to underestimate α. Flipped examples sit in the ambiguous region, where η̃ is mid-range, rather than looking like confident open-water images with ice labels. Many flips will not be "confidently" off-diagonal.
  - MPE may also be off, because irreducibility can fail for mixed-cover images.
- **Recommended check against the verified subset** (cheap, and a reportable result):
  1. Compute α̂_CL, α̂_anchor and α̂_MPE on out-of-fold, site-grouped probabilities.
  2. Compute α_verified with a Wilson or Clopper-Pearson CI.
  3. Report whether each algorithmic estimate falls inside the CI.
  4. Separately, score `cleanlab.filter.find_label_issues` flags against the verified verdicts, giving precision and recall of flags per class and per month.
  5. A gap between α̂_CL and α_verified that is concentrated in March is itself evidence of instance- or covariate-dependent noise.
- **Precision of the verified rates** (my arithmetic):
  - The binomial SE of α from k verified ice-labeled photos is √(0.083·0.917/k): about 0.025 at k=120 and about 0.015 at k=330.
  - For β ≈ 1%, a few hundred verified open labels give a wide relative CI. If 0 of 300 are wrong, the rule-of-three 95% upper bound is ≈1%.
  - So β is mainly bounded, not estimated.
- **Implementation on CPU.** Everything is cheap with 5-fold site-grouped out-of-fold `predict_proba` from sklearn LogisticRegression on 1,350 × d embeddings:
  - Joint estimate: `cleanlab.count.estimate_joint(labels, pred_probs)` (and `compute_confident_joint`). The exact API is not verified in this search, so check the current cleanlab docs.
  - Anchor estimate: a quantile of η̃.
  - MPE: a small RKHS QP, for example scipy or cvxpy on a 1,350 × 1,350 Gram matrix, which is trivial.
- **Calibration requirement.** Calibrate the out-of-fold probabilities, for example with temperature or Platt scaling inside folds. CL, anchor and Elkan-Noto estimators all assume calibrated scores.

### Gaps
- No published benchmark was found that quantifies CL, anchor or MPE accuracy at n≈1,000–2,000 with ~8% one-sided noise. Small-sample error bars have to be produced by the project, for example by bootstrap over site-grouped folds.
- I did not open the cleanlab docs, so exact current function signatures and defaults are unverified.
- No source was found on how badly CL underestimates noise rates when flips concentrate near the decision boundary. The direction of bias stated above is my inference.

## 2. Noise-corrected evaluation: clean balanced accuracy and recall from noisy labels, with CIs; instance-dependent caveats

### Takeaway
Under class-conditional noise that is independent of the classifier's errors, noisy balanced error is affine in clean balanced error: BER_noisy = (α+β)/2 + (1−α−β)·BER_clean. This gives a one-line correction, and model rankings are preserved. The independence assumption is probably violated here, because flips concentrate where the classifier is also weakest. The more defensible estimator is a two-phase (double-sampling) design:
- Get a human-verified, stratified random subsample within (noisy label × prediction × season) cells.
- Reweight to the full test set, with bootstrap CIs.
- Report the Menon affine correction alongside it as a model-based comparison.

### Cited Findings
- Menon et al. (ICML 2015): optimizing balanced error, or AUC, on corrupted data is equivalent to optimizing it on clean data, and balanced error and AUC can be optimized without knowing the corruption parameters. — [PMLR v37 menon15](https://proceedings.mlr.press/v37/menon15.html); [full version](https://users.cecs.anu.edu.au/%7Eakmenon/papers/corrupted-labels/corrupted-labels-paper.pdf)
- Lam & Stork (IJCAI 2003), "Evaluating Classifiers by Means of Test Data with Noisy Labels":
  - Assuming a known mislabeling rate and independence between classifier and labeler, they derive how many noisy test samples are worth one clean sample, and find the number can be surprisingly low.
  - They also bound true error when the independence assumption fails. — [IJCAI 2003 proceedings](https://ijcai.org/proceedings/2003/76)
- An unbiased estimator of accuracy, precision, recall and F-score from noisy labels plus noise rates, with a confidence-interval analysis. Technical report; peer-review status unclear. — [TARS tech report (SFU)](https://www.cs.sfu.ca/~jnwang/papers/TR-TARS.pdf)
- Lee et al. (arXiv 2511.21140, preprint), "How to Correctly Report LLM-as-a-Judge Evaluations":
  - Bias-corrects naive accuracy for the judge's imperfect sensitivity and specificity using a human-labeled calibration set.
  - Their CIs include uncertainty from both the test set and the calibration set, and they propose adaptive allocation of calibration samples. Code: github.com/UW-Madison-Lee-Lab/LLM-judge-reporting.
  - The structure is the same as this project: noisy labeler, small verified set. — [arXiv 2511.21140](https://arxiv.org/abs/2511.21140)
- The Rogan-Gladen estimator corrects apparent prevalence using sensitivity and specificity.
  - Its denominator is Se+Sp−1, so it breaks down as that approaches 0, and it gives negative estimates when apparent prevalence is below 1−Sp.
  - Variance differs depending on whether Se and Sp are known or estimated.
  - A bootstrap that resamples apparent prevalence, Se and Sp from binomials and takes the 2.5th and 97.5th percentiles is a standard interval. It assumes Se and Sp are constant across the sample.
  - Profile-likelihood intervals (Hársfalvi & Reiczigel) reportedly have better coverage when Se and Sp come from independent validation samples. — [Oxford ORA paper](https://ora.ox.ac.uk/objects/uuid:396e7f7b-345c-4e07-8d54-afa3706f1d51/files/rgb19f839p); [KSH Statisztikai Szemle 2023](https://www.ksh.hu/statszemle_archive/all/2023/2023_11/2023_11_1033.pdf); [serosurvey R docs](https://rdrr.io/github/avallecam/serosurvey/man/rogan_gladen_stderr_unk.html)
- Prediction-powered inference (Angelopoulos et al., Science 382:669–674, 2023):
  - Combines abundant model predictions with a small gold-standard labeled set to give valid CIs. The worked example is Amazon deforestation.
  - It requires the gold set to be an unbiased sample. PPI++ improves efficiency. — [arXiv 2301.09633](https://pdf.arxiv.org/pdf/2301.09633); [PPI++ arXiv 2311.01453](https://arxiv.org/pdf/2311.01453); [Berkeley summary](https://vcresearch.berkeley.edu/news/how-use-ai-discovery-without-leading-science-astray)
- Northcutt et al. 2021, test-label errors:
  - Corrected test sets left overall relative rankings intact but made them fragile.
  - On corrected CIFAR-10, VGG-11 beats VGG-19 if the share of originally mislabeled test examples rises by 5%. On ImageNet, ResNet-18 beats ResNet-50 at +6%. — [arXiv 2103.14749](https://arxiv.org/abs/2103.14749)
- Menon, van Rooyen & Natarajan (Machine Learning 107, 2018):
  - For instance-dependent but label-independent noise, a classifier consistent on the noisy distribution is consistent on the clean one.
  - AUC consistency needs the noise to scale with instance difficulty. — [Microsoft Research page](https://www.microsoft.com/en-us/research/publication/learning-from-binary-labels-with-instance-dependent-noise/); [arXiv 1605.00751](https://arxiv.org/pdf/1605.00751)

### Inferences
- **Derivation of the correction** (mine; it reproduces Menon's affine result in this notation). Assume P(h | Y, Ỹ) = P(h | Y), so noise is independent of the prediction given the truth. Then:
  - Noisy recall (TPR measured against ice notes) = (1−α)·TPR + α·FPR.
  - Noisy FPR = β·TPR + (1−β)·FPR.
  - Solving the 2×2 system gives TPR = [(1−β)·TPR̃ − α·FPR̃] / (1−α−β) and FPR = [(1−α)·FPR̃ − β·TPR̃] / (1−α−β).
  - Balanced error is BER = (BER̃ − (α+β)/2) / (1−α−β).
- **Worked example.**
  - With α+β = 0.093, a measured noisy BA of 0.90 (BER̃ 0.10) gives clean BER = (0.10−0.0465)/0.907 ≈ 0.059, so clean BA ≈ 0.94.
  - Clean recall is inflated relative to noisy recall: an ice-labeled-but-open photo predicted "open" is counted as a miss against noisy labels but is correct.
  - Under this model, ranking on noisy BA = ranking on clean BA. Model selection on noisy labels is safe, and only the absolute numbers shift.
- **Why the independence assumption is doubtful here.**
  - Flips concentrate at breakup and partial cover, which are also the hardest images for the classifier, so P(h | Y, Ỹ) ≠ P(h | Y).
  - For example, among truly open photos, those with "ice" notes are probably partial-ice or slush images on which h says "ice" more often than on ordinary open photos.
  - The affine correction would then over-credit the classifier. This is the Lam & Stork "independence fails" case and the instance-dependent case of Menon 2018 and Xia 2020.
- **Recommended estimator: two-phase stratified design.**
  - **Setup.** Phase 1 is the full test pool (all photos with Ỹ and h). Phase 2 is a human-verified random subsample drawn within strata defined by (Ỹ, h) and optionally season (Dec–Feb vs. Mar–Apr).
  - **Cell estimates.** For each stratum s, estimate p_s = P(Y=1 | s) from the verified photos.
  - **Clean confusion counts.** Clean TP = Σ_s N_s·p_s over strata with h=1, and so on for the other cells. Clean recall and BA follow.
  - **What it assumes.** It does not need class-conditional or independence assumptions, only random sampling within strata. It is the binary special case of the PPI and calibration-set logic.
  - **CI.** Use a nested bootstrap: resample photos within strata in the verified set and the pool, recompute, take percentiles. Better, use a cluster bootstrap by site or site-season, because photos from the same site and visit are correlated.
- **Sample-size planning.**
  - The cells that matter most are (Ỹ=1, h=0), where the label may be wrong or the model may have missed ice, and (Ỹ=0, h=1).
  - Oversample these, because they carry nearly all the correction. The concordant cells (Ỹ=h) need fewer checks.
- **AI verdicts are a problem.** The verified verdicts were made by an AI vision model. Using them as ground truth to evaluate another vision model risks correlated errors: both may miss thin or snow-covered ice. A human-confirmed subset is needed before any "clean BA" claim.
  - Minimal step: have a person confirm a random sample of AI verdicts, stratified as above, and report human–AI agreement (Cohen's κ).
  - Or treat AI verdicts as one more weak source (Section 4).
- **Unusable photos (11%).** Report the clean metric on usable photos, plus the usable fraction, as a coverage number. If unusable photos are left inside the noisy test set, they look like "noise", which inflates α.

### Gaps
- I could not read the full text of arXiv 2511.21140 (PDF did not parse), so its exact estimator and CI formulas and its adaptive allocation rule are unverified. It is a preprint, not peer-reviewed as of this search.
- No paper was found that gives a ready-made noise-corrected balanced-accuracy CI under instance-dependent noise with a small gold set. The two-phase estimator above is standard survey and measurement-error methodology applied by me. The classic double-sampling citation (e.g. Tenenbein 1970) was not retrieved.
- The TARS report's peer-review status was not confirmed.

## 3. Noise-robust training on a linear probe: loss correction, unbiased estimators, GCE/SCE, label smoothing, reweighting; will any raise clean accuracy at ~8% asymmetric noise?

### Takeaway
Under class-conditional noise the noisy posterior is a monotone transform of the clean one, so the ranking (AUC) of an ordinary logistic probe is already consistent. Correction mainly moves the decision threshold. With ρ₊≈0.04 and ρ₋≈0.02 forward rates, a regularized convex probe, and 1,350 samples, expect at most small gains in clean balanced accuracy, likely within fold-to-fold noise. Loss correction is worth running as a cheap ablation with clean-subset evaluation, but it is unlikely to be the paper's claim.

### Cited Findings
- Natarajan, Dhillon, Ravikumar & Tewari (NIPS 2013), class-conditional binary noise:
  - **Method of unbiased estimators.** Modifies any surrogate loss so that its expectation under noisy labels equals the clean loss, with ERM bounds.
  - **Label-dependent weighting.** Reduces the problem to weighted 0-1 classification. As a result, biased SVM and weighted logistic regression are provably noise-tolerant.
  - A JMLR 2018 extension covers cost-sensitive and AM (balanced) measures. — [NIPS 2013 PDF](https://www.cs.utexas.edu/~pradeepr/paperz/learning_nl_nips.pdf); [JMLR v18 15-226](https://jmlr.csail.mit.edu/papers/v18/15-226.html)
- Patrini et al. (CVPR 2017):
  - Backward correction multiplies the loss vector by T⁻¹. Forward correction multiplies the predicted probabilities by T before the loss.
  - Both need only the transition matrix. They also show the Hessian of the loss is independent of label noise for ReLU networks. — [CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Patrini_Making_Deep_Neural_CVPR_2017_paper.pdf)
- Generalized cross-entropy (Zhang & Sabuncu, NeurIPS 2018) and symmetric cross-entropy (Wang et al., 2019):
  - GCE interpolates between CE and MAE through a Box-Cox-style parameter, motivated by MAE's robustness and poor trainability.
  - SCE adds a reverse-CE term, which is a scaled MAE.
  - Both are only partially robust. — [NeurIPS 2018 GCE](https://papers.nips.cc/paper/2018/hash/f2925f97bc13ad2852a7a551802feea0-Abstract.html); [arXiv 1805.07836](https://arxiv.org/abs/1805.07836v1); [arXiv 2006.13554 discussion](https://pdf.arxiv.org/pdf/2006.13554); [arXiv 2106.03110](https://pdf.arxiv.org/pdf/2106.03110.pdf)
  - I did not retrieve the SCE paper itself.
- Lukasik et al. (ICML 2020):
  - Label smoothing is roughly equivalent to adding symmetric label noise, yet it is competitive with loss correction under label noise.
  - Its denoising effect is linked to acting as a regularizer related to L2. — [PMLR v119 lukasik20a](https://proceedings.mlr.press/v119/lukasik20a.html); [arXiv 2003.02819](https://pdf.arxiv.org/pdf/2003.02819)
- Bootkrajang & Kabán (ECML PKDD 2012), label-noise-robust logistic regression:
  - Introduces a latent true label and learns flip probabilities γ_ab jointly with the classifier, with a convergence proof.
  - Extended to kernel logistic regression, including model selection without a trusted validation set (Pattern Recognition 2014). — [ECML PKDD 2012 (Springer)](https://link.springer.com/doi/10.1007/978-3-642-33460-3_15); [mlanthology](https://mlanthology.org/ecmlpkdd/2012/bootkrajang2012ecmlpkdd-labelnoise)
- Song et al., "Learning from Noisy Labels with Deep Neural Networks: A Survey" (IEEE TNNLS, early access 2022, print 34(11):8135–8153, 2023, doi 10.1109/TNNLS.2022.3152527):
  - Reviews 62 robust-training methods in five groups and covers evaluation methodology.
  - Most surveyed methods target memorization in deep networks. — [arXiv 2007.08199](https://arxiv.org/abs/2007.08199)
- The Frénay & Verleysen 2014 survey (IEEE TNNLS) was suggested but not retrieved in this search.

### Inferences
- **Why gains should be small.**
  - Under class-conditional noise, η̃(x) = β + (1−α−β)·η(x), which is a monotone affine map.
  - A well-specified logistic probe trained on noisy labels therefore learns the right direction w. It only shrinks the logit scale and shifts the intercept.
  - The clean-BA-optimal threshold differs from the noisy-BA-optimal threshold by an amount set by α and β. Re-thresholding (or Natarajan class weights) captures most of the possible gain.
  - GCE, SCE, co-teaching and similar methods address deep-net memorization of noisy labels. A strongly L2-regularized linear model on frozen features barely memorizes, so their rationale mostly does not apply. They also make the convex problem non-convex.
- **What could actually help: instance-dependent noise.**
  - Breakup images labeled "ice" but showing open water pull the boundary toward calling open water ice in March.
  - Removing or down-weighting those examples (CL pruning, or covariate-aware weights from Section 4) could raise clean specificity in March. That is a seasonal claim, not an aggregate-accuracy one.
- **CPU implementations, all under a minute.**
  1. **Natarajan weighted LR.** sklearn `LogisticRegression(sample_weight=...)` with label-dependent weights from ρ̂₊ and ρ̂₋.
  2. **Forward-corrected LR.** Minimize −Σ log[(Tᵀ σ(w·x))_{ỹ}] + λ‖w‖² with `scipy.optimize.minimize` (L-BFGS), or a 20-line PyTorch module. It is convex in neither case but well behaved.
  3. **Backward correction.** Same, using the loss-combination form. Watch for negative losses and overfitting, a known issue noted across the literature (not verified here).
  4. **Bootkrajang-style EM robust LR.** Alternate E-step responsibilities for the latent Y with M-step weighted LR and closed-form γ updates.
  5. **CL prune-and-retrain.** Use `cleanlab.classification.CleanLearning` wrapping the sklearn estimator, with site-grouped CV passed in.
  6. **Label smoothing.** Equivalent to soft targets, implemented as duplicated rows with fractional weights. Per Lukasik, expect it to behave like more L2, which the probe already tunes.
- **Expected outcome.** At ~4% and ~2% forward noise, differences between these and the baseline are likely on the order of 1 BA point or less. With 286 positives across 5 site folds, that is below what can be resolved. Evaluate on the verified clean subset only. Never use noisy-label BA to pick a noise-robust method, since methods that fit the noise score better on noisy labels.

### Gaps
- No study was found that measures loss correction vs. plain logistic regression on frozen foundation-model embeddings at low asymmetric noise. The "small gain" expectation is inference from theory, not a cited result.
- The primary SCE paper (Wang et al., ICCV 2019) and Frénay & Verleysen 2014 were not fetched.

## 4. Covariate- or instance-dependent noise (month, breakup) and latent-truth models combining multiple weak sources

### Takeaway
The project's noise is best described as P(Ỹ | Y, z), noise as a function of observed covariates. A concrete hypothesis is that the qualifier tracks ice at the hydraulic control, which persists after the visible surface opens at breakup. This can be fit as a latent-class / Raykar-style EM model where each source's sensitivity and specificity is a logistic function of z, with the image classifier as the "truth" model. The Dawid-Skene and Snorkel label-model family then combines crew notes, the daily-value ice qualifier, temperature, and image. The main risks are:
- strong dependence between crew notes and the daily-value qualifier
- identifiability, which a small human-verified set anchors
- circularity if the same model is then evaluated against the fused labels

### Cited Findings
- Raykar et al., "Learning From Crowds" (JMLR 11:1297–1322, 2010):
  - EM jointly estimates hidden true labels, each annotator's quality, and a classifier, with logistic regression as the base model.
  - Works without a gold standard and beats majority vote. — [JMLR v11 raykar10a](https://jmlr.org/papers/v11/raykar10a.html); [PDF](https://jmlr2020.csail.mit.edu/papers/volume11/raykar10a/raykar10a.pdf)
- Snorkel / data programming (Ratner et al., PVLDB 11(3) 2017; VLDB Journal 29:709–730, 2020):
  - Labeling functions output a label or abstain. A generative label model estimates their accuracies and correlations without ground truth, producing probabilistic labels for a discriminative end model. — [arXiv 1711.10160](https://arxiv.org/pdf/1711.10160); [VLDB J 2020](https://link.springer.com/article/10.1007/s00778-019-00552-1)
- Xia et al. (NeurIPS 2020):
  - Instance-dependent noise is not identifiable without assumptions. They make it tractable by expressing each instance's transition matrix as a combination of a few "part" matrices.
  - The structural analogue here is a few season- or covariate-regime matrices. — [arXiv 2006.07836](https://arxiv.org/abs/2006.07836)
- Menon, van Rooyen & Natarajan (2018): when noise depends on the instance but not the label, noisy-consistent classifiers remain clean-consistent. — [arXiv 1605.00751](https://arxiv.org/pdf/1605.00751)
- Bootkrajang & Kabán's latent-label logistic model is the single-source special case of the same EM structure. — [Springer](https://link.springer.com/doi/10.1007/978-3-642-33460-3_15)
- Dawid & Skene (1979, Applied Statistics 28(1):20–28, doi 10.2307/2346806) is the original latent-class EM for combining error-prone raters. — cited from prior knowledge, not retrieved in this search: [JSTOR DOI](https://doi.org/10.2307/2346806)

### Inferences
- **Covariate-dependent noise model, simplest defensible version.**
  - Model the flip as logit P(Y=0 | Ỹ=1, z) = a + b·[month=Mar/Apr] + c·(cumulative thawing degree-days) + site random effect.
  - Fit only on the verified subset, using logistic regression or a GLMM with statsmodels on CPU. With ~120–330 verified ice labels, keep it to 1–3 covariates.
  - The estimate of b is directly the "noise concentrates at breakup" claim, with a CI.
  - Then use α(z) instead of a single α in the Section 2 corrections, which makes them covariate-stratified.
- **Multi-source latent-truth model.**
  - Latent Y per photo. Sources:
    - S1 crew note
    - S2 the USGS daily-value "Ice" qualifier (or ice-affected flag) for that day
    - S3 a temperature rule, e.g. mean air temperature below 0 °C for k days → ice
    - S4 the image classifier score
    - optionally S5 the AI visual verdict
  - Each source's confusion matrix may depend on z. Fit by EM in the Raykar framework, or with Snorkel's `LabelModel` if covariates are dropped.
- **Dependence and the hydraulic-control effect.**
  - S1 and S2 are not conditionally independent: daily-value ice qualifiers are commonly informed by the same field visits (my domain inference; not verified in this search).
  - Treating them as independent would double-count. Either merge them into one source or model their correlation, which Snorkel's label model supports.
  - Both S1 and S2 measure the hydraulic-control state, a different target from visible ice. A latent-class model will settle on whichever "truth" the majority of sources agree on.
  - So the model has to be anchored to the visual definition with human-verified labels, used as fixed observed Y on that subset (semi-supervised EM).
- **Circularity.** If the image classifier is a source and the fused label then evaluates the classifier, accuracy is inflated. Evaluate only against human-verified labels held out from fitting.
- **Science claim the paper could make.** Quantify, with CIs, how often and when "Ice" field qualifiers disagree with visible ice, as a function of season and temperature. This is a measurement-semantics finding about USGS data, of interest to hydrologists using qualifiers as ice proxies. It is arguably more novel for a Climate Change AI audience than a small accuracy gain.

### Gaps
- No paper was found that specifically models river-ice or streamflow-qualifier label noise as covariate-dependent. The application appears novel, but absence of evidence from ~15 searches is not proof.
- How USGS daily-value ice qualifiers are assigned relative to field visits, and therefore how dependent S1 and S2 are, was not researched here and should be checked in USGS documentation.
- Dawid & Skene was not retrieved; the citation is from memory.

## 5. Recommendation: the 1–2 methods that add the most defensible new claim for a CCAI workshop paper, with an exact protocol

### Takeaway
1. **Noise-corrected evaluation from a human-verified stratified subsample.** Use the two-phase estimator as primary, with the Menon/Rogan-Gladen affine correction as a model-based comparison. Report clean balanced accuracy and ice recall with cluster-bootstrap CIs, next to the noisy-label numbers.
2. **A covariate-dependent noise model.** Estimate how the label-vs-visible disagreement rate α(z) varies with month and breakup, with CIs.

Together these turn "labels are noisy" into two quantified claims: the true visual accuracy is X [CI], and the field ice code departs from visible ice mostly at breakup, by Y percentage points [CI]. Noise-robust training (Natarajan weights / forward correction / CL pruning) should appear only as an ablation evaluated on the clean subset.

### Cited Findings
- Small-gold-set correction with valid CIs is an accepted framework (PPI, Science 2023), and the LLM-judge literature now asks for CIs that include calibration-set uncertainty. — [arXiv 2301.09633](https://pdf.arxiv.org/pdf/2301.09633); [arXiv 2511.21140](https://arxiv.org/abs/2511.21140)
- Noisy test labels can change conclusions about which model is better. — [Northcutt et al. 2021](https://arxiv.org/abs/2103.14749)
- The affine balanced-error relation under class-conditional noise. — [Menon et al. 2015](https://users.cecs.anu.edu.au/%7Eakmenon/papers/corrupted-labels/corrupted-labels-paper.pdf)

### Inferences — exact evaluation protocol (proposed)
1. **Freeze first.** Fix the model, the threshold-selection rule, and the test pool before any new human verification. Write the analysis plan in the repo with a date so it is preregistered in spirit.
2. **Define the target.** Y = "visible ice on the channel surface in the gauge-control field of view" plus a usability flag. Write a 1-page labeling guide with example images for partial cover, shelf ice, and slush.
3. **Draw the verification sample.**
   - Stratify the out-of-fold or held-out photos by (Ỹ ∈ {ice, open}) × (h ∈ {ice, open}) × (season ∈ {Dec–Feb, Mar–Apr}, plus Nov if present), giving 8–12 cells.
   - Sample randomly within cells. Oversample discordant cells (Ỹ≠h) to near-census, and take ≥30–40 per concordant cell.
   - Target about 300–400 photos total. For α at ±0.03 (95%) you need ≈325 ice-labeled verifications; ±0.04 needs ≈180. That is my arithmetic from the binomial SE.
4. **Human verification.**
   - A person labels blind to Ỹ and h, with the AI verdict hidden.
   - A second person, or the same person re-labeling about 50 images a week later, gives agreement (κ).
   - Report AI-verdict vs. human agreement on the same items. This also validates or retires the existing ~120–760 AI verdicts.
5. **Primary estimate.**
   - Use the two-phase stratified estimator of clean TPR, TNR and BA on usable photos (Section 2).
   - CIs by cluster bootstrap: resample sites, then photos within strata, 2,000 reps, percentile intervals.
   - Report the usable fraction separately.
6. **Secondary, model-based estimate.**
   - Estimate α and β from the verified subset, with α also estimated by CL, anchor and MPE as a cross-check.
   - Apply BER = (BER̃ − (α+β)/2)/(1−α−β) and propagate uncertainty in α and β by bootstrap.
   - If this differs materially from the step-5 estimate, that is evidence of classifier-correlated (instance-dependent) noise. Say so.
7. **Covariate-noise result.**
   - Logistic regression or GLMM of [human Y ≠ Ỹ] on season or thawing degree-days, with site as a random or cluster effect, fit on verified ice-labeled photos.
   - Weight by inverse sampling probability, since the sample is stratified by h and Ỹ.
   - Report the March/breakup odds ratio with CI.
8. **Ablation, optional.**
   - Train Natarajan-weighted LR, forward-corrected LR and CL-pruned LR with the same site-grouped folds.
   - Compare clean BA on the verified subset using paired bootstrap differences.
   - Expect differences of ≤1 point. Report them honestly, including "no significant gain".
9. **Reporting.**
   - A table of noisy BA, model-corrected BA, and two-phase clean BA, all with CIs.
   - The α(season) figure.
   - A sentence stating the assumptions: random sampling within strata, and human labels taken as the reference with measured κ.

### Gaps
- Whether the CCAI workshop reviewers would value the hydrology-semantics claim over accuracy is a judgment call; no source consulted addresses it.
- The sample sizes above assume the 8.3% rate holds. If the human check gives a different rate, recompute.
