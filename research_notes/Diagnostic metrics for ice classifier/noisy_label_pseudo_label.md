# Diagnostics for noisy-label, weak-supervision (EM label model) and pseudo-labelling pipelines (river-ice webcam classifier)

Scope note: the "Cited Findings" bullets are backed by the linked source (mostly read from abstracts or official docs). Anything I derived, or applied to the ice setting (crew notes, temporal EM "witness model", USGS qualifier, AI photo verdict), is in "Inferences" and has no citation, because it is my reasoning and not a published result.

---

## 1. Evaluating against noisy labels: corrected metrics, clean subsets, second references, agreement metrics, and the cap that noise puts on measurable accuracy

### Takeaway
When the reference labels are wrong, metrics computed against them are biased and can even reorder models. The standard fixes are: (a) score on a small hand-checked clean subset, (b) correct the confusion matrix using known or estimated reference error rates, or (c) fit a latent-class model over two or more imperfect references. Each fix assumes the classifier's errors and the reference's errors are independent once the true state is known. That assumption breaks when the classifier was trained on the same noisy source, or when both "look at" the same ambiguous photo.

### Cited Findings
- Label errors in widely used test sets average at least 3.3% across 10 datasets, and at least 6% of the ImageNet validation set is mislabeled. — [Northcutt et al. 2021, Pervasive Label Errors in Test Sets](https://arxiv.org/abs/2103.14749)
- Test-label noise can reorder models. On corrected labels, ResNet-18 beats ResNet-50 if the share of mislabeled test examples rises by just 6%. On CIFAR-10, VGG-11 beats VGG-19 with a 5% rise. The authors recommend evaluating on correctly labeled test sets, especially for noisy real-world data. — [Northcutt et al. 2021](https://arxiv.org/abs/2103.14749)
- Lam & Stork (IJCAI 2003) studied evaluating classifiers on cheap, noisy test labels. They derive how many noisy test samples, on average, are worth one perfectly labeled sample, and they consider estimating the error rate and confusion matrix from noisy labels. — [Lam & Stork 2003, IJCAI](https://ijcai.org/proceedings/2003/76) (I could not read the full text, so I can't check their exact correction formulas; see Gaps.)
- In diagnostic-test methodology, an error-prone reference misclassifies subjects and biases the measured accuracy of the test under study. This is called "imperfect gold standard bias". Composite reference standards, discrepant analysis and latent class models are the usual alternatives. — [Umemneku Chikere et al., review (arXiv 1608.06677)](https://www.arxiv.org/pdf/1608.06677)
- Latent class models that assume the tests are conditionally independent given the true state give biased sensitivity/specificity estimates and poor interval coverage when that assumption is violated. The authors recommend modelling dependence even when its presence is uncertain, because doing so costs little precision. — [Keddie et al. 2023, BMC Med Res Methodol](https://bmcmedresmethodol.biomedcentral.com/articles/10.1186/s12874-023-01873-0); [PMC version](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9999546/)
- Inferences are reasonably robust to misspecified dependence when the imperfect reference has high sensitivity and specificity (Albert 2009, as cited). — [PMC3530625](https://pmc.ncbi.nlm.nih.gov/articles/PMC3530625)
- Analytic work on three-test latent class models shows the same bias from ignored conditional dependence. — [PubMed 17085745](https://pubmed.ncbi.nlm.nih.gov/17085745/)
- Cohen's kappa paradox: kappa can be low despite high percent agreement when the category distribution is skewed (high prevalence), and it can be higher for asymmetric imbalanced marginals than for symmetric ones (Feinstein & Cicchetti 1990). Proposed remedies: report positive and negative agreement separately, PABAK plus prevalence and bias indices (Byrt et al.), or Gwet's AC1. — [High Agreement and High Prevalence: The Paradox of Cohen's Kappa (PMC5712640)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5712640/); [BMC Med Res Methodol 14:100](https://bmcmedresmethodol.biomedcentral.com/articles/10.1186/1471-2288-14-100)
- Confident learning estimates the joint distribution of noisy (given) labels and unknown true labels under a class-conditional noise assumption. It then prunes or ranks likely label errors, so it can be used to find which reference labels to hand-check. — [Northcutt, Jiang & Chuang, Confident Learning (JAIR 2021)](https://arxiv.org/abs/1911.00068)

### Inferences
- **Noise ceiling (derived, binary case).** Let the reference flip the true label with rate e, independently of the classifier's errors. Then measured agreement = a(1-e) + (1-a)e, where a is true accuracy. A perfect classifier would score only 1-e, and the measured gap between two models shrinks by a factor (1-2e). The setting's figure is that 8-13% of crew "ice" labels contradict the photo. With that rate, a perfect classifier would show a precision/recall penalty of roughly that size on the "ice" class when scored against crew labels. The direction depends on which metric the corrupted positives enter: a crew "ice" on an open-water photo turns a correct "no ice" prediction into a false negative, so it lowers measured recall.
- **Correction formula (derived).** P(classifier=c, reference=r) = Σ_y P(y)·P(c|y)·P(r|y). If the reference confusion P(r|y) is known (from a hand-checked subset), this linear system can be inverted for the classifier's true confusion P(c|y). This is the "noise-corrected metric". It is only valid under conditional independence.
- **Second reference (AI photo verdict).** Treat crew labels and the AI verdict as two imperfect references. Report the classifier's precision/recall against each, plus a 2x2 (or 3x3) table of classifier x AI verdict x crew label. The cells where crew and AI disagree are where most of the measurement uncertainty sits, and they are the cheapest place to spend hand-labelling effort.
- **Dependence warnings specific to this setup:**
  - The image classifier and the AI verdict both judge the same photo, so their errors are probably correlated on hard images (fog, glare, night, snow on banks, shelf ice at the edge). Agreement between them overstates accuracy.
  - The student was trained on crew labels and EM posteriors, so its errors correlate with crew-label errors. Scoring it against crew labels rewards reproducing crew mistakes.
  - If held-out days' crew notes or qualifier values fed into the EM, then evaluating against EM posteriors is circular.
- **Recommended evaluation stack:**
  1. A small hand-verified "gold" photo set, stratified to over-sample crew/AI disagreements, with sampling weights so metrics can be reweighted to the population.
  2. Precision/recall/F1 against gold (primary).
  3. The same metrics against crew labels and against the AI verdict (secondary; report the gaps).
  4. Kappa between every pair of sources, alongside raw agreement, positive and negative agreement, and PABAK, because ice prevalence is seasonal and skewed.
- **Use Northcutt's finding operationally.** The v1 vs v2 comparison (precision 0.79 -> 0.70) should be repeated on the gold set. If the ranking flips or the gap shrinks a lot, the difference was partly reference noise.

### Gaps
- I did not obtain the full Lam & Stork text, so their specific estimator and "equivalent clean samples" formula are not reproduced here.
- I found no published source that quantifies the error correlation between a vision-language "AI verdict" and a CNN trained on the same photos. That has to be measured on the gold set.

---

## 2. Label-model diagnostics: learned source accuracies and confusions, coverage, overlap and conflict, source dependence and double counting, degenerate EM solutions, convergence and identifiability

### Takeaway
A label model is only as good as its independence and identifiability assumptions. The core diagnostics are:
- per-source coverage, overlap and conflict (Snorkel LFAnalysis);
- the label model's learned accuracies compared with empirical accuracies on a small gold set;
- checks for one source absorbing the latent variable (degenerate solution);
- multiple initializations for label switching and local optima.

A near-perfect learned accuracy for one source (the qualifier's ~0.5% error) is a red flag, not good news. The usual fixes are separate latent variables for different constructs, modelled dependencies, priors on confusion matrices, or down-weighting that source.

### Cited Findings
- Snorkel `LFAnalysis` definitions:
  - **coverage**: the fraction of examples each LF labels; `label_coverage` is the fraction of data points with at least one label.
  - **overlap**: an example that at least one other LF also labels.
  - **conflict**: an example that at least one other LF gives a different non-abstain label.
  - **polarity**: the set of unique non-abstain labels each LF emits.
  - **empirical accuracy**: accuracy against a set of labels Y, usually dev-set labels.
  - `lf_empirical_probs`: the empirical conditional table P(LF = l | Y = y), i.e. a per-source confusion matrix.

  — [Snorkel LFAnalysis docs](https://snorkel.readthedocs.io/en/v0.9.7/packages/_autosummary/labeling/snorkel.labeling.LFAnalysis.html)
- Data programming: weak sources are combined by a generative label model, and the discriminative end model is trained with a noise-aware loss on its probabilistic labels. The authors prove parameter recovery "in a handful of settings". On TAC-KBP they report an LSTM gain of almost 6 F1 points. — [Ratner et al. 2016, Data Programming](https://arxiv.org/abs/1605.07723)
- The label model's dependency structure "directly affects the quality of the estimated labels". Bach et al. propose ℓ1-regularized marginal pseudolikelihood to learn dependencies without labels. They report it is 100x faster than maximum likelihood, selects 1/4 as many extraneous dependencies, and gains 1.5 F1 on average on real applications. — [Bach et al. 2017, Learning the Structure of Generative Models without Labeled Data](https://arxiv.org/abs/1703.00854)
- FlyingSquid recovers label-model parameters in closed form, about 170x faster on average than SGD-based fitting with the same or better quality. It proves generalization bounds without assuming the latent model exactly matches the data, and it targets video and online applications. — [Fu et al. 2020, FlyingSquid](https://arxiv.org/abs/2002.11955)
- Dawid & Skene (1979) introduced maximum-likelihood estimation of observer error rates (per-observer confusion matrices) via EM when true labels are unobserved. — [Dawid & Skene 1979, JRSS C](https://doi.org/10.2307/2346806)
- Raykar et al. (2010) extend this by jointly estimating annotator sensitivity/specificity, the hidden true labels and the classifier in one EM loop. — [Raykar et al. 2010, Learning From Crowds, JMLR](https://jmlr.org/papers/v11/raykar10a.html)
- EM for Dawid-Skene depends on initialization. Spectral-method initialization followed by EM reaches the optimal convergence rate up to a log factor and beats random initialization. The authors also note that the spectral step can do worse than EM with several random restarts when the second-moment matrix is ill-conditioned. — [Zhang, Chen, Zhou & Jordan, Spectral Methods meet EM (JMLR 2016)](https://arxiv.org/abs/1406.3824)
- Tensor methods establish identifiability of the Dawid-Skene model but rely on third-order statistics, which are hard to estimate at small sample sizes. — reported in [Zhang et al. / related search summary](https://arxiv.org/html/1406.3824) (secondary; treat as a pointer)
- Ignoring conditional dependence between sources biases the estimated accuracies of those sources in latent class models (same evidence as section 1). — [Keddie et al. 2023](https://bmcmedresmethodol.biomedcentral.com/articles/10.1186/s12874-023-01873-0)

### Inferences
- **Diagnostic: learned vs empirical source accuracy.** On a gold subset, compute each source's empirical confusion (`lf_empirical_probs`-style) and compare it with the EM-learned confusion.
  - A source whose learned error is far below its empirical error is dominating the latent. The ~0.5% learned qualifier error is the signature.
  - The fix is to give it its own latent state or construct (the 3-state "gage ice" vs "visible ice" model), add Dirichlet priors on its confusion matrix that encode a realistic error rate, or temper its likelihood contribution (raise it to a power < 1).
- **Why the qualifier dominated (mechanism).** The USGS ice qualifier measures whether ice affects the stage-discharge relationship, which is not the same thing as visible ice in the camera frame. When one source is near-deterministic day to day and the others are noisy, maximum likelihood can explain the data best by setting latent = that source and treating every disagreement as noise in the other sources. The latent variable then represents the qualifier's construct. The precision drop (0.79 -> 0.70) follows because frames on "gage ice" days without visible ice get soft "ice" targets.
- **Diagnostic: leave-one-source-out (ablation).** Refit EM without each source and measure how much the posteriors change (for example, the share of days whose MAP state flips, or the mean |Δ posterior|). A single source whose removal flips a large fraction of days is dominant.
- **Diagnostic: posterior vs source mutual information.** Compute per-source agreement between the MAP latent state and that source. Agreement near 100% for one source and much lower for the others is another dominance signal.
- **Diagnostic: coverage, overlap and conflict per source and per season.** Crew notes are sparse and the qualifier covers every day. Conflicts concentrated in freeze-up and break-up periods are expected. Conflicts spread uniformly suggest a construct mismatch.
- **Diagnostic: double counting.** If two sources are driven by the same underlying signal, the label model treats them as independent votes and overstates confidence. Examples: crew notes written after reading the gage, or several photos from the same day treated as independent. Check the correlation of their errors on the gold set, and model the dependency (Bach et al.) or merge the sources.
- **Diagnostic: label switching and degeneracy.** For binary states, any source with learned accuracy < 0.5 implies the latent labels flipped. Run EM from several initializations (including a majority-vote or spectral start). Compare final log-likelihoods and posteriors, and check that the "ice" state has a sensible seasonal pattern.
- **Diagnostic: temporal model sanity.** The transition matrix should show realistic persistence, i.e. ice spells lasting days to weeks. Near-identity transitions mean the chain is smoothing over everything. Near-uniform transitions mean the temporal prior adds nothing.
- **Diagnostic: convergence.** Track log-likelihood per iteration (it should be monotone for EM) and parameter change. Report the spread across restarts.

### Gaps
- I did not retrieve a source that names "one dominant source absorbs the latent" as a formal failure mode in weak supervision. The mechanism above is my inference from conditional-dependence and identifiability results.
- FlyingSquid's specific triplet and conditional-independence assumptions and its temporal modelling were not confirmed from the abstract, so consult the full paper.
- I did not verify a source on likelihood tempering or power posteriors for label models specifically.

---

## 3. Pseudo-labelling diagnostics: pseudo-label accuracy vs confidence threshold, class balance of pseudo-labels vs the true prior, teacher calibration, quantity-quality trade-off, effect of pseudo-label weight

### Takeaway
Pseudo-labelling fails in three common ways:
- **Overconfident (miscalibrated) teachers** let wrong labels pass the threshold.
- **Class drift:** pseudo-labels skew toward the majority class or the teacher's bias, and self-training amplifies the skew.
- **Confirmation bias:** the student fits its own mistakes.

The core diagnostics are a threshold sweep showing pseudo-label accuracy and the share of frames kept, the pseudo-label class histogram compared with the true prior, and a reliability diagram for the teacher.

### Cited Findings
- FixMatch keeps a pseudo-label (from a weakly augmented view) "only... if the model produces a high-confidence prediction" and trains the strongly augmented view to match it. It reports 94.93% on CIFAR-10 with 250 labels and 88.61% with 40 labels. — [Sohn et al. 2020, FixMatch](https://arxiv.org/abs/2001.07685)
- Thresholding has an inherent quantity-quality trade-off: a high threshold gives accurate but few pseudo-labels, and a low threshold gives many but noisy ones. SoftMatch replaces the hard threshold with a truncated-Gaussian confidence weight to keep both high, and it adds "uniform alignment" to help weakly learned classes. — [Chen et al. 2023, SoftMatch](https://arxiv.org/abs/2301.10921)
- FreeMatch argues that fixed or ad-hoc thresholds give inferior performance and slow convergence. It adapts the threshold to the model's learning status and adds a class-fairness regularizer that encourages diverse predictions early in training. Reported error reductions over FlexMatch are 5.78% (CIFAR-10, 1 label/class), 13.59% (STL-10, 4 labels/class) and 1.28% (ImageNet, 100 labels/class). — [Wang et al. 2023, FreeMatch](https://arxiv.org/abs/2205.07246)
- Pseudo-labelling "underperforms due to the erroneous high confidence predictions from poorly calibrated models". UPS uses uncertainty-aware selection to drastically reduce pseudo-label noise. — [Rizve et al. 2021, UPS](https://arxiv.org/abs/2101.06329)
- Naive pseudo-labelling overfits to incorrect pseudo-labels through confirmation bias. Mixup and a minimum number of labelled samples per mini-batch reduce it, and with them soft pseudo-labelling alone can beat consistency-regularization methods. — [Arazo et al. 2020](https://arxiv.org/abs/1908.02983)
- Distribution alignment (ReMixMatch) pushes the marginal distribution of predictions on unlabelled data toward the ground-truth class distribution. — [Berthelot et al. 2020, ReMixMatch](https://arxiv.org/abs/1911.09785)
- Under class imbalance, SSL methods use pseudo-labels biased toward majority classes. DARP refines them by solving a convex optimization that aligns them with the class distribution, and it is compatible with standard SSL schemes. — [Kim et al. 2020, DARP](https://arxiv.org/abs/2007.08844)
- When class priors differ between training and target data, a simple EM procedure re-estimates the new priors and rescales the classifier's posteriors without retraining. This improved accuracy when priors differed. — [Saerens, Latinne & Decaestecker 2002, Neural Computation](https://doi.org/10.1162/089976602753284446) ([PDF](https://dipot.ulb.ac.be/dspace/bitstream/2013/68391/1/Decaestecker_NeuralComp02.pdf))
- This fixed-point iteration may not reach a unique optimum. — noted in [Improving CNN classifiers by estimating test-time priors (arXiv 1805.08235)](https://arxiv.org/pdf/1805.08235)

### Inferences
- **Diagnostic: threshold sweep table.** On frames that have gold labels but were treated as unlabelled, sweep the confidence threshold τ from 0.5 to 0.99. For each τ, report (a) the fraction of frames pseudo-labelled, (b) pseudo-label precision and recall per class, and (c) the share of "ice" among the kept frames.
  - This reproduces the FixMatch/SoftMatch quantity-quality curve for this data and shows where the knee is.
  - Pick τ per class if the curves differ. Ice and no-ice will likely need different thresholds.
- **Diagnostic: pseudo-label prior vs true prior.** Compare the fraction of "ice" among pseudo-labels (and the mean soft target) with the prior estimated from gold data, the AI verdict, or the 3-state model's visible-ice marginal. Break this down by month or season.
  - If pseudo-labels over-represent ice (the v1 pattern), apply distribution alignment (ReMixMatch), DARP-style refinement, or Saerens EM prior correction before thresholding.
- **Diagnostic: teacher calibration.** Plot a reliability diagram and compute ECE for the teacher (the EM posterior and/or the first-round classifier) on the gold set.
  - If confidence 0.95 corresponds to roughly 0.85 accuracy, a 0.95 threshold admits about 15% wrong labels.
  - Fixes: temperature scaling on a gold dev set, uncertainty-aware selection (MC-dropout or ensemble variance, as in UPS), or a higher threshold.
- **Diagnostic: pseudo-label weight ablation.** Retrain with the unlabelled-loss weight λ at {0, 0.25, 0.5, 1} and plot gold precision/recall against λ.
  - If precision falls monotonically as λ rises, the pseudo-labels are hurting.
  - Fixes: lower λ, ramp it up, or use SoftMatch-style soft weights.
- **Diagnostic: round-over-round drift (self-training).** Track the pseudo-label ice fraction and gold precision across retraining rounds. Steady drift in one direction is confirmation bias or class drift.
  - Fixes: keep a minimum share of labelled frames per batch (Arazo), mixup, cross-fitting (pseudo-label each fold with a teacher that never trained on it), or co-training (section 5).
- **Temporal-correlation caveat.** Webcam frames from the same day are near-duplicates. Thresholds and metrics should be judged on held-out days or seasons, not held-out frames. Otherwise pseudo-label accuracy looks inflated.

### Gaps
- I did not obtain the full SoftMatch or FreeMatch papers, so the exact weighting functions and the per-class threshold formulas are not reproduced.
- No source found gives recommended pseudo-label loss weights for binary, imbalanced, temporally correlated image data; this needs an ablation.

---

## 4. How soft targets change the student's precision/recall and calibration; when soft labels help vs hurt

### Takeaway
Soft targets carry the label model's uncertainty into the student, which can improve generalization, robustness and calibration. But they also carry the label model's bias: a latent variable whose ice marginal is too high moves the student's probability mass toward "ice". At a fixed 0.5 threshold, that means more positives, higher recall and lower precision, which is consistent with v1's drop from 0.79 to 0.70.

### Cited Findings
- Data programming trains the end model on probabilistic labels with a noise-aware loss, rather than on hard majority votes. — [Ratner et al. 2016](https://arxiv.org/abs/1605.07723)
- Training on full human label distributions (CIFAR-10H) closes the gap between classifier and human uncertainty. It also improves generalization to increasingly out-of-distribution test sets and adds robustness to adversarial attacks. — [Peterson et al. 2019, Human Uncertainty Makes Classification More Robust](https://arxiv.org/abs/1908.07086)
- Label smoothing, a fixed form of soft target, improves calibration and generalization. However, it makes knowledge distillation from that teacher much less effective, because it collapses same-class representations into tight clusters and erases similarity information in the logits. — [Müller, Kornblith & Hinton 2019, When Does Label Smoothing Help?](https://arxiv.org/abs/1906.02629)
- Arazo et al. use soft pseudo-labels (the network's own predictions) and find that they still need regularization (mixup, a minimum share of labelled samples) to avoid confirmation bias. — [Arazo et al. 2020](https://arxiv.org/abs/1908.02983)

### Inferences
- **Mechanism for the precision drop (derived).** The student trained with cross-entropy on soft targets q learns to approximate E[q | image]. If q is systematically too high for "ice" on some image types (frames on gage-ice days with open water in view), the student's p(ice) on those images rises. Any fixed threshold then yields more false positives, so precision falls and recall rises. This is a calibration-in-the-large problem, so the first check is mean predicted p(ice) vs gold ice prevalence.
- **Soft labels help when:**
  - the label model is reasonably calibrated against gold;
  - its uncertainty marks genuinely ambiguous frames (partial ice, fog);
  - sources are roughly conditionally independent.
- **Soft labels hurt when:**
  - the latent variable represents the wrong construct (section 2);
  - posteriors are overconfident because of double counting;
  - the label model's prior differs from the target population. In that case the soft labels encode a biased prior, and the student inherits it.
- **Diagnostics:**
  1. Reliability diagram and ECE of the label model's posteriors against gold.
  2. Reliability diagram of the student.
  3. Mean p(ice) vs gold prevalence, overall and per month.
  4. A precision-recall curve (not a single-threshold number) for the student trained on hard vs soft targets. If the curves overlap and only the operating point moves, the problem is calibration or threshold and can be fixed by re-thresholding on gold or applying Saerens prior correction. If the soft-target curve is lower everywhere, the targets are genuinely misleading and the label model needs fixing.
  5. Sharpened vs raw soft targets (temperature on q) as an ablation.

### Gaps
- I did not find a published study of soft-label students specifically showing precision/recall shifts caused by a prior-biased label model. The mechanism above is derived, not cited.
- Snorkel's own guidance on when probabilistic labels beat hard labels in the end model was not retrieved.

---

## 5. Typical failure patterns and fixes: prior drift in pseudo-labels, a dominant noisy source, confirmation bias, label-noise amplification

### Takeaway
Most failures map to a few fixes:

| Failure | Fixes |
|---|---|
| Prior drift | Distribution alignment, DARP, EM prior correction |
| Dominant or mis-specified source | Separate latent constructs, modelled dependencies, priors or tempering, multi-start EM |
| Confirmation bias | Mixup, labelled-batch minimum, co-teaching or co-training, cross-fitting |
| Noise amplification | Find and clean errors with confident learning; prefer small-loss / clean-sample selection |

### Cited Findings
- **Prior drift:**
  - ReMixMatch distribution alignment matches the marginal of predictions on unlabelled data to the label distribution. — [Berthelot et al.](https://arxiv.org/abs/1911.09785)
  - DARP refines biased pseudo-labels under class imbalance. — [Kim et al. 2020](https://arxiv.org/abs/2007.08844)
  - FreeMatch's class-fairness regularizer encourages diverse predictions. — [Wang et al. 2023](https://arxiv.org/abs/2205.07246)
  - SoftMatch's uniform alignment helps weakly learned classes. — [Chen et al. 2023](https://arxiv.org/abs/2301.10921)
  - Saerens EM re-estimates priors and rescales posteriors. — [Saerens et al. 2002](https://doi.org/10.1162/089976602753284446)
- **Dependency and structure:**
  - Label quality depends on the label model's dependency structure, and dependencies can be learned without labels. — [Bach et al. 2017](https://arxiv.org/abs/1703.00854)
  - Ignoring conditional dependence biases accuracy estimates, so model it even when its presence is uncertain. — [Keddie et al. 2023](https://bmcmedresmethodol.biomedcentral.com/articles/10.1186/s12874-023-01873-0)
  - Use better initialization (spectral) or multiple restarts for EM. — [Zhang et al. 2016](https://arxiv.org/abs/1406.3824)
- **Confirmation bias:**
  - Mixup and a minimum number of labelled samples per batch. — [Arazo et al. 2020](https://arxiv.org/abs/1908.02983)
  - Co-teaching trains two networks that each select likely-clean samples for the other, relying on the fact that networks fit clean labels before memorizing noisy ones. — [Han et al. 2018, Co-teaching](https://arxiv.org/abs/1804.06872)
  - Calibration-aware selection. — [Rizve et al. 2021](https://arxiv.org/abs/2101.06329)
- **Noise amplification:**
  - Deep networks "can totally memorize these noisy labels sooner or later during training". — [Han et al. 2018](https://arxiv.org/abs/1804.06872)
  - Noisy labels "severely degrade the generalization performance of deep neural networks". The Song et al. survey reviews 62 robust-training methods in five groups and covers noise-rate estimation and evaluation practice. — [Song et al. 2022 survey](https://arxiv.org/abs/2007.08199)
  - Confident learning estimates the noisy-vs-true joint distribution and prunes or ranks label errors. — [Northcutt et al. 2021](https://arxiv.org/abs/1911.00068)

### Inferences: checklist for the ice pipeline

| # | Diagnostic | Definition / how to compute | What it reveals | Fix it points to |
|---|---|---|---|---|
| 1 | Gold-set metrics vs crew-label metrics | P/R/F1 on a hand-verified, disagreement-stratified, reweighted photo set, compared with the same on crew labels | How much measured performance is reference noise; whether v1/v2 ranking holds | Report gold as primary; correct crew-based metrics with the estimated crew confusion |
| 2 | Pairwise agreement table | Raw agreement, kappa, PABAK, positive/negative agreement for crew vs AI vs classifier vs EM MAP | Which sources disagree, and whether low kappa is just low ice prevalence | Target hand-labelling at disagreement cells |
| 3 | Learned vs empirical source confusion | EM confusion vs `lf_empirical_probs`-style table on gold | Dominant source (learned error << empirical), label switching (accuracy < 0.5) | Separate latent constructs (3-state), Dirichlet priors, tempering, re-initialization |
| 4 | Leave-one-source-out | Percentage of days whose MAP state flips when each source is removed | Over-reliance on one source | Same as row 3; check for double counting |
| 5 | Coverage / overlap / conflict by season | Snorkel LFAnalysis-style rates per source per month | Construct mismatch (uniform conflicts) vs expected transition-period conflicts | Redefine source semantics; add a state |
| 6 | Error correlation between sources | Correlation of source errors on gold (crew vs qualifier; AI vs CNN) | Double counting / conditional dependence | Model dependencies; merge correlated sources; don't use correlated pairs as independent references |
| 7 | EM multi-start + log-likelihood trace | ≥5 inits (random, majority vote, spectral); compare LL and posteriors | Local optima, label switching, non-identifiability | Better initialization, priors, fewer free parameters |
| 8 | Label-model and teacher calibration | Reliability diagram and ECE vs gold | Overconfident posteriors leading to bad pseudo-labels or overconfident soft targets | Temperature scaling; uncertainty-aware selection; higher threshold |
| 9 | Pseudo-label threshold sweep | Kept fraction and pseudo-label precision/recall per class vs τ | Quantity-quality knee; per-class threshold needs | Per-class or adaptive thresholds (FreeMatch); soft weighting (SoftMatch) |
| 10 | Pseudo-label prior check | Ice fraction among pseudo-labels (and mean soft target) vs gold/AI prior, per month | Class drift / prior bias (v1 over-calling ice) | Distribution alignment, DARP, Saerens prior correction |
| 11 | Pseudo-label weight ablation | Gold P/R vs λ ∈ {0, 0.25, 0.5, 1} | Whether unlabelled data helps or hurts | Lower or ramp λ; soft weights |
| 12 | Round-over-round drift | Ice fraction and gold precision per self-training round | Confirmation bias / amplification | Labelled-batch minimum, mixup, cross-fitting, co-teaching |
| 13 | Student PR curve + mean p(ice) | PR curve for hard vs soft targets; mean predicted p(ice) vs gold prevalence | Whether the issue is an operating-point/calibration shift or worse ranking | Re-threshold on gold / prior correction, or fix the label model |
| 14 | Confident-learning audit of crew labels | Estimated noisy-vs-true joint; ranked suspect labels | Which crew labels to verify; actual noise rate vs the 8-13% figure | Clean or re-weight suspect labels; refit EM |
| 15 | Day-level / season-level splits | All metrics on held-out days or seasons, not frames | Leakage from near-duplicate frames and from EM using held-out crew notes | Group splits; exclude evaluation days from EM fitting |

- The v1 -> v2 story fits the checklist: rows 3, 4 and 10 would have flagged the qualifier takeover (learned error ~0.5% vs a realistic empirical error, and an inflated ice prior in pseudo-labels), and the 3-state model is the "separate latent constructs" fix. To show the fix worked, report rows 1, 3, 10 and 13 for both versions on the same gold set.

### Gaps
- I found no source on "cross-fitting" specifically for pseudo-labelling. The k-fold teacher idea is my recommendation by analogy to co-teaching and the confirmation-bias literature, not a cited method.
- The full co-teaching paper's "small-loss" criterion was not confirmed from the abstract (it says "possibly clean" instances).
- No ice-specific or hydrology-specific weak-supervision evaluations were found in this pass.
