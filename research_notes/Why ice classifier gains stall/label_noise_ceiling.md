# Label noise in test sets: how it caps and biases measured accuracy, and how to measure true performance anyway

Notation used throughout (project-specific, defined here so the formulas are readable):
- "Truth" = what the photo shows (photo-verified label). "Reference" = USGS `control_condition` label.
- alpha = share of reference-"ice" photos that truly show open water (project: 0.048 locked test, 0.135 other winter, 0.095 fresh set).
- beta = share of reference-"clear" photos that truly show ice (project: about 0.01).
- BA = balanced accuracy = 1 - BER, where BER = (FPR + FNR)/2.

## Q1. How does test-label noise cap measured accuracy and bias comparisons between a better and a worse model? Can a better model score lower?

### Takeaway
Yes. Errors in the test labels put a ceiling on any model's measured score and, when the mislabeled items are not random, can reverse model rankings: Northcutt et al. found that smaller models overtake larger ones on corrected labels once the share of mislabeled test items rises by only 5-6 points. In a test set with tens of ice photos, a model that gets 3-5 mislabeled photos "right" against the photo loses about 0.02-0.07 BA against USGS labels.

### Cited Findings
- Northcutt, Athalye & Mueller (NeurIPS 2021 Datasets & Benchmarks) estimate an average of at least 3.3% label errors across the test sets of 10 common benchmarks. About 51% of the candidates their algorithm flagged were confirmed as errors by human checks — [arXiv 2103.14749](https://arxiv.org/abs/2103.14749)
- Per-dataset test-error estimates: MNIST 0.15%, CIFAR-10 0.54%, CIFAR-100 5.85%, Caltech-256 1.54%, ImageNet val 5.83%, QuickDraw 10.12%, 20news 1.09%, IMDB 2.90%, Amazon Reviews 3.90%, AudioSet 1.35%. The 3.3% average is a lower bound — [Northcutt et al., full text (ar5iv)](https://ar5iv.labs.arxiv.org/html/2103.14749)
- Human validation: each flagged item went to 5 MTurk workers and counted as an error if fewer than 3 agreed with the given label. 7,712 errors were validated in total, 2,916 of the 5,440 flagged ImageNet items — [Northcutt et al., full text](https://ar5iv.labs.arxiv.org/html/2103.14749)
- Ranking reversal. On ImageNet with corrected labels, ResNet-18 outperforms ResNet-50 once the share of originally mislabeled test examples rises by 6% (crossover at about N = 9%, starting from 2.9%). On CIFAR-10, VGG-11 outperforms VGG-19 after a 5% rise — [arXiv abstract](https://arxiv.org/abs/2103.14749); [full text](https://ar5iv.labs.arxiv.org/html/2103.14749)
- How they built it: the "noise prevalence" N = |correctable| / |pruned test set| is raised by randomly removing correctly labeled ("benign") items, so N = |C| / (|P| - x|B|). Items whose true label humans could not agree on are excluded. Accuracy is interpolated between the corrected pruned set and the correctable set alone — [full text](https://ar5iv.labs.arxiv.org/html/2103.14749)
- On the correctable subset alone (the mislabeled items), ResNet-18 scored 6.51% against the original labels but 82.42% against the corrected labels, moving from rank 34/34 to 1/34. NASNet-large went from 19.61% / rank 1 to 66.32% / rank 29. Rankings on the full test sets did not change after correction — [full text, Table S1](https://ar5iv.labs.arxiv.org/html/2103.14749)
- Interpretation in the paper: higher-capacity models reproduce the systematic errors in the given labels better, which raises their score against the original labels and lowers it against corrected ones. The authors do not settle the cause (train-noise overfitting, validation-noise tuning, or label shift) — [full text](https://ar5iv.labs.arxiv.org/html/2103.14749)
- Clean-vs-corrupted relation for balanced error (Menon, van Rooyen, Ong & Williamson, ICML 2015, Proposition 1). For any classifier f, BER_corr(f) = (1 - alpha - beta) * BER_clean(f) + (alpha + beta)/2. Here the corrupted class-conditionals are mixtures: P_corr = (1 - alpha)P + alpha*Q and Q_corr = beta*P + (1 - beta)Q. So alpha is the share of the labelled-positive pool drawn from true negatives, which matches the "Ice - Cover labels that show open water" definition above. The same affine form holds for AUC (Eq. 8) — [Menon et al. 2015, PMLR 37](https://proceedings.mlr.press/v37/menon15.html); [author PDF](https://users.cecs.anu.edu.au/~akmenon/papers/corrupted-labels/corrupted-labels-paper.pdf)
- Diagnostic-accuracy literature: an imperfect reference standard produces "reference standard bias", and ignoring it can over- or under-estimate index-test accuracy — [Umemneku Chikere et al. 2019, PLoS ONE](https://pmc.ncbi.nlm.nih.gov/articles/PMC6788703); [Umemneku Chikere PhD thesis](https://theses.ncl.ac.uk/jspui/bitstream/10443/5265/1/Umemneku%20Chikere%20170230236%20ethesis.pdf)

### Inferences
- **Ceiling.** The ceiling follows from Menon's Proposition 1, rewritten as BA_measured = (1 - alpha - beta) * BA_true + (alpha + beta)/2. It assumes the mislabeled photos are a random draw from the true class (no instance dependence). Even a perfect model (BA_true = 1) would score against USGS labels:
  - locked test (alpha 0.048, beta 0.01): 1 - 0.029 = **0.971**
  - fresh set (alpha 0.095): **0.948**
  - other winter (alpha 0.135): **0.928**
  - Photos that are unusable (fog, night) but still labelled add to the cap, because no model can read them.
- **Compression of differences under random noise.** Under the same formula, Delta-BA_measured = (1 - alpha - beta) * Delta-BA_true. The factor is 0.94 on the locked test, 0.90 on the fresh set and 0.86 on the other winter. A true gain of +0.017 should therefore show up as about +0.015 to +0.016 against USGS labels.
- **What the project's gap implies.** The project observes only +0.005 to +0.007, roughly a 60-70% shrink. Random, class-conditional noise does not explain that. The likely mechanism is the one Northcutt et al. describe: the new model's gains fall disproportionately on the very photos USGS mislabels, i.e. it correctly says "open water" on photos USGS calls "Ice - Cover", and each of these counts as an error against USGS. This is "instance-dependent" noise, concentrated on ambiguous scenes such as partial ice, shore ice, or ice at the control but not in view. It needs checking, not assuming: count, per model, how many of the photo-verified mislabeled items each model gets right.
- **Worked numbers.** On the locked test (62 ice photos), each ice photo carries 0.5/62 = 0.0081 BA. Getting the ~3 mislabeled ice photos "right" against the photo costs about 0.024 BA against USGS. On the 256-photo set (37 ice), each carries 0.0135 BA, and ~5 mislabeled photos are worth about 0.068. So a better model can easily score lower against USGS labels.
- **Sampling noise.** With 21-62 ice photos, the standard error of ice recall near 0.95 is about sqrt(0.95 * 0.05 / n): 0.028 at n = 62 and 0.048 at n = 21. A difference of 0.005 is far below that, so comparisons should be paired (same photos, both models), for example McNemar on discordant photos or a paired bootstrap, as the project's +0.017 [+0.005, +0.037] interval already appears to do.

### Gaps
- One ImageNet figure is unconfirmed. The fetched full-text summary said expert review suggests the true ImageNet error rate may be near 20% (with CL missing about 14% of errors). I could not confirm the exact wording, so treat it as unverified.
- I found no paper that quantifies ranking reversals for binary tasks with test sets of only a few hundred items. Northcutt's experiments use large benchmarks.

## Q2. Formulas and methods to correct accuracy, sensitivity and specificity for an imperfect reference standard

### Takeaway
If the reference's error rates are known (here alpha and beta from the blind photo check) and its errors are independent of the model's errors given the truth, closed-form corrections (Staquet / Gart-Buck, Brenner, or Menon's BER inversion) recover true sensitivity, specificity and BA. All of them break down under conditional dependence, and that is the likely situation here. With fully photo-verified test sets, the simplest correct practice is to score directly against photo truth and use the corrections only as a cross-check.

### Cited Findings
- **Review.** Umemneku Chikere et al. 2019 (PLoS ONE, PROSPERO CRD42018089349) catalogued 51 statistical methods for evaluating tests without a gold standard, in four groups: missing gold standard; correction methods for an imperfect reference of known accuracy (7 methods); multiple imperfect references (4 methods); and other approaches such as agreement studies. The authors note that clinical uptake is limited partly because the methods are complex — [PMC6788703](https://pmc.ncbi.nlm.nih.gov/articles/PMC6788703); [DOAJ record](https://doaj.org/article/07b09a69fda84081969cc0cf6e6ddfdc)
- **Prevalence corrected for reference error (Staquet / Gart-Buck)**, with e = number of reference positives and N = total: P-hat = [N(Sp_RS - 1) + e] / [N(Sn_RS + Sp_RS - 1)] — [Umemneku Chikere et al. 2021, BMC Med Res Methodol](https://pmc.ncbi.nlm.nih.gov/articles/PMC8040223/)
- The same 2021 paper states that the Staquet et al. correction is equivalent to Gart and Buck's — [PMC8040223](https://pmc.ncbi.nlm.nih.gov/articles/PMC8040223/)
- **Brenner correction (conditional independence).** Prr is the sample prevalence by the reference; Sn_IT and Sp_IT are the naive estimates.
  - Sn_cor = [Prr*Sn_RS*Sn_IT + (1 - Prr)(1 - Sp_RS)(1 - Sp_IT)] / [Prr*Sn_RS + (1 - Prr)(1 - Sp_RS)]
  - Sp_cor = [Prr(1 - Sn_RS)(1 - Sn_IT) + (1 - Prr)Sp_RS*Sp_IT] / [Prr(1 - Sn_RS) + (1 - Prr)Sp_RS]
  - Source: [PMC8040223](https://pmc.ncbi.nlm.nih.gov/articles/PMC8040223/)
- **Simulation results (same paper):**
  - Under conditional independence, Staquet beat Brenner in every scenario and stayed roughly unbiased across prevalences. Brenner's corrected sensitivity and specificity were biased low, often by more than 0.1.
  - Staquet produced values outside [0, 1] when prevalence was below 0.1 or above 0.9, and at small samples (negative values at n = 50-80).
  - Under conditional dependence, all correction methods performed poorly. Staquet beat Brenner only when the covariance was near zero.
  - Source: [PMC8040223](https://pmc.ncbi.nlm.nih.gov/articles/PMC8040223/)
- **Worked clinical example (same paper).** Reference Sn 0.74 and Sp 0.91. Naive Sn 0.65 / Sp 0.89 corrected to 0.89 / 0.96 by Staquet and to 0.50 / 0.85 by Brenner. The size of the correction depends heavily on the method — [PMC8040223](https://pmc.ncbi.nlm.nih.gov/articles/PMC8040223/)
- **BER inversion.** Menon et al.'s Proposition 1 can be inverted when alpha and beta are known: BER_clean = [BER_corr - (alpha + beta)/2] / (1 - alpha - beta). It also implies alpha and beta can, under assumptions, be estimated from corrupted data alone, but they are not identifiable in general — [Menon et al. 2015](https://proceedings.mlr.press/v37/menon15.html)
- **Latent class models / Dawid-Skene.** Dawid & Skene (1979, Applied Statistics 28(1):20-28) estimate each rater's error rates without known truth by maximum likelihood via EM. The Stan user guide shows this is the same noisy-measurement model used in latent-class diagnostic work — [RePEc record](https://ideas.repec.org/a/bla/jorssc/v28y1979i1p20-28.html); [Stan User's Guide, data coding models](https://mc-stan.org/docs/2_32/stan-users-guide/data-coding-models.html)
- **Analytical comparison.** Subtil, Oliveira & Pacheco (arXiv 2016) derive analytical expressions for how far sensitivity and specificity estimates deviate from truth under imperfect gold standards, composite references, discrepant analysis and latent class models, as functions of prevalence and local dependence, and provide an R visualisation app — [arXiv 1608.06677](https://arxiv.org/abs/1608.06677)

### Inferences
- **Staquet (Gart-Buck) estimators, my derivation.** I derived these from the conditional-independence model, because the published equations were garbled in the fetched text. They are consistent with the cited P-hat. With a = model+/ref+, b = model+/ref-, c = model-/ref+, d = model-/ref-:
  - Sn_model = [a*Sp_RS - b(1 - Sp_RS)] / [N * P-hat * (Sn_RS + Sp_RS - 1)]
  - Sp_model = [d*Sn_RS - c(1 - Sn_RS)] / [N(1 - P-hat)(Sn_RS + Sp_RS - 1)]
  - Check these against the published versions before citing them in a report.
- **Mapping to the project.** Treat USGS as the reference "test" for ice (positive = ice). Then Sp_RS = P(ref "clear" | truly open) and Sn_RS = P(ref "ice" | truly ice). The blind check gives the predictive values: P(truly open | ref "ice") = alpha and P(truly ice | ref "clear") = beta. Converting these to Sn_RS and Sp_RS needs the prevalence. Menon's mixture form uses alpha and beta directly, so it is the more natural fit.
- **Prevalence is a problem for Staquet here.** Ice prevalence is 37/256 = 0.14 and 21/108 = 0.19, close to the region (< 0.1) where Staquet gave illogical values. With samples this small, expect unstable or out-of-range corrected estimates. Bootstrap them and report the interval.
- **Conditional dependence is likely here.** Both USGS errors and model errors plausibly concentrate on the same ambiguous scenes (thin or partial ice, ice at the control outside the camera's view). The corrections above then fail, and the simulations say all methods do poorly. This favours scoring against photo truth over correcting USGS-based scores.
- **Dawid-Skene with two "raters".** USGS label plus one photo labeller is the classic case where a latent class model is not identifiable without extra structure, such as a third rater or two populations (Hui-Walter design). A second independent photo labeller (Connor plus one other person) makes it workable.

### Gaps
- Hui & Walter (1980) identifiability conditions: I found only a passing citation ([Statistical Science 2005 PDF](https://projecteuclid.org/download/pdf_1/euclid.ss/1121347636)), not the conditions themselves.
- I did not obtain Staquet et al. 1981 (Statistics in Medicine) directly. The formulas above are cross-checked only against the 2021 comparison paper.
- I did not read Reitsma et al. 2009 or Rutjes et al. 2007 in this session.

## Q3. Adjudication and re-labeling designs: disputed cases only vs a random sample; multiple annotators; agreement; how many to re-label

### Takeaway
Re-checking only the cases where the model and the reference disagree ("discrepant analysis") inflates measured accuracy and is widely criticised. Unbiased designs re-label either everything or a probability sample that includes agreements, with weights. Use at least two blind labellers, plus a third or a majority vote on disagreements.

### Cited Findings
- Discrepant analysis takes results where the two tests agree as correct and runs an arbiter test only when they disagree — [Hadgu 2001, J Clin Epidemiol (CDC archive)](https://webarchive.library.unt.edu/eot2008/20081015120652/http:/www.cdc.gov/std/research/2001/hadgu-JCE-2001-52-12.htm)
- Hadgu argues that discrepant-analysis estimates of sensitivity and specificity can significantly overestimate the true values, calls the approach flawed, and says it should not be used to evaluate any test — [Hadgu 2001](https://webarchive.library.unt.edu/eot2008/20081015120652/http:/www.cdc.gov/std/research/2001/hadgu-JCE-2001-52-12.htm)
- A 1998 Clinical Chemistry analysis found the bias "usually positive". It depends on the sensitivity and specificity of the candidate, comparison and confirmatory tests — [PubMed 9550567](https://www.ncbi.nlm.nih.gov/pubmed/9550567)
- Counterpoint: a 1998 J Clin Microbiol study of chlamydia tests found the bias in specificity small, but sensitivity estimates critically dependent on whether the reference's specificity is exactly 100% or slightly less — [PMC87594 / JCM 36:375](https://pmc.ncbi.nlm.nih.gov/articles/PMC87594); [sciencegate record](https://www.sciencegate.app/document/10.1128/jcm.36.2.375-381.1998)
- Miller 1998 (J Clin Epidemiol), "Bias in discrepant analysis: when two wrongs don't make a right", is the companion critique. I saw only the title — [Subtil et al. reference list](https://arxiv.org/pdf/1608.06677)
- Northcutt et al. used algorithm-flagged candidates, each reviewed by 5 crowd workers with a 3-of-5 majority rule. Items without a consensus label were removed, not forced into a class. Experts reviewing ImageNet reported that unflagged items also contain errors, so reviewing flagged items only gives a lower bound on the error rate — [Northcutt et al. full text](https://ar5iv.labs.arxiv.org/html/2103.14749)
- cleanlab's guidance on test data: "be wary about auto-correcting the labels for test examples"; "manually fix the labels for your test data via careful review of the flagged issues". Without clean test labels "you may not even know when you have produced a better ML model" — [cleanlab FAQ](https://docs.cleanlab.ai/stable/tutorials/faq.html)

### Inferences
- **Why discrepant-only review favours the model.** If photos are re-checked only where model and USGS disagree, model-USGS agreements are never re-checked. Some of those are joint errors, which are likely under conditional dependence, and they stay counted as correct. Measured accuracy is biased upward, and the bias is largest for the model most correlated with USGS errors. Because review is triggered by one model's disagreements, it also favours that model in a comparison.
- **The project's own practice.** The project's blind visual check of every held-out photo (not only the disputed ones) avoids this bias. If budget forces sampling, a two-phase design avoids it as well: re-check all disagreements, plus a random sample of agreements, and weight the agreement sample by the inverse of its sampling fraction. This design is standard survey-sampling logic; I did not find a source specific to it in this session.
- **Sample size for estimating alpha.** With alpha around 0.10, a 95% interval of +/-0.05 needs about 1.96^2 * 0.1 * 0.9 / 0.05^2 = 138 reference-"ice" photos; +/-0.03 needs about 384. The project's 62/37/21 ice photos per set give intervals of roughly +/-0.05 to +/-0.13. The reported 4.8% / 13.5% / 9.5% may therefore not differ significantly. Pooling them, about 120 ice photos, gives a tighter estimate.
- **Agreement.** With two blind labellers, report raw agreement and Cohen's kappa per class, especially on the ice class, and adjudicate the disagreements with a third look. Photos that remain ambiguous should be marked "unknown" and excluded, as Northcutt et al. did, not forced into a class.
- **Blinding.** The labeller should not see the USGS label or either model's prediction. Otherwise review effort shifts toward cases a model flagged, which is the discrepant-analysis problem again.

### Gaps
- I did not find a source giving a concrete re-label budget rule for ML test sets; the sample-size figures above are standard binomial arithmetic.
- No source was found on kappa benchmarks for river-ice photo labelling.

## Q4. Asymmetric (class-conditional) noise: effect on balanced accuracy and per-class recall

### Takeaway
Noise in one class only (USGS "ice" labels that are really open water) lowers the measured ice recall of a good model and leaves measured open-water specificity almost untouched. Under the random-noise assumption, BA moves linearly toward 0.5 by the factor (1 - alpha - beta). The ranking of models by BA is preserved in that case, but differences shrink, and they can flip when the noise is instance-dependent.

### Cited Findings
- Class-conditional noise (CCN: positives flipped with probability rho+, negatives with rho-) reduces to the mutually contaminated model with alpha = (1 - pi) rho- / pi_corr and beta = pi * rho+ / (1 - pi_corr). The corrupted base rate is pi_corr = (1 - rho+)pi + rho-(1 - pi) — [Menon et al. 2015](https://users.cecs.anu.edu.au/~akmenon/papers/corrupted-labels/corrupted-labels-paper.pdf)
- BER and AUC are "immune" to such corruption: the minimisers of corrupted and clean BER coincide (Proposition 1), and the corrupted AUC is an affine function of the clean AUC (Eq. 8). The authors give evidence these are essentially the only measures with this property — [Menon et al. 2015](https://proceedings.mlr.press/v37/menon15.html)
- Diagnostic simulations under an imperfect reference: unadjusted sensitivity was underestimated at low prevalence and unadjusted specificity at high prevalence — [Umemneku Chikere et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8040223/)

### Inferences
- **Per-class formulas (random noise within each true class):**
  - measured ice recall = (1 - alpha) * Se_true + alpha * (1 - Sp_true)
  - measured open-water recall = (1 - beta) * Sp_true + beta * (1 - Se_true)
  - With alpha = 0.135, beta = 0.01, Se = Sp = 0.98: measured ice recall = 0.865 * 0.98 + 0.135 * 0.02 = 0.850, and measured open-water recall = 0.990 * 0.98 + 0.01 * 0.02 = 0.970. The ice class takes almost all the hit.
- **Thresholds.** A rank-preserving affine change does not alter which model is better on BA, but it does change thresholds tuned on noisy validation labels. Tuning a threshold to maximise BA against USGS labels pushes the model to call borderline open-water-looking photos "ice", i.e. to copy the label noise. Threshold tuning on the validation set should use photo-verified labels where possible.
- **Unusable photos.** Unusable photos that carry a label (about 11%) act as near-random labels. If they sit mostly in one class (for example winter night or fog frames labelled ice), they add asymmetric noise on top of alpha.

### Gaps
- No source gives the effect of instance-dependent asymmetric noise on BA in closed form; this depends on which photos are mislabeled.

## Q5. Training on noisy labels: which methods matter at about 5-15% noise in one class, and when they do not help

### Takeaway
At these noise levels, theory and experiments suggest standard training (with a BA- or base-rate-aware threshold) is already close to what noise-robust methods give, as long as the noise is class-conditional. The main payoff from confident learning is finding test and validation errors for manual review, not squeezing training accuracy. Robust-training methods help more with heavy or instance-dependent noise and large datasets.

### Cited Findings
- Under mutually contaminated or class-conditional noise, the BER-optimal classifier from corrupted data equals the clean one. A good class-probability estimator on noisy data still minimises clean BER, at an extra regret factor of 1/(1 - alpha - beta) — [Menon et al. 2015](https://users.cecs.anu.edu.au/~akmenon/papers/corrupted-labels/corrupted-labels-paper.pdf)
- Rolnick, Veit, Belongie & Shavit (ICLR 2018): deep nets reached over 90% MNIST accuracy even with 100 noisy examples per clean one. The effect held for several noise patterns, including noise biased toward confusing classes. Heavy noise needs more data and lowers the effective batch size, and no explicit cleaning was needed — [arXiv 1705.10694](https://arxiv.org/abs/1705.10694v3)
- Song, Kim, Park, Shin & Lee (IEEE TNNLS 2022/2023, 34(11):8135-8153) review 62 robust-training methods in five groups (robust architecture, regularization, loss design, loss adjustment, sample selection such as co-teaching) — [arXiv 2007.08199](https://arxiv.org/abs/2007.08199); [KAIST record](https://dspace.kaist.ac.kr/handle/10203/314686)
- cleanlab requires out-of-sample predicted probabilities ("obtain predicted probabilities ... via cross-validation"). It warns against taking suggested labels for granted ("many of these suggestions may be wrong!"). If CleanLearning does not improve accuracy, it suggests tuning `filter_by`, `frac_noise` and `min_examples_per_class`, or finding a better model. Auto-correcting training labels "should improve ML performance (if properly evaluated with clean test labels)" — [cleanlab FAQ](https://docs.cleanlab.ai/stable/tutorials/faq.html)
- In Northcutt et al., about half of flagged items were not errors (51% validated) — [arXiv 2103.14749](https://arxiv.org/abs/2103.14749)

### Inferences
- **Where training changes pay off.** With alpha around 5-15% in the ice class only and beta around 1%, Menon's result predicts little to gain from loss correction (which needs a transition matrix close to "flip ice to open at rate alpha") over plain training plus a well-chosen threshold.
- **Where the gain is real.** Any real gain comes from instance-dependent noise. If the mislabeled ice photos are exactly the partial-ice or out-of-view cases, training on them teaches the model that "open-water-looking control" means ice. Removing or relabelling those training photos (cleanlab-flagged and then human-checked) is the targeted fix. That matches cleanlab's own advice to fix labels and to evaluate only on clean test labels.
- **Small-data caution.** With a few hundred to a few thousand training photos, removing 5-15% of the ice class cuts the minority class further. cleanlab flags are about 50% precise in Northcutt's benchmarks, so human-check them before dropping anything.
- **Laptop/Colab fit.** cleanlab `find_label_issues` on cross-validated `pred_probs` is cheap: k-fold training of the existing model, then a CPU call. Co-teaching (two networks trained together) roughly doubles training cost and is designed for heavy noise; it is unlikely to pay off at this scale.
- **Measurement first.** Any training-side change can only be judged against photo-verified test labels. Against USGS labels, the improvement is compressed or hidden (Q1).

### Gaps
- I did not fetch primary sources for co-teaching (Han et al. 2018) or forward/backward loss correction (Patrini et al. 2017) in this session, so no per-method numbers are given. Song et al.'s survey is the entry point.
- Frénay & Verleysen (2014, IEEE TNNLS survey) was not retrieved.
- No source found on robust-training results specifically at 5-15% one-class noise with small image datasets.

## Q6. When the label describes something slightly different from the image ("label-view mismatch", time offset, weak supervision from metadata)

### Takeaway
I found no work that names or quantifies this exact mismatch. The closest work, USGS-linked RIce-Net on NIMS river cameras, trains on image-annotated data and uses USGS ice flags only for comparison, an implicit acknowledgment that metadata flags and camera views are different targets. The defensible practice is to define the target as "what the photo shows", label the test set from the photo, and treat field-visit metadata as weak, noisy supervision for training only.

### Cited Findings
- RIce-Net (Ayyad et al., Environmental Modelling & Software vol. 190, 2025, DOI 10.1016/j.envsoft.2025.106454) uses USGS NIMS camera images. It classifies ice-affected frames, segments them to estimate ice coverage, and produces a near-real-time ice flag. It was trained on 2023 images and tested on 2024 images, and the authors report its ice flags are "well-aligned" with those reported by USGS. Segmentation and classification datasets and weights are on HydroShare (CC BY 4.0) — [USGS publication page](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice); [Stevens research page](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/); [HydroShare resource](https://hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/)
- The USGS Flow Photo Explorer (EcoSHEDS) Phase II included models for flow/no-flow and ice/no-ice conditions from timelapse imagery — [USGS Flow Photo Explorer](https://usgs.gov/apps/ecosheds/fpe)
- Northcutt et al. excluded test items with no agreed true label instead of forcing a label. That is the closest analogue to photos where the camera cannot show the condition the label describes — [Northcutt et al. full text](https://ar5iv.labs.arxiv.org/html/2103.14749)

### Inferences
- **Two kinds of USGS error.** The project's "Ice - Cover" labels that show open water have two possible sources:
  - true label error, which is rare if the crew is reliable
  - target mismatch: ice at the hydraulic control outside the frame, or a change during the 20-80 minute offset
- Only the second is a property of the task rather than of the labels. It sets an irreducible disagreement between any image-only model and USGS records. The ceiling arithmetic in Q1 applies to both.
- **Ways to handle it, all cheap:**
  - state explicitly that the classifier's target is the photo's condition
  - report the score against both references, USGS and photo truth, with the mismatch rate alongside
  - for training, either keep USGS labels as weak supervision (robust at these rates, per Q5) or drop mismatched pairs where the offset is long
  - test whether the mismatch rate rises with the time offset (for example 45-80 min before vs 20-80 min after), a direct check of the time-offset explanation
- RIce-Net's practice (image-based labels, USGS flags as a comparison) is the nearest published precedent for treating USGS records as a separate reference, not ground truth for the image. I could not read the full paper, so its exact labelling protocol is unconfirmed.

### Gaps
- The RIce-Net full text was blocked (HTTP 403). I could not confirm how its classification labels were made, its accuracy, or how far its flags disagreed with USGS records.
- No source found that uses the term "label-view mismatch" or quantifies spatial or temporal mismatch between metadata labels and image content in remote sensing or camera studies. A targeted search of remote-sensing label-noise literature (for example noisy OpenStreetMap or land-cover labels) was not completed within the tool budget.
