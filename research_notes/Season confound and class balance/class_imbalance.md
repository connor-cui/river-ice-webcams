# Class imbalance in small image-classification datasets: is a 50/50 split optimal?

Context for the report writer: binary task, ~365 ice (positive) vs ~1,226 open water (negative), n ≈ 1,591. Positive prevalence ≈ 22.9%, imbalance ratio ≈ 1:3.4. Models: frozen CNN features + logistic regression, and a fine-tuned ResNet-18. Metrics: balanced accuracy, macro-F1, ROC-AUC, per-class recall, under site-grouped CV. Numbers in this paragraph are arithmetic on the user's counts, not sourced claims.

Evidence labels used below: **[Evidence]** = empirical study or simulation result; **[Docs]** = library documentation (describes behaviour, not performance); **[Rule of thumb]** = practitioner guidance or my inference.

## Q1. Is a 50/50 training split optimal? What do studies show about undersampling, oversampling, class weights and threshold moving?

### Takeaway
No source shows that a 50/50 split is universally optimal. The best training distribution depends on the metric: the natural ratio tends to suit accuracy and a balanced one tends to suit AUC (Weiss & Provost). For CNNs, oversampling (or the equivalent, re-weighting) beat undersampling in almost every setting Buda et al. tested. For logistic regression, van den Goorbergh et al. found that resampling never improved AUC, badly hurt calibration, and gave the same sensitivity/specificity trade-off you get by moving the threshold. So the defensible default is to keep every image, correct for imbalance with weights or a tuned threshold (not by throwing data away), and pick the threshold on inner validation data.

### Cited Findings
- **[Evidence] Weiss & Provost 2003 (JAIR):** with a fixed training-set size, across 26 datasets (classification trees), the natural class distribution "generally" performs well for accuracy and a balanced distribution performs well for AUC. Neither is always best, so the authors propose a budget-sensitive progressive sampling algorithm that finds a near-optimal distribution. — [Weiss & Provost 2003, JAIR](https://www.jair.org/index.php/jair/article/view/10346)
- **[Evidence] Buda, Maki & Mazurowski 2018 (Neural Networks 106:249–259; arXiv 1710.05381):** studied CNNs on MNIST, CIFAR-10 and ImageNet with artificially induced "step" and "linear" imbalance. Methods compared: oversampling, undersampling, two-phase training, and thresholding by prior class probabilities, alone and in combination. Main metric: multi-class ROC AUC. — [arXiv abstract](https://arxiv.org/abs/1710.05381)
  - Imbalance is detrimental, and the harm grows with task scale. — [Buda et al., Conclusions](https://arxiv.org/abs/1710.05381)
  - The harm "cannot be explained simply by the lower total number of training cases". It depends on how examples are spread across classes. — [Buda et al.](https://arxiv.org/abs/1710.05381)
  - Oversampling outperformed all other methods on ROC AUC in most cases, and it should be applied until the imbalance is completely eliminated. — [Buda et al.](https://arxiv.org/abs/1710.05381)
  - Undersampling "showed a generally poor performance", and in many scenarios it was worse than doing nothing. It matched oversampling only at extreme imbalance with many minority classes. The best undersampling ratio depends on the degree of imbalance. — [Buda et al.](https://arxiv.org/abs/1710.05381)
  - Oversampling did not cause CNN overfitting, unlike some classical ML models. — [Buda et al.](https://arxiv.org/abs/1710.05381)
  - To maximise accuracy, apply thresholding that compensates for prior class probabilities (divide each output by the class's training frequency). Combine it with the baseline or with oversampling, but not with undersampling. — [Buda et al.](https://arxiv.org/abs/1710.05381)
  - Scope caveat: the mildest imbalance tested was ρ = 2 (CIFAR-10; MNIST started at ρ = 10). Experiments were multi-class and trained from scratch, with no fine-tuning from pretrained weights. — [Buda et al. full text, Sec. 3](https://arxiv.org/abs/1710.05381)
- **[Evidence] van den Goorbergh, van Smeden, Timmerman & Van Calster 2022 (JAMIA 29(9):1525–1534):** compared random undersampling, random oversampling and SMOTE with standard and ridge logistic regression, using Monte Carlo simulation plus an ovarian-cancer case study. None of the corrections raised ROC AUC. All of them produced badly calibrated models that strongly overestimated the minority-class probability. Corrections improved the balance between sensitivity and specificity, but shifting the threshold achieved the same thing without changing the model. Conclusion: "outcome imbalance is not a problem in itself", and correction may make performance worse. — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395); [arXiv 2202.09101](https://arxiv.org/abs/2202.09101)
- **[Evidence] Elor & Averbuch-Elor 2022 ("To SMOTE, or not to SMOTE?", tabular data):** balancing helped weak classifiers but did not improve strong ones. Metric choice, classifier consistency and hyperparameter selection largely decided whether balancing looked useful. — [arXiv 2201.08528](https://arxiv.org/abs/2201.08528)
- **[Evidence, abstract-level only] Johnson & Khoshgoftaar 2019 (J Big Data 6:27), survey:** traditional methods such as data sampling and cost-sensitive learning work for deep learning. Methods that exploit neural feature learning look promising. Research on the topic is limited and concentrated on CNNs for computer vision. — [DOAJ record](https://doaj.org/article/d7c13b2130ee4ee68add6580cabd608c); [Springer PDF](https://journalofbigdata.springeropen.com/track/pdf/10.1186/s40537-019-0192-5)
- **[Evidence, abstract-level only] Japkowicz & Stephen 2002 (Intelligent Data Analysis 6(5):429–449):** how much imbalance hurts depends on concept complexity, training-set size and degree of imbalance together. The paper compares re-sampling with cost-modifying methods and tests C5.0, MLPs and SVMs. — [IOS Press record](https://content.iospress.com/articles/intelligent-data-analysis/ida00103); [author abstract page](https://www.site.uottawa.ca/~nat/Papers/classimbalance-abstract.html)

### Inferences
- [Rule of thumb] Across these sources the pattern is consistent: imbalance mostly moves the operating point (where the threshold sits), not the ranking ability. That makes threshold moving or re-weighting the cheapest fix, and undersampling the costliest, because it throws away information.
- [Rule of thumb] Class-weighted loss is the gradient-level equivalent of oversampling. Duplicating a sample k times and weighting it by k give the same expected loss. Buda's "oversampling is best" result therefore carries over to weighted cross-entropy, as long as training runs long enough. This is an inference; Buda et al. did not test loss weighting.
- [Rule of thumb] A 50/50 split is a reasonable target only if you get there by oversampling or weighting, and the metric you care about treats both classes equally (balanced accuracy, macro-recall). Reaching 50/50 by undersampling is the option the evidence argues against.

### Gaps
- I could not retrieve the full text of Johnson & Khoshgoftaar 2019 (the Springer page redirects to a login) or of Japkowicz & Stephen 2002. Their specific ROS-vs-RUS and threshold-moving findings are not verified here; only abstract-level claims are cited.
- I found no study that targets the exact setting here: mild imbalance (~1:3.4), n ≈ 1,600, ImageNet-pretrained backbone, binary task. Buda et al. trained from scratch and van den Goorbergh et al. studied tabular logistic regression.

## Q2. How do these choices affect ROC-AUC, balanced accuracy, calibration and precision/PR-AUC? Which metrics depend on class ratio?

### Takeaway
ROC-AUC, per-class recall (sensitivity, specificity) and balanced accuracy do not depend on the test-set class ratio. Precision, F1/macro-F1, PR-AUC/average precision, plain accuracy and calibration all do. Re-weighting or resampling the training data mainly moves the threshold and distorts calibration; it barely changes ROC-AUC. Threshold moving cannot change ROC-AUC at all.

### Cited Findings
- **[Evidence] ROC does not change with class ratio; PR does:** "The ROC plots are unchanged between balanced and imbalanced datasets," while "Only PRC changes with the ratio of positives and negatives." A random classifier's PR baseline is P/(P+N). The authors recommend PR plots for imbalanced data. — [Saito & Rehmsmeier 2015, PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432)
- **[Docs] Average precision baseline depends on prevalence:** "With random predictions, the AP is the fraction of positive samples." — [scikit-learn model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- **[Docs] Balanced accuracy:** the macro-average of per-class recall, equal to (TPR + TNR)/2 in the binary case. It "avoids inflated performance estimates on imbalanced datasets". `adjusted=True` rescales it so chance scores 0 (Youden's J / informedness). — [scikit-learn model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- **[Evidence] Thresholding leaves AUC unchanged:** multiplying a decision variable by any positive number does not change ROC AUC. Thresholding only picks the operating point. — [Buda et al. 2018, Sec. 4.4](https://arxiv.org/abs/1710.05381)
- **[Evidence] Resampling does not raise AUC but ruins calibration** (minority-class risk strongly overestimated). — [van den Goorbergh et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395)
- **[Evidence] Balanced training distribution suits AUC; natural distribution suits accuracy** (trees). — [Weiss & Provost 2003](https://www.jair.org/index.php/jair/article/view/10346)

### Inferences
- [Rule of thumb] Here is how the user's metrics behave:
  - ROC-AUC: threshold-free and prevalence-free. The training ratio can only affect it by changing what the model learns, and the evidence says that effect is small.
  - Balanced accuracy and per-class recall: prevalence-free at a fixed threshold, but highly sensitive to the threshold. A model trained on the natural ratio with a 0.5 cutoff will under-call ice. That looks like weak balanced accuracy even when ROC-AUC is the same as for a weighted model.
  - Macro-F1: averages each class's F1, and each class's precision depends on prevalence. It will move with the ice fraction in each site-grouped test fold.
- [Rule of thumb] Under site-grouped CV, each test fold can have a different ice prevalence because sites differ. ROC-AUC, recall and balanced accuracy stay comparable across folds. Precision, macro-F1 and PR-AUC do not, so they should be reported alongside each fold's prevalence (or the PR-AUC baseline P/(P+N)).
- [Rule of thumb] If calibrated probabilities matter (for example, reporting "probability of ice"), any class weighting or resampling has to be undone. See the prior-correction formula in Q4.

### Gaps
- I found no source that quantifies how much class weighting changes ROC-AUC for fine-tuned pretrained CNNs specifically. van den Goorbergh et al. cover logistic regression (relevant to the frozen-feature pipeline). Buda et al. cover from-scratch CNNs.

## Q3. At moderate imbalance (~1:3.4), is correction needed at all? What does undersampling cost with small n?

### Takeaway
For ranking (ROC-AUC), probably not: the evidence says correction does not raise AUC. For threshold-dependent metrics with a default 0.5 cutoff, yes, something must shift the operating point. A tuned threshold or class weights do that without losing any data. Undersampling to 50/50 here would throw away 861 of 1,226 open-water images, more than half the dataset. With small n, the evidence says that hurts more than it helps.

### Cited Findings
- **[Evidence]** How much imbalance hurts depends on training-set size and concept complexity, not on the ratio alone. — [Japkowicz & Stephen 2002 (abstract)](https://content.iospress.com/articles/intelligent-data-analysis/ida00103)
- **[Evidence]** Undersampling was often worse than the uncorrected baseline for CNNs. It became competitive only at extreme imbalance with many minority classes, where it mainly saves training time. — [Buda et al. 2018](https://arxiv.org/abs/1710.05381)
- **[Evidence]** In logistic regression simulations that varied sample size and event fraction, resampling corrections did not improve discrimination and harmed calibration. — [van den Goorbergh et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395)
- **[Evidence]** Balancing did not help strong classifiers. Apparent gains from balancing often came from evaluation choices (metric, hyperparameter tuning). — [Elor & Averbuch-Elor 2022](https://arxiv.org/abs/2201.08528)
- **[Docs]** imbalanced-learn's own example applies `RandomUnderSampler` to the whole dataset before CV. That gave over-optimistic CV balanced accuracy (0.724 vs 0.698 held out). Putting it inside a `Pipeline` so resampling happens only in each training fold fixed the gap (0.732 vs 0.727). Resampling before splitting also makes the test set stop reflecting the natural class distribution. — [imbalanced-learn common pitfalls](https://imbalanced-learn.org/stable/common_pitfalls.html)

### Inferences
- [Rule of thumb] Arithmetic on the user's counts: a 50/50 undersample keeps 730 of 1,591 images (≈46%) and discards ≈54%. That includes discarding variety in negative appearance (lighting, waves, glare, sites, months). These are exactly the hard negatives a small-data model needs.
- [Rule of thumb] Undersampling with a random seed also adds sampling variance. Results would then depend on which negatives were kept, which is another reason to avoid it at this n.
- [Rule of thumb] At 1:3.4, a sensible minimal approach is to train on all data and tune the threshold on inner validation data for balanced accuracy. A weighted model is a reasonable comparison arm. Both should land at similar balanced accuracy, and if they differ a lot, it is worth investigating.

### Gaps
- I found no source that gives an imbalance ratio below which correction is "unnecessary". Any such cutoff would be a rule of thumb.

## Q4. Practical recipe: scikit-learn weights, PyTorch weighting/sampling, threshold selection, prior shift and reporting

### Takeaway
Use one correction mechanism per model, compute it from the training fold only, and choose any threshold on held-out inner data, never on the outer test fold. In scikit-learn, `class_weight='balanced'` or `TunedThresholdClassifierCV`. In PyTorch, weighted `CrossEntropyLoss` or `WeightedRandomSampler`, not both. When probabilities matter, convert them back to the deployment prevalence with the prior-correction formula.

### Cited Findings
- **[Docs] scikit-learn `LogisticRegression(class_weight='balanced')`:** weights are `n_samples / (n_classes * np.bincount(y))`, and they are multiplied with any `sample_weight` passed to `fit`. — [scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- **[Docs] Threshold tuning in scikit-learn:** the default cutoff (probability > 0.5, or decision score > 0) is called a hard-coded rule that is "most certainly not ideal for most use cases".
  - `TunedThresholdClassifierCV` picks the threshold that maximises a chosen metric. It uses 5-fold stratified CV by default, and its default scoring metric is balanced accuracy.
  - The docs warn: "You should never use the same data for training the classifier and tuning the decision threshold." `cv="prefit"` is only for a classifier that has already been trained, tuned on a new validation set.
  - A float `cv` gives a single internal train/validation split.
  - `FixedThresholdClassifier` sets the threshold manually.
  - For a non-default positive class, the scorer must set `pos_label`.
  - [scikit-learn: tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- **[Docs] PyTorch `CrossEntropyLoss(weight=...)`:** "a manual rescaling weight given to each class", a tensor of size C. With class-index targets and `reduction='mean'`, the loss is divided by the sum of the target weights, not by the batch size. — [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)
- **[Docs] PyTorch `WeightedRandomSampler(weights, num_samples, replacement=True)`:** "Samples elements from [0,..,len(weights)-1] with given probabilities (weights)". Weights do not have to sum to one. — [PyTorch torch.utils.data](https://docs.pytorch.org/docs/2.15/data.html)
- **[Evidence] Prior correction:** network outputs estimate posterior probabilities p(i|x), which include the training prior p(i). Dividing each output by its training-class frequency compensates for the prior. — [Buda et al. 2018, Sec. 2.2](https://arxiv.org/abs/1710.05381)
- **[Evidence] Adjusting to new priors (prior/label shift):** a trained classifier's outputs can be re-scaled to new class priors without retraining. An EM procedure can also estimate unknown deployment priors from unlabeled data, and the adjusted outputs improved accuracy when priors shifted. — [Saerens, Latinne & Decaestecker 2002, Neural Computation 14(1):21–41 (open-access PDF)](https://dipot.ulb.ac.be/dspace/bitstream/2013/68391/1/Decaestecker_NeuralComp02.pdf)
- **[Docs]** Resampling must happen inside each training fold, through a pipeline, to avoid leakage and keep test folds at their natural distribution. — [imbalanced-learn common pitfalls](https://imbalanced-learn.org/stable/common_pitfalls.html)

### Inferences
- [Rule of thumb, arithmetic] With the full dataset, `'balanced'` weights would be about 1591/(2·365) ≈ 2.18 for ice and 1591/(2·1226) ≈ 0.65 for water. In site-grouped CV they must be recomputed per training fold. `class_weight='balanced'` inside a Pipeline does this automatically. For PyTorch, compute them from the training-fold labels.
- [Rule of thumb] **Don't stack corrections.** Weighted loss plus `WeightedRandomSampler` re-weights twice. The effective ice weight becomes roughly the square of the intended one (≈ 3.4² ≈ 11.3× relative to water instead of 3.4×), which over-corrects toward ice. Likewise, don't apply a balanced class weight and then also divide outputs by the training priors, because that double-shifts the threshold. Buda et al. found prior thresholding worked with the baseline or with oversampling, but should not be combined with undersampling. This "don't combine" rule is derived from how the two mechanisms work; I found no study that measured it.
- [Rule of thumb] Sampler vs. loss weight for ResNet-18: they have the same expected gradient. The sampler shows more augmented views of the 365 ice images per epoch but repeats them, while the loss weight keeps every image once per epoch but gives noisier per-batch gradients. Either is fine; pick one and report it.
- [Rule of thumb, derived from the Saerens/Buda prior formula] To recover calibrated probabilities after balanced training (effective prior 0.5), add ln(π/(1−π)) to the logit, where π is the target prevalence. For the full-data π ≈ 0.229 that is ln(365/1226) ≈ −1.21. For a site or season with a different ice prevalence, plug in that π.
- [Rule of thumb] Nested threshold selection under site-grouped CV:
  1. Outer fold = held-out sites.
  2. Inside the training sites, carve out a group-aware inner validation split, so no site appears in both.
  3. Fit on the inner-train part and pick the threshold that maximises balanced accuracy on inner-val.
  4. Optionally refit on all training sites.
  5. Apply the fixed threshold to the outer fold.
  `TunedThresholdClassifierCV` with a group-aware `cv` is meant to implement steps 2–4 for the logistic regression model. Not verified: I did not check whether it forwards `groups` to an inner group splitter.
- [Rule of thumb] Report, per outer fold:
  - test prevalence, and n_ice and n_water
  - ROC-AUC (ratio-free)
  - balanced accuracy and per-class recall at the inner-tuned threshold
  - macro-F1 and PR-AUC with the PR baseline
  - which correction was used, and the chosen threshold
  If probabilities are interpreted, add a calibration measure (Brier score or reliability curve) computed after prior correction.

### Gaps
- I did not verify whether `TunedThresholdClassifierCV` accepts and forwards `groups` for GroupKFold-style inner CV (it may need metadata routing, or a manual inner loop).
- I found no empirical study comparing weighted CE against `WeightedRandomSampler` for fine-tuned pretrained CNNs at mild imbalance.

## Q5. Interaction with a confounder (season/month): how does restricting or month-matching the data change class balance and the ratio choice?

### Takeaway
Restricting to months where both ice and open water occur (or matching negatives to positives by month) changes the class ratio as a side effect. More importantly, it changes which negatives the model sees. That is a study-design choice to remove a shortcut, not an imbalance correction, and it should be decided first. Class weights and thresholds are then computed on whatever restricted training set results. Random undersampling of negatives is the one "balancing" step that can quietly re-introduce or worsen the confound, because it changes the month mix of the negatives.

### Cited Findings
- **[Evidence]** The effect of imbalance depends on the *distribution* of examples, not just their number. — [Buda et al. 2018](https://arxiv.org/abs/1710.05381)
- **[Evidence]** A classifier's outputs encode its training priors. If deployment priors differ (for example, a winter-only subset vs. year-round data), outputs should be re-scaled to the new priors. — [Saerens et al. 2002](https://dipot.ulb.ac.be/dspace/bitstream/2013/68391/1/Decaestecker_NeuralComp02.pdf)
- **[Docs]** Resampling before splitting makes test sets unrepresentative of the natural distribution. — [imbalanced-learn common pitfalls](https://imbalanced-learn.org/stable/common_pitfalls.html)

### Inferences
- [Rule of thumb] If ice appears only in some months, a month-restricted dataset will probably be closer to 50/50 than 1:3.4, because many open-water summer images drop out. In that case the "should I balance?" question mostly goes away. Recompute `'balanced'` weights or the tuned threshold on the restricted training folds, and report the new prevalence.
- [Rule of thumb] A month-matched negative set is a form of matched sampling for confound control. Its point is that "month/season" can no longer predict the label. Its effect on the class ratio is incidental. A model trained on it has a different prior than the full dataset, so evaluating it on the full, unmatched data is a prior-shift setting. ROC-AUC and per-class recall stay comparable; precision, macro-F1, PR-AUC and probabilities need the prevalence noted and, for probabilities, the prior correction above.
- [Rule of thumb] Keep two analyses distinct in the write-up. (a) Full data at the natural ratio with weights or a tuned threshold. (b) Month-restricted or matched data, as a confound check. If (b) shows a large ROC-AUC drop relative to (a), the cause is the loss of a seasonal shortcut, not class balance, because ROC-AUC does not respond to class ratio.

### Gaps
- I found no published study of class-balance choice combined with seasonal confounding in remote-sensing or ice imagery. This section is reasoning built on the general sources above and should be presented as such.
