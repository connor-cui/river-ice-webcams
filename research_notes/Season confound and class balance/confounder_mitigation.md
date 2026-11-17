# Detecting and mitigating confounders / shortcut learning, applied to a seasonal confound (ice vs open-water river webcam classifier)

Context: binary ice vs open-water classifier on USGS river webcam photos (~365 ice / ~1,226 open water). Ice photos concentrate in Dec–Feb, open-water photos in Nov, Mar, Apr. Snow on banks, bare trees and sun angle can predict the label without the model looking at the river. Evaluation uses site-grouped CV on unseen rivers.

Evidence-vs-opinion convention used below: **[Evidence]** = measured result in the cited paper; **[Opinion/Rec]** = authors' recommendation or argument; **[Unverified]** = from my background knowledge, not re-read in this session (the report writer should treat these cautiously or drop them).

---

## Q1. What do the key shortcut/confounder papers show and recommend?

### Takeaway
Every one of the core papers shows the same pattern: when a nuisance variable (hospital, scanner, data source, camera location) is correlated with the label, CNNs learn it, internal/i.i.d. test scores look good, and the gap only appears under a test where the nuisance is broken from the label (external site, matched test set, counterfactual edits). The common recommendations are (a) test out of distribution / on confounder-matched data, (b) run "strong baseline" checks that use only the nuisance, (c) look at what the model attends to, and (d) report metadata on the confounders.

### Cited Findings

**Geirhos et al. 2020, "Shortcut learning in deep neural networks" (Nature Machine Intelligence perspective, DOI 10.1038/s42256-020-00257-z)**
- Definition: shortcuts are decision rules that do well on standard benchmarks but fail to transfer to more challenging test conditions such as real-world scenarios. — [arXiv 2004.07780](https://arxiv.org/abs/2004.07780)
- Uses the "cow on grass" example: if cows are mostly on grassland in training data, detecting grass instead of cows becomes a successful strategy, and the model fails for a cow on a beach. This is the direct analogue of "snow on the banks" standing in for "ice on the river." — [arXiv 2004.07780 (full text)](https://arxiv.org/pdf/2004.07780)
- Cites Zech et al.: a pneumonia classifier learned to identify hospital systems (e.g., a hospital-specific metal token) and, together with each hospital's pneumonia prevalence, achieved reasonably good prediction "without learning much about pneumonia at all." — [arXiv 2004.07780](https://arxiv.org/pdf/2004.07780)
- [Opinion/Rec] Four final recommendations: (1) shortcut learning is ubiquitous ("connecting the dots"); (2) interpret results carefully before attributing high-level abilities; (3) test o.o.d. generalisation, since i.i.d. test data "is insufficient to distinguish between intended and unintended (shortcut) solutions"; (4) understand what makes a solution easy to learn. — [arXiv 2004.07780](https://arxiv.org/pdf/2004.07780)
- [Opinion/Rec] "Morgan's Canon for machine learning": "Never attribute to high-level abilities that which can be adequately explained by shortcut learning." Also recommends testing "(surprisingly) strong baselines" that do not use the intended features (e.g., answering movie questions without showing the movie). — [arXiv 2004.07780](https://arxiv.org/pdf/2004.07780)
- [Opinion/Rec] Good o.o.d. tests need (i) a clear distribution shift, (ii) a well-defined intended solution, (iii) to be hard for current models. Training a classifier to distinguish dataset A from A' can reveal a shift. — [arXiv 2004.07780](https://arxiv.org/pdf/2004.07780)

**Beery, Van Horn & Perona 2018, "Recognition in Terra Incognita" (ECCV)**
- [Evidence] Caltech Camera Traps benchmark split: 57,868 images from 20 locations; "cis" = locations seen in training, "trans" = unseen locations. Training 13,553 images; cis test 15,827; trans test 23,275. Cis test uses odd days, training even days, from the same cameras. — [arXiv 1807.04975 (full text)](https://arxiv.org/pdf/1807.04975)
- [Evidence] Full-image classification: top-1 error 20.83% cis vs 41.08% trans (97% increase). Classifier trained on cropped bounding boxes: 8.14% cis vs 19.56% trans; with optimistic "oracle" sequence information, 5.52% vs 12.06% (still ~118% increase). — [arXiv 1807.04975](https://arxiv.org/pdf/1807.04975)
- [Evidence] Matching cis error at trans locations needed roughly a 20x increase in training examples per class. — [arXiv 1807.04975](https://arxiv.org/pdf/1807.04975)
- [Evidence] Detection generalized better than classification: ~30% error increase for detection vs ~115% for classification (mAP ~77% cis vs ~71% trans without sequence info). — [arXiv 1807.04975](https://arxiv.org/pdf/1807.04975)
- [Evidence/Interpretation] Because cameras are fixed, backgrounds barely change, so models can memorize location-specific background; generalization to new locations is "poor, especially for classification systems." — [arXiv 1807.04975](https://arxiv.org/abs/1807.04975)
- Relevance: a fixed webcam per river is the same set-up as a fixed camera trap; site-grouped CV is the "trans" test. Cropping to the object (here, the water surface) reduced error but did not close the gap.

**Zech et al. 2018, PLOS Medicine (pneumonia CNN, hospital confound)**
- [Evidence] Pneumonia prevalence differed hugely by site: MSH 34.2%, NIH 1.2%, IU 1.0%. — [PLOS Med](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683)
- [Evidence] A CNN identified the hospital system from the radiograph for 99.95% of NIH, 99.98% of MSH and 95.59% of IU test images, and the MSH department (inpatient vs ED) with 100% accuracy. — [PLOS Med](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683)
- [Evidence] Joint MSH+NIH model: internal AUC 0.931 vs external IU AUC 0.815. A trivial model using only each site's prevalence (i.e., the confounder alone) reached AUC 0.861 on the joint test set. — [PLOS Med](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683)
- [Evidence] Engineered-prevalence experiment: holding total prevalence fixed but varying how strongly site predicted label, internal AUC rose from 0.739 (balanced, 5% at both sites) to 0.899 (most imbalanced), while external AUC fell (0.641–0.703 imbalanced vs 0.732 balanced; balanced model's internal ≈ external, P = 0.880). "The more predictive a hospital system was of pneumonia, the more it was exploited." — [PLOS Med](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683)
- [Opinion/Rec] Internal test estimates "may overstate their likely real-world performance"; use fully external, multi-site testing. — [PLOS Med](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683)
- Relevance: this is the clearest primary evidence that (a) a confounder-only baseline can look impressive, and (b) balancing the confounder across classes in training trades a lower internal score for better external transfer.

**DeGrave, Janizek & Lee 2021, Nature Machine Intelligence 3:610–619 (COVID-19 radiograph shortcuts)**
- [Evidence] Dataset I was "worst-case" confounded: all negatives from NIH ChestX-ray14 (112,120 images), all positives from GitHub-COVID (408 images). Dataset II used same-region sources (PadChest negatives; BIMCV-COVID-19+ positives). Dataset I models lost about half their performance on external data; Dataset II models also did well internally but poorly externally. — [PMC7523163 (preprint)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7523163/); journal version [doi 10.1038/s42256-021-00338-7](https://www.nature.com/articles/s42256-021-00338-7)
- [Evidence] Detection methods: saliency maps (Expected Gradients) highlighted laterality markers, text, image edges, shoulders; CycleGAN counterfactuals changed markers/annotations/borders as well as lung opacity; patch-swap tests (swapping laterality markers changed log-odds by −5.63 for positives and +13.85 for negatives vs 1,000 random-patch controls). — [PMC7523163](https://pmc.ncbi.nlm.nih.gov/articles/PMC7523163/)
- [Evidence] Simpler models (logistic regression, AlexNet) and relabeling did not close the gap; patient sex and AP/PA projection were shortcuts that carried over across datasets, so external validation alone can miss shortcuts. — [PMC7523163](https://pmc.ncbi.nlm.nih.gov/articles/PMC7523163/)
- [Opinion/Rec] Treat explainable AI as a prerequisite for deployment; collect training data processed the same way as the target population; routinely report confounder metadata. — [PMC7523163](https://pmc.ncbi.nlm.nih.gov/articles/PMC7523163/)
- Relevance: site-grouped CV (your "external" test) does not by itself rule out the seasonal shortcut, because season co-varies with the label at every river, just as sex/projection did across hospitals.

**Badgeley et al. 2019, npj Digital Medicine (hip fracture; scanner/patient/process confounds)**
- [Evidence] Image-only fracture AUC 0.78. From the same images a model predicted scanner model (AUC 1.00), scanner manufacturer (0.98) and high-priority order (0.79). — [PMC6550136](https://pmc.ncbi.nlm.nih.gov/articles/PMC6550136/)
- [Evidence] Patient and hospital-process variables alone (no image) gave AUC 0.79 and 0.89; image + all covariates 0.91. — [PMC6550136](https://pmc.ncbi.nlm.nih.gov/articles/PMC6550136/)
- [Evidence] Matched case-control test sets: random 0.77; matched on age+gender 0.76; matched on all patient variables 0.67 (p = 0.003); matched on patient + hospital-process variables 0.52 (95% CI 0.46–0.58), i.e., chance. — [PMC6550136](https://pmc.ncbi.nlm.nih.gov/articles/PMC6550136/)
- [Evidence] Matched test sets were ~405–416 radiographs (~50% prevalence) vs a 5,970-image cross-sectional test set; training set 17,587 radiographs with 572 fractures. — [PMC6550136](https://pmc.ncbi.nlm.nih.gov/articles/PMC6550136/)
- [Opinion/Rec] Demographic matching alone did not reveal the dependence; match on richer covariates; consider localization before classification; collect complete metadata. — [PMC6550136](https://pmc.ncbi.nlm.nih.gov/articles/PMC6550136/)
- Relevance: strongest primary evidence that a small confounder-matched test set (~400 images) is enough to expose a shortcut, and that matching on the "obvious" variable may not be enough (month alone may not capture snow cover/sun angle).

**Kapoor & Narayanan 2023, "Leakage and the reproducibility crisis in ML-based science" (Patterns)**
- [Evidence] Survey found leakage-type errors in 17 fields affecting 329 papers (arXiv version count). — [arXiv 2207.07048](https://arxiv.org/abs/2207.07048). Note: the task brief cites 294 papers; I could not confirm 294 in this session, and the arXiv text I read says 329. The report writer should check the journal version before quoting a number.
- Taxonomy of 8 leakage types: [L1.1] no test set; [L1.2] pre-processing on train+test; [L1.3] feature selection on train+test; [L1.4] duplicates; [L2] illegitimate features (e.g., a proxy for the outcome); [L3.1] temporal leakage; [L3.2] non-independence between train and test; [L3.3] sampling bias in test distribution. — [arXiv 2207.07048 (full text)](https://arxiv.org/pdf/2207.07048)
- [L3.2] Non-independence: train/test from "the same people or units" is leakage unless the claim is about a distribution with the same dependence; they point to block cross-validation as a fix. — [arXiv 2207.07048](https://arxiv.org/pdf/2207.07048)
- [L3.3] Sampling bias: they explicitly classify Zech et al.'s hospital effect here. — [arXiv 2207.07048](https://arxiv.org/pdf/2207.07048)
- [L2] Legitimacy of a feature "requires domain knowledge"; researchers should justify each feature. [Opinion/Rec] Model info sheets ask authors to argue clean separation (L1), legitimacy of features (L2), and that the test set matches the distribution of scientific interest (L3). — [arXiv 2207.07048](https://arxiv.org/pdf/2207.07048)

### Inferences
- In the ice project, site-grouped CV handles L3.2 (same river in train and test). The seasonal confound is closer to L2 (the background scenery is a proxy for the label) plus L3.3 (test months are not representative of the claim "detects ice regardless of season," e.g., early-winter open water or late-March ice).
- The Zech engineered-prevalence and Badgeley matched-test results are the two most directly reusable designs for a student project: one changes the confounder–label association in training, the other in testing.
- Consecutive frames from one webcam on one day are near-duplicates (L1.4/L3.2). If any split is ever done within a site (e.g., a temporal hold-out), whole days or weeks should be kept together.

### Gaps
- Could not confirm the "294 papers" figure for the Patterns version; arXiv text says 329.
- Beery et al. do not run an experiment isolating background vs animal pixels; the background claim is the authors' interpretation plus the crop experiment.
- Exact external AUCs for DeGrave et al. are only in figures not readable from the text.

---

## Q2. Concrete mitigation options and their trade-offs

### Takeaway
For diagnosis, the cheapest and most convincing tools are: a confounder-only baseline (month → label), per-month metrics, and a confounder-balanced/matched test set. For mitigation, simple group balancing (subsample or reweight so each month×label cell is equal) matches fancier methods like group DRO on standard benchmarks. Adversarial removal (CF-Net, gradient reversal) works in published medical studies but adds hyperparameters and instability. Saliency maps are useful as supporting evidence, not as proof.

### Cited Findings

**Confounder-only baseline (predict label from month alone)**
- [Evidence] Zech et al.: a prevalence-only "model" achieved AUC 0.861 on the joint test set, versus 0.931 for the CNN, showing most apparent skill could come from the confounder. — [PLOS Med](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683)
- [Evidence] Badgeley et al.: hospital-process variables alone gave fracture AUC 0.89, higher than the image model (0.78). — [PMC6550136](https://pmc.ncbi.nlm.nih.gov/articles/PMC6550136/)
- [Opinion/Rec] Geirhos et al. recommend testing "(surprisingly) strong baselines" that do not use intended features. — [arXiv 2004.07780](https://arxiv.org/pdf/2004.07780)
- [Evidence] Chyzhyk et al. include "prediction from confounds only" as a reference point (e.g., UKBB age: confounds-only MAE 6.24 vs confound-isolated CV 5.08). — [GigaScience 2022](https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giac014/6547681)
- [Opinion/Rec] Dinga et al. propose treating the model's predictions like any candidate biomarker and testing how much outcome variance they explain beyond the confounds (i.e., compare outcome ~ confounds vs outcome ~ confounds + predictions); they argue input-side confound regression is insufficient because ML models can learn confound information that cannot be regressed out of each feature. — [bioRxiv 10.1101/2020.08.17.255034](https://www.biorxiv.org/content/10.1101/2020.08.17.255034v1.abstract) (abstract-level; full text was rate-limited during this session)

**Confounder-balanced / matched test set**
- [Evidence] Badgeley et al.: a test set matched on patient + hospital-process variables dropped fracture AUC from 0.78 to 0.52 (chance), with only ~411 images. — [PMC6550136](https://pmc.ncbi.nlm.nih.gov/articles/PMC6550136/)
- [Evidence] Chyzhyk et al.'s confound-isolating cross-validation (CICV) subsamples a test set (one-fifth of data) in which target and confound are independent (via kernel density / importance sampling), trains on the rest. In CamCan, age–fluid-intelligence correlation went from ρ = −0.67 (full) to about −0.07 in the final test set. For CamCan fluid intelligence, MAE was 4.10 (no deconfounding, P < 0.001) vs 4.31 for CICV (P = 0.06), i.e., the apparent signal largely vanished once the confound was decorrelated. — [GigaScience 2022](https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giac014/6547681)
- [Opinion/Rec] Chyzhyk et al.: "deconfounding should not be applied to the train and test data jointly"; use CICV to measure confound-free predictive accuracy; subsampling worked reliably only when it left roughly ≥300 participants. — [GigaScience 2022](https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giac014/6547681)

**Per-stratum (per-month) metrics / worst-group reporting**
- [Evidence] Sagawa et al. define the target as worst-group accuracy across predefined groups; average accuracy hides poor performance on minority groups (e.g., open water in January). — [arXiv 1911.08731](https://arxiv.org/abs/1911.08731)
- [Evidence] Idrissi et al.: group labels are "most critical for model selection purposes" — i.e., the main use of month labels may be choosing the model/epoch by worst-group validation accuracy, not changing the training loss. — [arXiv 2110.14503](https://arxiv.org/abs/2110.14503)

**Matching / stratified subsampling vs reweighting in training**
- [Evidence] Zech et al.'s engineered cohorts: making site non-predictive of the label in training (balanced 5%/5%) gave external AUC 0.732 vs 0.641–0.703 for confounded training, at the cost of a lower internal score (0.739 vs up to 0.899). — [PLOS Med](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683)
- [Evidence] Idrissi et al. (CLeaR 2022): SUBG = subsample every (class × attribute) group to the size of the smallest group; RWG = reweight groups to be balanced in expectation. Worst-group accuracy (ResNet-50, ImageNet-pretrained): Waterbirds ERM 85.5, RWG 87.6, SUBG 89.1, gDRO 87.1; CelebA ERM 79.7, RWG 84.3, SUBG 85.6, gDRO 86.9. Simple balancing matched state-of-the-art within error bars on 3 of 4 benchmarks. — [arXiv 2110.14503 (full text)](https://arxiv.org/pdf/2110.14503)
- [Evidence] Same paper: RWY, RWG and gDRO "peak in worst-group-accuracy early, and then degrade," while SUBG was stable over long training. Subsampling by class only (SUBY) underperformed, sometimes worse than ERM, because rare groups may barely be sampled. — [arXiv 2110.14503](https://arxiv.org/pdf/2110.14503)
- [Opinion/Rec] Idrissi et al. recommend "try data subsampling first" (faster, less sensitive to regularization hyperparameters, stable during long training). — [arXiv 2110.14503](https://arxiv.org/pdf/2110.14503)
- [Evidence] Byrd & Lipton (ICML 2019): importance weighting affects deep nets early in training but its effect diminishes over epochs; L2 regularization and batch norm partly restore it, dropout does not. — [arXiv 1812.03372](https://arxiv.org/abs/1812.03372)
- [Evidence] Sagawa et al.: for overparameterized nets, group DRO alone fails because worst-group training loss reaches ~0; strong L2 or early stopping is required, after which worst-group accuracy improves 10–40 points. — [arXiv 1911.08731](https://arxiv.org/abs/1911.08731)
- Tools: scikit-learn `compute_sample_weight` / `class_weight` and `sample_weight` arguments for weighting — [scikit-learn docs](https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_sample_weight.html); `StratifiedGroupKFold` keeps groups (rivers) intact while approximately stratifying the label — [scikit-learn docs](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html); PyTorch `WeightedRandomSampler` and the `weight` argument of `CrossEntropyLoss` for reweighting/oversampling — [PyTorch data docs](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.WeightedRandomSampler), [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

**Restriction (train/test only where the confounder doesn't vary, e.g., Dec–Feb)**
- [Evidence, indirect] Zech's "balanced" cohort and Badgeley's matched sets are forms of restriction/matching; both show restricted/matched evaluation gives a more honest, lower number. — [PLOS Med](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683); [PMC6550136](https://pmc.ncbi.nlm.nih.gov/articles/PMC6550136/)
- [Opinion/Rec] CF-Net authors still recommend "confounder-matched cohorts with adequate sample sizes" and say their method does not guarantee bias removal when cohorts differ completely in confounder distribution. — [PMC7691500](https://pmc.ncbi.nlm.nih.gov/articles/PMC7691500/)

**Masking / cropping to region of interest**
- [Evidence] Beery et al.: classifiers trained on cropped animal boxes cut trans-location error from 41.08% to 19.56%, but the relative cis→trans gap remained (~140%). — [arXiv 1807.04975](https://arxiv.org/pdf/1807.04975)
- [Opinion/Rec] Badgeley et al. suggest localization before classification to reduce dependence on non-biological signal. — [PMC6550136](https://pmc.ncbi.nlm.nih.gov/articles/PMC6550136/)

**Grad-CAM / occlusion / counterfactual checks**
- [Evidence] DeGrave et al. combined saliency maps, CycleGAN counterfactuals and patch-swap tests; the patch-swap test gave quantitative, significance-tested evidence (vs 1,000 random-patch controls). — [PMC7523163](https://pmc.ncbi.nlm.nih.gov/articles/PMC7523163/)
- [Unverified] Grad-CAM (Selvaraju et al.) produces class-discriminative heatmaps from the last conv layer — [arXiv 1610.02391](https://arxiv.org/abs/1610.02391). Adebayo et al. 2018 "Sanity checks for saliency maps" reported that some saliency methods are largely insensitive to model weights and data labels, so heatmaps alone are weak evidence — [arXiv 1810.03292](https://arxiv.org/abs/1810.03292). Not re-read this session.
- [Evidence] Zhao et al. note saliency maps cannot be derived directly from their confounder branch, making visualization of confounding harder. — [PMC7691500](https://pmc.ncbi.nlm.nih.gov/articles/PMC7691500/)

**Group DRO (Sagawa et al. 2020, ICLR)**
- [Evidence] Minimizes worst-case loss over predefined groups; needs strong regularization (large L2 or early stopping); 10–40 point worst-group gains on one NLI and two image tasks. — [arXiv 1911.08731](https://arxiv.org/abs/1911.08731)
- [Evidence] Idrissi et al. found gDRO only clearly beat simple balancing on MultiNLI (78.0 vs ~69), where the spurious correlation was mild; on Waterbirds SUBG (89.1) ≥ gDRO (87.1). — [arXiv 2110.14503](https://arxiv.org/pdf/2110.14503)

**Last-layer retraining (DFR)**
- [Evidence] Kirichenko, Izmailov & Wilson (ICLR 2023): networks often still learn core features even when they rely on spurious ones; simply retraining the last layer matches or beats state-of-the-art on spurious-correlation benchmarks, in minutes on one GPU. — [arXiv 2204.02937](https://arxiv.org/abs/2204.02937)

**Adversarial confounder removal**
- [Evidence] Zhao, Adeli & Pohl 2020 (Nature Communications 11:6010), CF-Net: feature extractor + label predictor + confounder predictor trained adversarially with a squared-correlation loss; the confounder predictor is trained only within one label class (y-conditioned), so it removes the direct feature–confounder link while keeping the part explained through y. — [PMC7691500](https://pmc.ncbi.nlm.nih.gov/articles/PMC7691500/)
- [Evidence] HIV MRI (223 controls, 122 HIV; age confound): balanced accuracy 74.1% vs 71.6% baseline (p = 0.068, trend only); on an age-matched subset 74.2% vs 68.4% (p = 0.035). Age was predictable from baseline features (r = 0.95) but nearly not from CF-Net features (r = 0.12). Bone age (12,611 X-rays; sex confound): MAE 11.2 vs 13.8 months. NCANDA: whole-cohort accuracy slightly fell (90.3% → 88.8%) while the confounded subgroup improved (79.5% → 87.8%). — [PMC7691500](https://pmc.ncbi.nlm.nih.gov/articles/PMC7691500/)
- [Evidence] Limitations stated: single known confounder only; choice of conditioning cohort matters (conditioning on girls did worse due to poor PDS coverage). — [PMC7691500](https://pmc.ncbi.nlm.nih.gov/articles/PMC7691500/)
- Related: Adeli et al. (WACV 2021) adversarial loss encouraging "a vanished correlation between the bias and the learned features." — [arXiv 1910.03676](https://arxiv.org/abs/1910.03676)
- [Unverified] Ganin & Lempitsky 2015 (ICML), "Unsupervised domain adaptation by backpropagation," introduced the gradient reversal layer: a domain classifier on shared features whose gradient is multiplied by −λ before reaching the feature extractor. — [arXiv 1409.7495](https://arxiv.org/abs/1409.7495). Not re-read this session.

**Confound regression on inputs (neuroimaging literature)**
- [Evidence] Chyzhyk et al.: joint (train+test) deconfounding is invalid; out-of-sample deconfounding can be pessimistic (UKBB age: MAE 8.23, worse than chance) because it removes shared signal. — [GigaScience 2022](https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giac014/6547681)
- [Unverified] Snoek, Miletić & Scholte 2019 (NeuroImage), "How to control for confounds in decoding analyses of neuroimaging data," reported that post-hoc counterbalancing can bias accuracy and recommended cross-validated confound regression. — [NeuroImage 2019](https://www.sciencedirect.com/science/article/pii/S1053811918319463). Not fetched this session; verify before citing.
- Note: input-level confound regression does not map cleanly onto raw image pixels, so it is mostly relevant as background.

### Inferences
- Month is a coarse proxy. Snow on banks and sun angle also vary by year, latitude and site. Badgeley's finding that demographic matching alone missed the confound suggests matching on month alone could under-detect the shortcut; a "snow on banks yes/no" or "date ± days" variable would be stronger if available.
- Masking the banks/sky (keeping only the water region per site) is the direct analogue of Beery's cropping. With fixed webcams, one hand-drawn polygon per site is cheap. It reduces but likely does not remove the confound (water colour, glare and lighting still vary with season).
- Saliency maps on a handful of images are persuasive in a write-up only when paired with a quantitative test (per-month metrics, matched test set, or an occlusion test like masking the banks and measuring the change in predicted probability).
- Adversarial removal is the hardest to get right and needs a confounder that varies within each class. If almost no ice images exist in Nov/Mar/Apr, the y-conditioned confounder branch (CF-Net) has little to learn from.

### Gaps
- No primary study found that applies these methods to river-ice or snow imagery specifically.
- Snoek et al. 2019, Grad-CAM, Adebayo et al. and Ganin & Lempitsky were not re-read this session; claims marked [Unverified].
- Dinga et al. full text was rate-limited (HTTP 429); only the abstract-level argument is reported.

---

## Q3. Which options are feasible and convincing for ~365 positive / ~1,226 negative images and a beginner at ~10 h/week?

### Takeaway
Feasible and convincing: (1) month-only baseline, (2) per-month and per-site metrics with worst-month accuracy, (3) a month-balanced evaluation subset, (4) month×label group-balanced training (subsample or reweight, choose by worst-group validation), (5) a site-specific water-region mask as an ablation, and (6) Grad-CAM/occlusion on a few images as supporting evidence. Group DRO and last-layer retraining are feasible extras. Adversarial removal (CF-Net / gradient reversal) is probably not worth it at this scale and skill level.

### Cited Findings
- [Evidence] A matched test set of ~400 images was enough to show a drop from AUC 0.78 to 0.52 in Badgeley et al. — [PMC6550136](https://pmc.ncbi.nlm.nih.gov/articles/PMC6550136/)
- [Evidence] Simple balancing has fewer hyperparameters and trains faster; subsampling baselines were 3.8x faster than JTT. — [arXiv 2110.14503](https://arxiv.org/pdf/2110.14503)
- [Evidence] Subsampling to the smallest group still worked on Waterbirds: the smallest training group is 56 images (vs 3,498 in the largest), so SUBG trains on about 4×56 = 224 of 4,795 images and still reached 89.1% worst-group accuracy with an ImageNet-pretrained ResNet-50. (The 224 figure is my arithmetic from their Table 1 group counts.) — [arXiv 2110.14503](https://arxiv.org/pdf/2110.14503)
- [Evidence] Group DRO requires strong L2 or early stopping to help; reweighting effects fade with long training unless regularized. These are extra tuning burdens for a beginner. — [arXiv 1911.08731](https://arxiv.org/abs/1911.08731); [arXiv 1812.03372](https://arxiv.org/abs/1812.03372)
- [Evidence] Last-layer retraining needs only minutes on one GPU. — [arXiv 2204.02937](https://arxiv.org/abs/2204.02937)
- [Evidence] CF-Net was demonstrated on cohorts of 345 to 12,611 subjects, with a non-significant whole-cohort gain on the smallest (HIV, n = 345); it requires choosing a conditioning cohort and a min-max training loop. — [PMC7691500](https://pmc.ncbi.nlm.nih.gov/articles/PMC7691500/)
- [Evidence] Chyzhyk et al. found subsampling-based confound-isolated test sets reliable only with roughly ≥300 participants left. — [GigaScience 2022](https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giac014/6547681)
- `StratifiedGroupKFold` can keep rivers intact while roughly balancing labels per fold. — [scikit-learn docs](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

### Inferences
- Suggested priority order for a student project (my judgement, not from a source):
  1. **Month-only baseline** (logistic regression on month one-hot, same site-grouped folds). It takes under an hour and is the single most persuasive diagnostic (Zech's prevalence-only AUC 0.861 is the model). If the CNN barely beats it, say so.
  2. **Per-month confusion matrices and worst-month accuracy** pooled across folds. Hours, not days.
  3. **Month-balanced evaluation**: report metrics only on months where both classes occur (e.g., any month with ≥N ice and ≥N open-water images), or on a matched subset that pairs each ice image with an open-water image from the same month (and ideally the same site). This is the Badgeley design.
  4. **Group-balanced training** with groups = month (or season bin) × label, via `WeightedRandomSampler` or loss weights; select epochs by worst-group validation accuracy, as Idrissi et al. advise. Compare against plain class weighting.
  5. **Water-region mask ablation**: train and test with banks/sky blacked out; report the change. One polygon per site.
  6. **Grad-CAM or occlusion** on ~10–20 correct and incorrect images per class, plus a quantitative occlusion test (mask the banks only, measure the shift in mean predicted ice probability).
- Group DRO is optional: the PyTorch implementation from Sagawa et al. is short, but it adds tuning. Last-layer retraining on a month-balanced subset is a cheap alternative.
- Skip adversarial removal unless time remains; the reported gains were modest and it is fragile.
- Cells with very few images (e.g., ice in November or April) will give noisy per-month estimates. Report counts next to every per-month metric and use confidence intervals (e.g., bootstrap over sites).

### Gaps
- No source directly benchmarks these methods at ~1,600 images with an ImageNet-pretrained backbone on a binary task; feasibility is extrapolated from Waterbirds (4,795 training images) and small medical cohorts.
- Time cost estimates in the priority list are my judgement, not sourced.

---

## Q4. How much data does restriction cost vs the bias it removes; matching vs reweighting with small samples

### Takeaway
Restriction and matching can discard most of the data. Badgeley's matched test sets were ~93% smaller than the full test set, and Waterbirds SUBG used ~5% of training images, yet both remained informative or competitive. On standard benchmarks, subsampling (matching-like) was about as good as or better than reweighting for worst-group accuracy and more stable during long training. Reweighting keeps all data but its effect fades in overparameterized networks unless regularized or early-stopped. No source quantifies the cost at the exact scale of this project.

### Cited Findings
- [Evidence] Badgeley et al.: matched test sets ≈ 405–416 radiographs vs 5,970 in the cross-sectional test set (~93% smaller); the PT+HP-matched set also covered fewer scanners (6 vs 11). Despite the size, it revealed a drop to chance (0.52). — [PMC6550136](https://pmc.ncbi.nlm.nih.gov/articles/PMC6550136/)
- [Evidence] Zech et al.: balancing the confounder in training cost internal AUC (0.739 vs up to 0.899) but gave the best external AUC (0.732) and internal ≈ external agreement. — [PLOS Med](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683)
- [Evidence] Idrissi et al.: worst-group accuracy SUBG vs RWG: Waterbirds 89.1 vs 87.6; CelebA 85.6 vs 84.3; MultiNLI 68.9 vs 69.6; CivilComments 71.8 vs 72.0 (average 78.8 vs 78.4). "SUBG outperforms RWG by a small margin." — [arXiv 2110.14503](https://arxiv.org/pdf/2110.14503)
- [Evidence] Idrissi et al.: where the spurious correlation is mild (MultiNLI), balancing hurt relative to gDRO because "subsampling throws away a big proportion of the data, and reweighting has a similar effect when stopped early." — [arXiv 2110.14503](https://arxiv.org/pdf/2110.14503)
- [Evidence] Idrissi et al.: subsampling and reweighting can give different decision boundaries because of interactions with regularization; without regularization, positive reweighting does not change the max-margin solution in linearly separable problems. — [arXiv 2110.14503](https://arxiv.org/pdf/2110.14503)
- [Evidence] Byrd & Lipton: importance-weighting effects diminish as deep nets train longer. — [arXiv 1812.03372](https://arxiv.org/abs/1812.03372)
- [Evidence] Beery et al.: reaching cis-level error at unseen locations would need ~20x more training examples, so "just add data" is an expensive alternative to fixing the confound. — [arXiv 1807.04975](https://arxiv.org/pdf/1807.04975). [Opinion/Rec] Idrissi et al. similarly "question the mantra 'just collect more data'" for worst-group accuracy. — [arXiv 2110.14503](https://arxiv.org/pdf/2110.14503)
- [Evidence] Chyzhyk et al.: decorrelating the confound in a held-out fifth of the data dropped correlation from −0.67 to about −0.07 and made the apparent fluid-intelligence signal non-significant (P = 0.06); they caution the procedure needs roughly ≥300 remaining samples. — [GigaScience 2022](https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giac014/6547681)
- [Opinion/Rec] CF-Net authors: matched cohorts with adequate sample size remain recommended alongside adversarial methods. — [PMC7691500](https://pmc.ncbi.nlm.nih.gov/articles/PMC7691500/)

### Inferences
- For this dataset, restriction to Dec–Feb would keep most ice images but could leave very few open-water images (if open water clusters in Nov/Mar/Apr), so the restricted problem may be too small or one-sided. The student should first tabulate the month × label × site counts; the smallest non-empty cell sets how much subsampling costs.
- A practical compromise: use group reweighting (or oversampling) for **training** so no images are thrown away, and use a matched/balanced subset only for **evaluation**, where Badgeley shows a few hundred images suffice. Then select the epoch by worst-month validation accuracy to counter the fading-weight effect.
- If a few months contain both classes in reasonable numbers (e.g., Dec and Mar), the "within-month" metric on those months is the cleanest single number for the claim "the model sees ice, not season."
- Season bins (early winter / mid winter / late winter) may give larger cells than individual months while still breaking much of the association.

### Gaps
- No primary source gives a general formula or empirical curve for "data lost vs bias removed" for restriction; the evidence is case-by-case (Badgeley, Zech, Idrissi, Chyzhyk).
- Evidence on matching vs reweighting with small image datasets (<2,000 images) specifically was not found; Idrissi's benchmarks use thousands to hundreds of thousands of training examples, and Waterbirds' minority groups (56 images) are the closest small-sample case.
- The month × label × site counts for the USGS data were not available to me, so the actual cost of restriction for this project cannot be computed here.
