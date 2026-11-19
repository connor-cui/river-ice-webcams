# Abstention ("can't tell"), partial-ice classes, and how to evaluate them under noisy labels

Scope: whether adding a reject option or a partial-ice class to the river-ice classifier (frozen DINOv2-B features + logistic regression; ~1,350 dev photos from ~180 USGS gage groups; held-out sets of 209 / 256 / ~110 photos; label ceiling vs USGS labels about 0.93-0.97; about 60% of remaining held-out errors on disputed-label, partial/shore-ice or unusable photos; AI-reviewer verdicts I/O/P/U on error photos only) is a defensible, measurable improvement.

Research done 2026-11-19 with about 20 search/fetch calls. Where I could only reach an abstract or a secondary summary, I say so. Several 2025-2026 arXiv preprints turned up; they are flagged as unverified preprints.

## 1. Selective classification: risk-coverage curves, AURC/E-AURC, fixed-coverage risk, CIs, and picking the threshold without test leakage

### Takeaway
The standard tools are the risk-coverage (RC) curve, selective risk at a fixed coverage, and the area under the RC curve (AURC, or its excess version E-AURC). A 2024 NeurIPS paper argues that AURC is a flawed summary and recommends AUGRC (area under the generalized risk-coverage curve) for comparing methods, with selective risk at a named working point kept for reporting to users. The threshold has to be fixed on dev data (out-of-fold, grouped by site) or calibrated with a finite-sample method such as SGR or Learn-then-Test. Either way it must never be tuned on the held-out sets.

### Cited Findings
- Geifman & El-Yaniv (NeurIPS 2017), *Selective Classification for Deep Neural Networks*. Given a trained network, the method builds a selective classifier: the user sets a desired risk level, and the classifier rejects inputs as needed so that the risk holds "with high probability". Their headline result was a guaranteed 2% top-5 error on ImageNet, with probability 99.9%, at almost 60% test coverage. — [arXiv 1705.08500 abstract](https://arxiv.org/abs/1705.08500)
- Geifman, Uziel & El-Yaniv (ICLR 2019) define the empirical AURC as AURC(κ,f|V_n) = (1/n) Σ_{θ∈Θ} r̂(f, g_θ|V_n), where Θ is the set of confidence values κ in the evaluation set and g_θ = 1[κ(x) > θ]. The AURC of an optimal ("in hindsight") confidence function is ≈ r̂ + (1−r̂) ln(1−r̂), where r̂ is the classifier's error rate. E-AURC = AURC − AURC*: it is unitless, lies in [0, 1], equals 0 for a perfect ranking, and is meant to support "meaningful comparisons across problems". — [arXiv 1805.08206v4](https://arxiv.org/html/1805.08206v4)
- Traub et al. (NeurIPS 2024) give these formal definitions:
  - Selective risk(τ) = Σ ℓ·1[g≥τ] / Σ 1[g≥τ], computed over accepted predictions only.
  - Coverage = P(g(x) ≥ τ).
  - Generalized risk(τ) = (1/N) Σ ℓ·1[g≥τ], i.e. errors that were accepted, divided by all N.
  - AUGRC = ∫ P(Y_f=1, g≥τ) dP(g≥τ). It is bounded in [0, 1/2], and AUGRC = (1−AUROC_f)·acc·(1−acc) + ½(1−acc)².
  — [arXiv 2407.01032v2](https://arxiv.org/html/2407.01032v2)
- Traub et al. argue that AURC "over-weights high-confidence failures" because selective risk ignores rejected cases. As a result, AURC can improve when failure-AUROC and accuracy stay the same or get worse, which breaks monotonicity. They also say E-AURC "is still sensitive to the overall classification performance". Switching from AURC to AUGRC changed the top-3 ranking of confidence-scoring functions on 5 of 6 datasets. — [arXiv 2407.01032v2](https://arxiv.org/html/2407.01032v2); [NeurIPS 2024 abstract](https://proceedings.neurips.cc/paper_files/paper/2024/hash/047c84ec50bd8ea29349b996fc64af4b-Abstract.html)
- Traub et al. keep selective risk at a fixed coverage as the right way to communicate risk in a specific application, and recommend AUGRC for benchmarking. Their protocol computes metrics on 500 bootstrap resamples of the test set, ranks methods with "rank-then-aggregate", averages over 5 training seeds, and compares pairs with one-sided Wilcoxon signed-rank tests with Holm correction. — [arXiv 2407.01032v2](https://arxiv.org/html/2407.01032v2)
- Hendrickx et al. (reject-option survey) group evaluation into three families:
  - performance at a fixed rejection rate (prediction quality, rejection quality, combined quality);
  - the overall performance/rejection trade-off (accuracy-reject curves, with rejection rate on x and accuracy on y);
  - a cost function with constant costs for correct predictions, errors and rejections.
  — [arXiv 2107.11277v3](https://arxiv.org/html/2107.11277v3)
- Chow's rule, as the survey describes it: the optimal threshold τ minimizes expected error plus t × rejection rate, where t is the cost of a rejection. The survey says Chow's rule "is not suitable" when the posteriors are estimated rather than known, and that τ should then be learned with a cost-based approach. (The fetch summary gave only this paraphrase of the survey's Eq. 7, not the equation itself; Chow 1970 is the original.) — [arXiv 2107.11277v3](https://arxiv.org/html/2107.11277v3)
- Learn-then-Test (Angelopoulos, Bates, Candès, Jordan, Lei) treats risk control as a multiple-testing problem and covers selective classification. It uses fixed-sequence testing on a held-out calibration set to pick a threshold with finite-sample guarantees for bounded risks. The guarantee is marginal and assumes the calibration and test data are exchangeable. If the calibration set does not reflect the test set's group structure, one global threshold can be miscalibrated for some groups. (This description came from a search summary, not the full paper.) — [arXiv 2110.01052](https://arxiv.org/pdf/2110.01052v4)

### Inferences
- **Size of the numbers here.** With error rate r̂ ≈ 0.07, AURC* ≈ 0.07 + 0.93·ln(0.93) ≈ 0.0025. With r̂ = 0.10 it is ≈ 0.0052. AURC values will therefore be in the thousandths, and differences between variants will be smaller than bootstrap noise on 110-256 photos. Failure-AUROC and AUGRC are easier to interpret, because AUGRC splits cleanly into ranking quality (AUROC_f) and accuracy.
- **What to report.** In order:
  1. The full RC curve with a site-clustered bootstrap band.
  2. Failure-AUROC (does low confidence pick out errors?).
  3. AUGRC.
  4. Selective risk and realized coverage at one or two pre-registered working points, e.g. coverage 0.90, or the threshold that hit 99% precision on dev.
  
  Pre-register these before looking at the held-out results.
- **Clustered CIs.** Resample gage groups with replacement, not photos. Keep every photo of a sampled site, recompute the whole RC curve and the metrics, and repeat (Traub et al. used 500 resamples; 2,000 is cheap here). Photos from one camera share viewpoint, lighting and label conventions, so a photo-level bootstrap will make the CIs too narrow. I found no paper specific to clustered bootstrap CIs for RC curves. This is the standard cluster-bootstrap argument applied here.
- **Leakage at a "fixed coverage".** Reporting "selective risk at 90% coverage" on the test set sets the threshold at the test set's own 10th-percentile confidence, so it uses the test set's score distribution. That is mild, but for an operational claim it is better to fix the threshold value in advance (from dev out-of-fold predictions, grouped by site) and report the coverage and risk it produces on each held-out set. A drop in realized coverage on a held-out set is itself a finding (confidence shift across sites or seasons).
- **Fixing the threshold without leakage.** Fit the logistic probe in grouped K-fold on dev, collect out-of-fold probabilities for all ~1,350 dev photos, and choose τ on those, either for a target precision or by a Chow-style cost (cost of a review t vs cost of a wrong ice flag). Then refit on all of dev, freeze τ, and apply it once to each held-out set. SGR and Learn-then-Test give finite-sample guarantees, but they assume exchangeability. Photos from 180 sites are not exchangeable at the photo level, so any "guarantee" holds only roughly unless calibration is done at the site level.

### Gaps
- I did not reach the full text of Geifman & El-Yaniv 2017, so the exact SGR algorithm (binary search over thresholds with a Clopper-Pearson-style bound at level δ) is from memory and is not quoted here. Check it in the paper before describing it in the write-up.
- I found no source that explicitly treats risk-coverage CIs under clustered or grouped data.
- I did not retrieve Chow (1970) itself.

## 2. Does abstention mean anything when the reference labels are noisy? (label noise, ambiguity, learning to defer)

### Takeaway
The literature separates **ambiguity rejection** (the label is not determined by the input) from **novelty rejection** (the input is unlike the training data). Label errors are named as one source of ambiguity. Against noisy test labels, selective risk mixes two effects: removing the model's real mistakes and removing photos whose reference label is wrong. Abstention is only interpretable if the results are reported against both the USGS labels and an independent, adjudicated reference, and if the rejected set's composition is reported. Test-label noise of a few percent is enough to reorder models (Northcutt et al.).

### Cited Findings
- Hendrickx et al. on the two kinds of rejection:
  - Ambiguity rejection "occurs if x falls in a region where the target y is ambiguous". Causes include overlapping classes, a non-deterministic X→Y relation, an unsuitable hypothesis space, and training data "containing too many errors (e.g., incorrectly labeled examples)".
  - Novelty rejection "occurs if x falls in a region where there was little (or no) training data", e.g. drift or out-of-distribution inputs.
  - The survey does not discuss how to evaluate a rejector when the test labels are noisy.
  — [arXiv 2107.11277v3](https://arxiv.org/html/2107.11277v3)
- Northcutt, Athalye & Mueller (NeurIPS 2021 Datasets & Benchmarks) estimate an average of 3.4% label errors across the test sets of 10 benchmark datasets (6% of ImageNet val, 2,916 images). 54% of the candidates flagged by confident learning were confirmed wrong by human review. Overall model rankings were mostly stable after correction, but small changes in the share of mislabeled test examples flip rankings. On CIFAR-10, VGG-11 beats VGG-19 if mislabeled test examples increase by 5%; ResNet-18 vs ResNet-50 on ImageNet behaves similarly. Recommendation: evaluate on corrected test labels, especially for noisy real-world data. — [arXiv 2103.14749](https://arxiv.org/abs/2103.14749); [NeurIPS D&B paper](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/f2217062e9a397a1dca429e7d70bc6ca-Paper-round1.pdf)
- Mozannar & Sontag (ICML 2020) study learning to defer: a classifier plus a rejector that can hand the decision to a downstream expert, learned from samples of the expert's decisions, with a consistent surrogate loss that generalizes cross-entropy. — [PMLR v119](https://proceedings.mlr.press/v119/mozannar20b.html). Secondary sources say they showed the earlier Madras et al. (2018) mixture-of-experts deferral loss is inconsistent. — [ICML 2020 slides](https://ICML.cc/media/icml-2020/Slides/6448.pdf)
- *Regretful Decisions under Label Noise* (arXiv 2504.09330) uses an ambiguity measure to drive selective classification when training labels are noisy. It reports selective error and "selective regret" against clean test labels. In one setting with 20% label noise, abstaining on 40% of inputs by ambiguity lowered selective error by about 6.6% compared with the standard approach. (Numbers are from a search summary; full text not verified.) — [arXiv 2504.09330](https://arxiv.org/pdf/2504.09330)
- The Deep Abstaining Classifier (Thulasidasan et al., arXiv 1905.10964) trains with an abstain class so that confusing or noisy training samples are absorbed by it and can then be filtered out. — [arXiv 1905.10964](https://pdf.arxiv.org/pdf/1905.10964)
- USGS's own ice-period records are partly subjective. When three hydrographers independently compiled ice-affected records, the subjective techniques were less consistent between hydrographers at two of three Iowa sites. — [Walker 1991, USGS](https://www.usgs.gov/publications/accuracy-selected-techniques-estimating-ice-affected-streamflow); [OFR 90-554](https://pubs.usgs.gov/publication/ofr90554)

### Inferences
- **Two scorings.** Selective risk vs USGS labels can fall for two reasons: (a) the model abstains on photos it would have got wrong, or (b) it abstains on photos whose USGS label is wrong or doesn't apply. Both reasons are operationally useful, because both are photos a human should look at. They differ scientifically, though: (a) is "the model knows when it is wrong" and (b) is "the model knows when the reference is unreliable". Score each RC curve twice: vs USGS labels, and vs an adjudicated label on a pre-chosen subset.
- **The project's main confound.** AI-reviewer verdicts exist only for error photos. You therefore can't tell whether low-confidence *correct* photos are also mostly P/U. To test "abstention mostly removes disputed/partial/unusable photos", you need P/U/I/O verdicts on a sample of correct photos too, ideally all held-out photos or a random sample stratified by confidence. The reviewer must be blind to the model's confidence and to the USGS label. Otherwise the enrichment statistic is biased by construction.
- **The AI reviewer's role.** The I/O/P/U reviewer is a single, non-expert annotator whose correlation with DINOv2 features is unknown. Report its verdicts as "a second opinion", not as ground truth, and get a human check of a random subset (Cohen's κ). If the reviewer and the probe share failure modes (both rely on visible surface texture), agreement between them could overstate how much the probe "knows ambiguity".
- **Which kind of rejection applies here.** Ambiguity rejection (partial ice, glare, snow-covered banks) and novelty rejection (a new camera viewpoint, night IR, a lens covered in ice) both apply. A softmax/logit-margin score from a linear probe mainly captures ambiguity near the boundary. Novelty would need a feature-space distance (e.g. kNN or Mahalanobis distance to dev features). Reporting both scores is a cheap, defensible extension.
- **Learning to defer** is the operational frame: the expert (USGS hydrographer) is costly, and the question is which photos to send. With no expert decisions recorded per photo, a full learn-to-defer model can't be trained. A cost-based Chow threshold is the practical stand-in.

### Gaps
- I found no paper that directly evaluates selective classification on test labels known to be noisy and reports how much of the risk reduction comes from removing label errors. 2504.09330 comes closest, but it uses clean test labels.
- I did not retrieve the Madras et al. 2018 primary text.

## 3. Partial ice and ordinal classes: how hydrology, remote sensing and USGS define it; ordinal vs 3-class vs label distributions

### Takeaway
River-ice terminology has well-defined partial states (border/shore ice that doesn't span the channel, frazil, floes and slush, consolidated or sheet ice), and the concentration convention is in tenths (from sea-ice practice). USGS's "Ice" code, however, flags a discharge *value* affected by ice at the measurement site. It is not a visual coverage category, so a photo label derived from it is a proxy. The closest camera-based work, RIce-Net on USGS cameras, uses a binary ice classifier followed by segmentation of ice fraction. That suggests coverage fraction (ordinal or continuous), not a third "partial" class, is the natural way to model partial ice.

### Cited Findings
- USGS instantaneous/daily value status code "Ice": "Value is affected by ice at the measurement site". — [USGS help: IV and DV status codes](https://help.waterdata.usgs.gov/codes-and-parameters/instantaneous-and-daily-value-status-codes)
- USGS daily-value qualifiers: "e" means the value was edited or estimated by USGS personnel and is write-protected; "E" means it was computed from estimated unit values. — [USGS help: dv_rmk_cd](https://help.waterdata.usgs.gov/codes-and-parameters/daily-value-qualification-code-dv_rmk_cd)
- An older USGS Ohio page lists remark "A" = "Value is affected by ice at the measurement site", alongside "e" estimated, so the code has changed over time. — [USGS Ohio WSC (archived 2008)](https://webarchive.library.unt.edu/eot2008/20081108032616/http:/oh.water.usgs.gov/education_flags_and_remarks.htm)
- A USGS web-flag blog describes an ice-affected web flag used when data are not being transmitted accurately because of ice. — [USGS waterdata blog: webflags](https://waterdata.usgs.gov/blog/webflags)
- USGS has evaluated 17 methods for estimating ice-affected flow (3 Iowa stations, winter 1987-88). Subjective methods (discharge ratio; hydrographic-and-climatic comparison) were about as accurate as the best analytical method. — [USGS OFR 90-554](https://www.usgs.gov/publications/evaluation-selected-methods-determining-streamflow-during-periods-ice-effect)
- Terminology:
  - Border ice is an ice sheet in a long strip attached to the bank, also called shore ice. — [NOAA/NWS glossary](https://forecast.weather.gov/glossary.php?word=ICE)
  - Border ice does not span the whole river width. — [Lake Superior Streams](https://www.lakesuperiorstreams.org/understanding/iceterms.html)
  - Frazil is fine spicules, plates or discs of ice suspended in supercooled, turbulent water. — [NOAA/NWS glossary](https://forecast.weather.gov/glossary.php?word=ICE)
  - Sheet ice is a smooth continuous cover formed when floes are arrested in one layer. — [CRREL River Ice Guide](https://dee.nebraska.gov/sites/default/files/floodplain/IceJam/CRREL_River_Ice_Guide.pdf)
- Ice concentration in tenths (10/10 = no visible water) is the Canadian/WMO convention, but its definitions are marine. I found no river-specific coverage-percent standard. — [ECCC ice glossary](https://www.canada.ca/en/environment-climate-change/services/ice-forecasts-observations/latest-conditions/glossary.html)
- RIce-Net (Ayyad, Temimi, Abdelkader, Henein, 2025, *Environmental Modelling & Software*, DOI 10.1016/j.envsoft.2025.106454):
  - It uses the USGS nationwide ground-camera network (NIMS/HIVIS).
  - A classifier flags ice-affected images, then segmentation estimates ice coverage fraction over the river surface, and these produce a near-real-time ice flag.
  - It was trained on 2023 images and tested on 2024 images at Milwaukee River near Cedarburg, WI.
  - The data and weights are on HydroShare.
  - The pages I could reach did not give the labeling rule, the coverage threshold, or the metrics.
  — [HydroShare resource](https://hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/); [USGS pubs record](https://pubs.usgs.gov/publication/70265885) (403 when fetched)
- IceMaskNet (aerial/UAV imagery, Dauphin River, Manitoba) segments six river-ice classes: broken ice, frazil slush, ice cover, open water, border ice, frazil pan. It reports 95% detection and 91% classification accuracy. (Search summary; the primary text was not opened.) — [Cold Reg. Sci. Technol. via X-MOL](https://www.x-mol.com/paper/1401310883684532224)
- Learning from disagreement: Uma et al. (JAIR 2021) compare training on aggregated vs soft (annotator-distribution) labels across NLP and CV datasets.
  - Relative performance of methods "is critically affected by the chosen form of evaluation" (hard vs soft), and there is a strong dataset effect.
  - Training on soft labels helps when there are many high-quality judgments per item.
  - Otherwise, combining gold and soft labels generally did best in hard evaluation.
  — [JAIR 72:1385-1470](https://jair.org/index.php/jair/article/view/12752)
- Peterson et al. (ICCV 2019) built CIFAR-10H, a full human label distribution for every CIFAR-10 test image. Standard classifiers do not reproduce human-like uncertainty, and training on human label distributions improved generalization to increasingly out-of-distribution test sets and robustness to adversarial attacks. — [arXiv 1908.07086](https://arxiv.org/pdf/1908.07086)

### Inferences
- **Why not a third "partial" class.** A P class assigned only to former error photos is too small, and it is selected on the outcome, so it can't be trained or evaluated as a third class without leakage. A defensible design needs P (or a coverage rating such as 0 / <1/3 / 1/3-2/3 / >2/3 / full, i.e. coarse tenths) assigned blind to *all* dev photos, or to a random subset, by a fixed written rubric based on the glossary terms above.
- **Ordinal vs nominal.** Open < border/partial < full cover is naturally ordered. With a linear probe, the simplest ordinal option is two cumulative logistic heads (P(≥partial), P(full)) or a single regression on coverage fraction. A 3-way softmax ignores the ordering. With ~1,350 photos and a small P set, ordinal or continuous targets use the data better. I found no comparison of ordinal vs 3-class specific to river ice.
- **A partial class may not improve the USGS-scored metric.** The USGS label is about *flow being ice-affected at the control*, not visible coverage. Shore ice in view can coexist with an unaffected record, and an ice-affected control can sit out of frame. A partial class may improve agreement with a visual reference while *not* improving agreement with USGS. That is the label-ceiling problem again.
- **Soft labels.** Label-distribution learning (soft targets) would need several independent annotations per photo (CIFAR-10H used about 50 per image). With one AI reviewer plus USGS, the most that is defensible is a 2-annotator soft label, or treating "USGS ≠ reviewer" as an ambiguity flag.

### Gaps
- I couldn't access RIce-Net's full paper: its labeling rule, its coverage-fraction threshold for "ice", and its metrics are unknown.
- I found no USGS document that defines photo-level visual ice categories or a coverage percentage used to set the "Ice" code. The USGS Techniques & Methods chapters on computing ice-affected records were not retrieved.
- I found no study comparing ordinal regression vs a 3-class model vs soft labels for river ice.

## 4. Does abstaining on low-confidence photos mostly remove the disputed, partial and unusable ones? Does confidence track ambiguity for linear probes on foundation features?

### Takeaway
Evidence that softmax confidence tracks human ambiguity is mixed. Models trained on hard labels underestimate human uncertainty, and training on soft labels makes model entropy track annotator entropy more closely. I found no study specific to linear probes on DINOv2-type features. Whether abstention removes the disputed photos in this project must be measured directly, and that requires verdicts on non-error photos.

### Cited Findings
- Peterson et al.: classifiers trained on hard labels do not capture human-like uncertainty, and training on CIFAR-10H distributions closes much of that gap. — [arXiv 1908.07086](https://arxiv.org/pdf/1908.07086)
- Singh et al. (arXiv 2511.14117, Nov 2025, preprint) report that soft-label training matched or beat hard-label accuracy on ChaosNLI, POPQUORN and CIFAR-10H. It cut KL divergence to the annotator distribution by 32% on average and made the per-sample entropy correlation with annotator entropy 61% stronger. — [arXiv 2511.14117](https://arxiv.org/pdf/2511.14117) (from the abstract and snippet, not verified in full)
- Tao et al. (arXiv 2603.22879, preprint) report that temperature scaling underestimates annotator uncertainty, with miscalibration growing as annotation entropy rises. Their ambiguity-aware calibrators cut true-label ECE by 55-87% vs temperature scaling on CIFAR-10H and ChaosNLI. — [arXiv 2603.22879](https://arxiv.org/pdf/2603.22879) (abstract and snippet only)
- arXiv 2506.15850 (preprint) reports a persistent gap between model and human uncertainty on three vision benchmarks, and finds that adding human soft labels improved calibration without hurting accuracy. — [arXiv 2506.15850](https://arxiv.org/pdf/2506.15850v2) (snippet only)
- arXiv 2609.34506, *Does Model Uncertainty Track Human Ambiguity? Evidence from Multi-Annotator Vision Benchmarks*, compares normalized vote entropy with max-softmax probability and predictive entropy. The snippet did not show its results. — [arXiv 2609.34506](https://arxiv.org/pdf/2609.34506) (not verified; recent preprint)
- Hendrickx et al. note that probability-threshold (Chow-type) rejection assumes calibrated posteriors, and that with estimated posteriors the threshold should be learned. — [arXiv 2107.11277v3](https://arxiv.org/html/2107.11277v3)

### Inferences
- **Why a linear probe might still work.** A logistic probe on frozen features is a calibrated-ish linear model; logistic regression is often reasonably calibrated in-distribution. Its margin should be low for photos whose features sit between the ice and open clusters, which is plausibly where partial/shore-ice photos fall. That argues for confidence correlating with partial ice. It does not argue for confidence correlating with *USGS label errors on visually clear photos* (e.g. a clearly open-water photo labelled "Ice" because the control is affected downstream). Those photos would be confidently "wrong" and will not be removed by abstention. Expect abstention to capture P photos better than disputed I/O photos.
- **A pre-registered test.**
  1. Have the blind reviewer label a stratified random sample of held-out photos across confidence deciles (e.g. 20 per decile across the three held-out sets). This needs a new review of non-error photos.
  2. Compute the share of P+U photos in the bottom-k% confidence vs the rest. Use a site-clustered bootstrap or a permutation test that keeps the site structure.
  3. Also report AUROC of confidence for predicting {P, U, disputed} vs {clear I, clear O}.
  
  Fix the decision rule before running.
- **Small numbers.** With about 15-25 errors per held-out set and 60% of them on P/U/disputed photos, the number of "ambiguous errors" per set is about 9-15. Comparing abstention enrichment across the three sets will have very wide CIs. Pooling the three held-out sets with site-clustered resampling is more informative than reporting each set alone.

### Gaps
- I found no paper on whether linear-probe confidence on self-supervised ViT features (DINOv2) tracks annotator disagreement.
- The 2025-2026 preprints above were not read in full, so their numbers should be treated as provisional.

## 5. Operational framing: "flag for review" for USGS hydrographers and how to value it

### Takeaway
USGS already marks ice-affected discharge values (the "Ice" code) and often estimates them ("e"), using partly subjective methods that vary between hydrographers. A camera-based "ice / open / needs review" flag is a triage aid, and RIce-Net shows USGS-adjacent interest in camera-based automated ice flags. The defensible operational metrics are coverage at a target precision (e.g. "the share of photos auto-labelled at ≥99% precision"), review workload (the share flagged), and missed-ice rate among auto-labelled photos. All must be fixed in advance and shown with clustered CIs and small-sample bounds.

### Cited Findings
- USGS "Ice" status code (value affected by ice) and "e" (estimated or edited by USGS personnel) exist on published data. — [USGS status codes](https://help.waterdata.usgs.gov/codes-and-parameters/instantaneous-and-daily-value-status-codes); [dv_rmk_cd](https://help.waterdata.usgs.gov/codes-and-parameters/daily-value-qualification-code-dv_rmk_cd)
- Ice-affected flow is estimated by subjective and analytical methods, and the subjective ones vary between hydrographers. — [Walker 1991, USGS](https://pubs.usgs.gov/publication/70016656); [USGS summary](https://www.usgs.gov/publications/accuracy-selected-techniques-estimating-ice-affected-streamflow)
- Model-based estimation of ice-affected flow from stage and air temperature (extended Kalman filter) matched published values closely at two test stations. This is evidence that USGS has explored automating parts of the ice workflow. — [USGS](https://www.usgs.gov/publications/estimating-ice-affected-streamflow-extended-kalman-filtering)
- RIce-Net uses USGS cameras to produce a near-real-time ice flag via classification plus ice-fraction segmentation. — [HydroShare](https://hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/)
- Traub et al.: fixed working points (selective risk at a given coverage) are appropriate for communicating risk in a specific application. — [arXiv 2407.01032v2](https://arxiv.org/html/2407.01032v2)
- The reject-option survey's cost-based evaluation (constant costs for errors and rejections) matches the operational trade-off: the cost of a hydrographer's review vs the cost of an undetected ice-affected record. — [arXiv 2107.11277v3](https://arxiv.org/html/2107.11277v3)

### Inferences
- **What "99% precision" can show on these sets.**
  - With 0 errors among n auto-labelled photos, the one-sided 95% upper bound on the error rate is about 3/n (the "rule of three"). On ~200 accepted photos that is ~1.5%, so even a perfect run cannot demonstrate ≤1% error.
  - Pooling the three held-out sets (~575 photos) gets the bound to ~0.5% only if there are zero errors.
  - Claim "coverage at the dev-chosen 99%-precision threshold" and report the realized held-out precision with an exact (Clopper-Pearson) and a cluster-bootstrap interval. Don't claim "achieves 99% precision".
  - The rule of three and Clopper-Pearson are standard statistics, not sourced in this session.
- **Value framing.** Report workload saved: the share of photos a hydrographer would not need to look at, at fixed precision. Report class-specific risk among auto-labelled photos, especially missed ice (auto-"open" photos that were ice), which is the costly direction for discharge records.
- **The fairest claim.** If abstention removes mainly P/U/disputed photos, the fair claim is "the model's uncertainty points reviewers to the photos where even the reference is uncertain". That claim is useful and honest. It is *not* "accuracy improved to X%", because accuracy on accepted photos versus a noisy reference will rise partly by excluding hard cases. Always pair selective accuracy with coverage, and with full-coverage accuracy as the baseline.
- **Three outputs are better than a hidden reject.** For a flagging tool, "ice / open / review", with "review" covering both low confidence and novelty (far from dev features), is more defensible than either a hidden reject or a forced partial class. A partial-ice class can be added later as a reviewer-side label, not a model output, until blind P labels exist for training.

### Gaps
- I found no USGS document describing how hydrographers currently use camera images in ice-record review, how much time it takes, or which precision level they would accept. I found no stated user requirement such as "99% precision".
- RIce-Net's operational metrics, and whether USGS uses it, are unknown from the pages I could reach.
