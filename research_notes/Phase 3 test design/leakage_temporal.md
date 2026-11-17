# Leakage demonstration (random vs site-grouped CV) and temporal validation for a river-webcam ice classifier

Context: river-webcam photos, ice vs open water, about 180 site groups, 3 winters (2023-24, 2024-25, 2025-26). The model is a frozen DINOv2 embedding plus logistic regression. Two experiments: (A) a leakage demo comparing random image-level CV with site-grouped CV, and (B) a temporal check that trains on earlier winters and tests on a later one.

Labels used below: **[Evidence]** means a finding reported by a cited source. **[Recommendation]** means my design advice drawn from those findings (inference). Every evidence line has a URL.

## Q1. What the key papers recommend and report, and how large the inflation typically is

### Takeaway
Every source agrees that random CV on structured data overstates performance on new units (sites, locations, times). The size of the overstatement ranges from modest to dramatic: about 6 to 12 accuracy points for unseen road cameras, roughly double the error for unseen camera-trap locations, and a fall from R2 0.53 to 0.14 for biomass maps. The size depends on how much the model can "recognise the place" rather than learn the target. A dissenting view (Wadoux et al. 2021) argues spatial CV is not a valid estimator of map accuracy. That critique targets map-accuracy estimation from clustered samples, not the "generalise to a new camera" question this project asks.

### Cited Findings
**Roberts et al. 2017, Ecography 40:913-929 (doi 10.1111/ecog.02881)**
- [Evidence] The paper reviews four blocking scenarios: spatial, hierarchical groups, phylogenetic, and predictor-space blocking. It finds that random CV "yield[s] error estimates that are too low," even with models meant to correct for dependence. It also finds that block CV gives estimates "closer to true values," not just larger ones. — [Roberts et al. 2017 PDF (Dormann lab copy)](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)
- [Evidence] The authors recommend block CV "wherever dependence structures exist," even when model residuals show no correlation, and say it is nearly always more appropriate than random CV "if the goal is predicting to new data." — [Roberts et al. 2017, abstract](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf); summary at [Ecography blog](https://www.ecography.org/blog/structure-your-data-can-undermine-your-model-validations-problem-and-some-solutions)
- [Evidence] Caveat: blocking can restrict the predictor ranges available for training. That induces extrapolation and can overestimate interpolation error. The authors suggest minimising this by (1) using blocks no larger than necessary, (2) using as much data as possible for training, and (3) representing predictors equally across folds. — [Roberts et al. 2017](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)
- [Evidence] In their simulation, blocks had to be substantially larger than the residual autocorrelation range to give a good error estimate. For buffered leave-one-out, a buffer equal to the distance at which residual autocorrelation reaches zero was enough. — [Roberts et al. 2017](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)
- [Evidence] On the number of folds, the usual 5-10 advice suits random splitting. For blocks, "each block should be its own fold" to maximise training data, at extra compute cost. — [Roberts et al. 2017](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)
- [Evidence] Their hierarchical case study is the closest analogue to "site groups." It compared elk-telemetry 5-fold CV under three schemes: random, where each elk contributes 20% of its fixes to every fold; blocked by individual; and spatially blocked individuals. — [Roberts et al. 2017](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)
- [Evidence] Data and code are on Dryad. — [Dryad doi:10.5061/dryad.737gk](https://datadryad.org/dataset/doi:10.5061/dryad.737gk)

**Ploton et al. 2020, Nature Communications 11:4540 (doi 10.1038/s41467-020-18321-y)**
- [Evidence] The case study used 11.8 million trees in central Africa and a random forest on remote-sensing and environmental predictors. Random 10-fold CV gave R2 = 0.53 (RMSPE 56.5 Mg/ha, 19%). Spatial 44-fold CV gave R2 = 0.14 (RMSPE 77.5 Mg/ha, 26%). — [Ploton et al. 2020, Europe PMC full text](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7486894/fullTextXML)
- [Evidence] Buffered leave-one-out: R2 about 0.50 with a 0 km buffer, about 0.15 with a ~50 km buffer, and "virtually null" beyond 100 km. Under random CV, the residual spatial structure was absorbed into the RF predictions, so residual diagnostics did not reveal the problem. — [Ploton et al. 2020](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7486894/fullTextXML)
- [Evidence] Recommendation: spatially explicit validation "should become the norm for every large-scale mapping study." Use buffered or spatial CV to show how performance decays with distance from the training data. — [Ploton et al. 2020](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7486894/fullTextXML); abstract at [NASA NTRS](https://ntrs.nasa.gov/citations/20210016998)

**Meyer et al. 2018, Environ. Modelling & Software 101:1-9 (doi 10.1016/j.envsoft.2017.12.001), and the CAST package**
- [Evidence] The paper compares random k-fold CV with "target-oriented" leave-location-out (LLO), leave-time-out (LTO) and leave-location-and-time-out (LLTO) CV. Random k-fold R2 was about 0.90 for Antarctic air temperature and 0.92 for soil water content. LLO R2 was about 0.24 and 0.49. Forward feature selection run with LLO-CV raised LLO R2 to about 0.47 and 0.55. — [Univ. Münster CRIS record](https://cris-portal.uni-muenster.de/portal/en/publication/61024062) (secondary summary of the abstract and highlights; I did not read the full text)
- [Evidence] CAST's `ffs()` selects variables by their performance at predicting new spatial units and cites the 2018 paper. — [CAST ffs documentation](https://rdrr.io/cran/CAST/man/ffs.html)

**Meyer et al. 2019, Ecological Modelling 411:108815 (arXiv 1908.07805)**
- [Evidence] Land-cover RF with all variables: random CV gave Kappa above 0.99 and accuracy above 0.99. Spatial CV over 20 blocks gave Kappa 0.55 (by fold) / 0.61 (global) and accuracy 0.71 / 0.68. With variables chosen by spatial forward selection, spatial CV accuracy was 0.71 / 0.70. With variables chosen by random-CV selection, spatial CV accuracy fell to 0.43 / 0.41, so selection under the wrong CV made things worse. — [Meyer et al. 2019, ar5iv](https://ar5iv.labs.arxiv.org/html/1908.07805)
- [Evidence] LAI regression: random CV R2 0.87 vs leave-one-cluster-out global R2 0.58. Folds kept each training polygon in a single block, and LAI used 11 spatial clusters. Geolocation-like predictors such as latitude and longitude drove the overfitting. — [Meyer et al. 2019](https://ar5iv.labs.arxiv.org/html/1908.07805); [arXiv abstract](https://arxiv.org/abs/1908.07805v1)

**Kapoor & Narayanan 2023, Patterns 4:100804 (arXiv 2207.07048)**
- [Evidence] Their leakage taxonomy has eight types. L1.1 no test set; L1.2 pre-processing on train and test; L1.3 feature selection on train and test; L1.4 duplicates in datasets; L2 illegitimate features; L3.1 temporal leakage; L3.2 non-independence between train and test samples; L3.3 sampling bias in the test distribution. — [Kapoor & Narayanan, ar5iv](https://ar5iv.labs.arxiv.org/html/2207.07048)
- [Evidence] L3.2: dependence between train and test counts as leakage unless the scientific claim concerns a population with the same dependence structure. The worst case is the same units (people) in both sets, and block CV is one fix. L3.1: for predicting the future, "the test set should not contain any data from a date before the training set." — [Kapoor & Narayanan, ar5iv](https://ar5iv.labs.arxiv.org/html/2207.07048)
- [Evidence] Leakage was found in at least 294 papers across 17 fields. In the civil-war case study, correcting leakage removed the complex models' advantage over logistic regression. In one paper, the AUC gap dropped "from 0.14 to 0.01." They propose "model info sheets" that argue for L1, L2 and L3 separately. — [Kapoor & Narayanan, ar5iv](https://ar5iv.labs.arxiv.org/html/2207.07048); [PMC version](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)

**Beery, Van Horn & Perona 2018, ECCV ("Recognition in Terra Incognita")**
- [Evidence] Design: 20 camera-trap locations in the American Southwest. 10 are "cis" locations, seen in training; 9 are "trans" test locations and 1 is trans validation, all unseen. Cis test images came from odd days and training from even days, to avoid seasonal confounds while keeping locations shared. Train and validation did not share image sequences (bursts). — [Beery et al. 2018, ar5iv](https://ar5iv.labs.arxiv.org/html/1807.04975)
- [Evidence] Full-image classification top-1 error was 19.06% at cis locations vs 41.04% at trans locations, a 115% relative increase. On bounding-box crops it was 8.14% vs 19.56%. Detection mAP was 77.1 vs 70.2. Giving each location more images improved trans accuracy only modestly (80.6% to 83.4%). — [Beery et al. 2018, ar5iv](https://ar5iv.labs.arxiv.org/html/1807.04975); [ECCV open access](https://openaccess.thecvf.com/content_ECCV_2018/html/Beery_Recognition_in_Terra_ECCV_2018_paper.html)

**Valavi et al. 2019, Methods Ecol. Evol. 10:225-232 (blockCV)**
- [Evidence] blockCV makes folds that are separated "spatially, environmentally, by nearest-neighbour distance matching, or by user-defined groups." Functions: `cv_spatial`, `cv_cluster`, `cv_group`, `cv_buffer`, `cv_nndm`, `cv_knndm`. Block-size selection is covered in tutorial 2. — [blockCV CRAN vignette](https://cran.r-project.org/web/packages/blockCV/vignettes/tutorial_1.html)
- Gap note: I could not fetch the full paper (403), so details of the autocorrelation-range block sizing and class-balanced fold iteration are unverified here.

**Counterpoint: Wadoux et al. 2021, Ecological Modelling 457**
- [Evidence] The authors argue spatial CV lacks a theoretical basis for estimating *map accuracy*. They favour probability sampling with design-based inference, and in their biomass experiment standard CV had smaller bias than spatial CV. — [WUR record](https://research.wur.nl/en/publications/spatial-cross-validation-is-not-the-right-way-to-evaluate-map-acc/); [author PDF](https://alexandrewadoux.github.io/assets/pdf/Wadoux_et_al_2021.pdf)

**A close applied precedent: road-surface classification from traffic cameras (arXiv 2510.06440)**
- [Evidence] Folds were split by site, so test cameras were unseen, with nested CV of 6 outer and 5 inner folds. A "shuffle" split with every site in every fold gave validation accuracy of 80.8% (CNN) and 86.8% (CNN plus weather RF). The site-specific split gave 69.1% and 80.7%, gaps of about 12 and 6 points. Removing half the sites cut site-held-out accuracy by 3.2 points but shuffle accuracy by only 0.1 points. — [arXiv 2510.06440v2](https://arxiv.org/html/2510.06440v2)

### Inferences
- [Recommendation] Typical inflation is roughly 5-15 accuracy points, or a doubling of error, for image classifiers moving to unseen cameras (Beery; road cameras). Spatial-mapping regressions show much larger R2 collapses (Ploton; Meyer). For a frozen DINOv2 + logistic regression on ice vs water, I'd expect a gap at the smaller end. The model has few free parameters, and ice vs open water is a visually strong signal. A small gap is still a valid, reportable result.
- [Recommendation] In Kapoor's terms, the random image split here is L3.2 (non-independence: the same site in train and test), with an L1.4 flavour (near-duplicate frames from the same camera and day). The temporal experiment guards against L3.1.
- [Recommendation] Wadoux's critique is about estimating accuracy for a fixed mapped region from clustered samples. This project's claim is "works on a river camera it has not seen," so the target population is new sites and site-grouped CV is the right estimator. I'd mention the debate in one sentence to show awareness.

### Gaps
- I did not read the full text of Meyer 2018. Its numbers come from the abstract and highlights via a university record.
- blockCV's block-size algorithm and fold-balancing details were not verified (paywall / 403).
- No source gives a general formula for the expected inflation. It depends on the data.

## Q2. How to design and present a fair leakage demo

### Takeaway
Hold everything fixed except the splitter: same cached embeddings, same logistic-regression pipeline, same hyperparameter grid and inner-CV budget, same metrics, same repeat seeds. Compare random stratified K-fold with site-grouped stratified K-fold. A third "camera-day grouped" condition separates near-duplicate leakage from site leakage. Report the per-repeat gap with an interval that respects site clustering, and show it as a two- or three-bar figure plus a table.

### Cited Findings
- [Evidence] `GroupKFold` guarantees "the same group is not represented in both testing and training sets." `StratifiedGroupKFold` tries to preserve class proportions while keeping groups intact, but its greedy assignment "might produce imbalanced splits." `LeaveOneGroupOut` equals GroupKFold with one fold per group. `train_test_split` cannot handle groups, so use `GroupShuffleSplit`. — [scikit-learn cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Evidence] scikit-learn notes that "the i.i.d. assumption is broken if the underlying generative process yields groups of dependent samples." Its example is patients as groups, where the question is whether a model generalises "to the unseen groups." Tuning on the test data lets test knowledge "leak" into the model. — [scikit-learn cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Evidence] Meyer 2019 found that variables selected under random CV were worse under spatial CV than variables selected under spatial CV (accuracy 0.41-0.43 vs 0.70-0.71). Model-selection decisions made under a leaky CV carry the leak forward. — [Meyer et al. 2019](https://ar5iv.labs.arxiv.org/html/1908.07805)
- [Evidence] Beery et al. split cis train and test by odd and even days, and kept bursts within one split, to avoid trivial near-duplicate matches. — [Beery et al. 2018](https://ar5iv.labs.arxiv.org/html/1807.04975)
- [Evidence] The road-camera study used nested CV with site-grouped outer and inner folds, and balanced folds on class share and other nuisance factors (night, month, image quality). — [arXiv 2510.06440v2](https://arxiv.org/html/2510.06440v2)
- [Evidence] Fold-wise CV errors are correlated, so naive CV confidence intervals are too narrow. Bates, Hastie & Tibshirani propose nested CV to estimate the variance, and report roughly correct coverage where standard intervals fail. — [Bates et al., arXiv 2104.00673](https://arxiv.org/abs/2104.00673)
- [Evidence] Roberts et al. recommend each block as its own fold where affordable. — [Roberts et al. 2017](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)

### Inferences (design: all [Recommendation])
**Setup (laptop-friendly)**
1. Compute DINOv2 embeddings once and cache them as a `.npy` file with an index table (image_id, site_id, camera_id if different, datetime, winter, label). Every condition reads the same matrix, so each CV run is seconds to minutes of LogisticRegression on CPU.
2. Pipeline = `StandardScaler` (optional) + `LogisticRegression(class_weight="balanced")`. Fit the scaler inside each training fold via `Pipeline`, which avoids Kapoor L1.2.
3. Hyperparameters: the same grid for every condition (for example C over 7 log-spaced values, 1e-3 to 1e3) and the same inner-fold count (3 or 5). **The inner splitter matches the outer splitter**: random inside random, grouped inside grouped. That is the realistic comparison, "what a naive pipeline would report" vs "what an honest pipeline would report." As a sensitivity check, also run grouped-outer with random-inner tuning to show that leaky tuning alone matters, in the spirit of Meyer 2019's selection finding.

**Conditions (same images, same model)**
- C1 Random: `StratifiedKFold(n_splits=5, shuffle=True, random_state=s)` on images.
- C2 Camera-day grouped: groups = site_id + date. This removes same-camera, same-day near-duplicates but lets the model see the site on other days. It isolates near-duplicate leakage (L1.4-like).
- C3 Site grouped: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)` with groups = site_id. This is the honest estimate for unseen rivers.
- Optional C4: LeaveOneGroupOut over sites (about 180 fits; still cheap with cached embeddings). It follows Roberts' "each block its own fold" and gives per-site scores for free.
- Expected ordering: C1 >= C2 >= C3. C1 minus C2 is the near-duplicate leak; C2 minus C3 is the site-familiarity leak.

**Repeats and uncertainty**
- 5 to 10 repeat seeds for each condition. In each repeat, pool the out-of-fold predictions and compute the metric. The gap is computed per seed (C1 minus C3), which gives a paired comparison.
- Report the mean gap, and an interval from a **site-level cluster bootstrap**: resample sites with replacement, recompute both conditions' pooled metrics from their out-of-fold predictions, take the 2.5/97.5 percentiles. Don't use a t-interval on fold scores, because Bates et al. show naive CV intervals undercover.
- Metrics: balanced accuracy (primary, robust to ice prevalence), AUROC, macro-F1, plus per-site accuracy distributions. Check fold class balance, since StratifiedGroupKFold can still be imbalanced, and log ice prevalence per fold.

**Mechanism diagnostics (cheap, persuasive)**
- 1-nearest-neighbour check: for each random-CV test image, find its cosine nearest neighbour in the training fold. Report the share of neighbours from the same site and from the same site and day, and the accuracy of a 1-NN classifier. If 1-NN does nearly as well as logistic regression under C1 but drops under C3, that shows memorisation by lookup.
- Site-ID probe: a logistic regression that predicts site_id from the embedding. High accuracy shows that DINOv2 features encode camera identity, which is the leak channel. Same idea as Meyer 2019's latitude/longitude predictors.
- Near-duplicate rate: share of image pairs within a site and day whose cosine similarity is above about 0.95.

**Presentation**
- Figure: three bars (Random / Camera-day grouped / Site grouped) of balanced accuracy, with bootstrap-CI error bars and faint dots for each seed. Annotate the gap. A two-bar version (Random vs Site grouped) works for slides.
- Table: condition, splitter, groups, inner tuning, balanced accuracy mean [95% CI], AUROC, macro-F1, mean best C, number of test sites per fold.
- Optional strip or box plot of per-site accuracy under C3 (LOGO) to show which rivers fail.
- One-sentence framing: "Random splits answer 'how well does it recognise more photos from cameras it already knows?'; grouped splits answer 'how well does it work on a new river camera?'" (after Kapoor L3.2 and Beery's cis/trans framing).

### Gaps
- I found no published leakage demo that uses frozen foundation-model embeddings with a linear probe specifically. The expected gap size for that setup is my inference.
- I didn't fetch a source for the Nadeau-Bengio corrected resampled t-test. The cluster bootstrap is my recommendation, supported in spirit by Bates et al.

## Q3. Temporal validation design (train on past winters, test on a later winter)

### Takeaway
Use forward chaining at the winter level: 2023-24 → 2024-25, then 2023-24 + 2024-25 → 2025-26. Cross this with a site split, so drift over time is measured separately for seen sites and unseen sites (Meyer's LTO vs LLTO). Report prevalence per winter, use balanced metrics, and diagnose any drop with per-site deltas and an embedding-shift check before blaming "weather" or "camera changes."

### Cited Findings
- [Evidence] Meyer et al. 2018 define three target-oriented schemes: leave-location-out, leave-time-out, and leave-location-and-time-out. Each matches a different prediction goal. — [Univ. Münster CRIS record](https://cris-portal.uni-muenster.de/portal/en/publication/61024062)
- [Evidence] Kapoor & Narayanan L3.1: when the claim is about predicting the future, no test data may come from before the training period. — [Kapoor & Narayanan, ar5iv](https://ar5iv.labs.arxiv.org/html/2207.07048)
- [Evidence] `TimeSeriesSplit` trains on the first k folds and tests on fold k+1; training sets are supersets of earlier ones. The signature includes a `gap` parameter for leaving a buffer between train and test. `LeaveOneGroupOut` can use "year of collection" as the group. — [scikit-learn cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Evidence] Roberts et al. list "different time periods" among independent validation data, and warn that relationships can change between time periods. — [Roberts et al. 2017](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)
- [Evidence] Beery et al. note that splitting by a single date would confound seasonal changes, which is why they interleaved days for their cis split. That is the opposite design choice from a temporal holdout, and shows the choice must match the question. — [Beery et al. 2018](https://ar5iv.labs.arxiv.org/html/1807.04975)

### Inferences (design: all [Recommendation])
**Splits**
- T1: train 2023-24 → test 2024-25. T2: train 2023-24 + 2024-25 → test 2025-26. Optionally T3: train 2023-24 → test 2025-26 (two-winter horizon), to see whether the drop grows with time gap.
- Never train on a later winter to test an earlier one in the headline result (L3.1). A "leave-one-winter-out" table, including backwards folds, can go in an appendix labelled as a stability check, not a forecast.
- Gap buffer: winters are naturally separated by summer, so no extra `gap` is needed. If you ever split within a winter, leave a buffer of days to avoid adjacent-day near-duplicates.

**What to hold constant: a 2x2 design**
| | Same winter (grouped CV within winter) | Later winter |
|---|---|---|
| Seen sites | (a) within-site, within-winter: leaky baseline | (b) temporal drift only (LTO) |
| Unseen sites | (c) spatial generalisation only (LLO) | (d) spatial + temporal (LLTO), the deployment case |
- Build (b) and (d) by first splitting sites into groups. Train on the past winter(s) using only the train-site group; test the later winter on train sites (b) and held-out sites (d). Repeat over 5 site-group splits with seeds to get CIs.
- Restrict the main comparison to sites present in all relevant winters, so changes in site mix don't masquerade as temporal drift. Report site counts per winter.
- (b) minus (a) is the drift effect at constant sites. (d) minus (c) is the drift effect for new sites. (c) and (d) are the honest numbers.

**Class balance per winter**
- Report n images, n sites, and ice prevalence per winter, plus per-site prevalence. A warmer winter with little ice changes prevalence, and accuracy moves with prevalence even if the classifier is unchanged.
- Use balanced accuracy and AUROC as primary metrics. Also report the confusion matrix per winter. Check whether the decision threshold transfers: compare AUROC (threshold-free) with balanced accuracy at the 0.5 threshold. If AUROC holds but balanced accuracy drops, the problem is calibration or threshold shift, not loss of discrimination.
- Keep `class_weight="balanced"` fixed across winters. Don't re-tune on the test winter.

**Interpreting a drop**
- Per-site deltas: plot each site's accuracy in the later winter against the earlier one. A drop concentrated in a few sites points to camera changes (moved, zoomed, replaced, new resolution). A broad, uniform drop points to winter-wide conditions (snow cover, light, freeze-up types).
- Embedding-shift check: train a logistic regression to tell winter A from winter B embeddings, per site or pooled. AUROC near 0.5 means little visual shift; high AUROC at specific sites flags camera changes. Also compare image-metadata fields (resolution, file size) across winters.
- Error audit: inspect 20-30 misclassified later-winter images by category (night/dark, glare, partial ice, snow on banks with open water, fog, lens obstruction, changed view).
- Label consistency: confirm the labelling rule did not change between winters (for example, a different source of ice labels).
- Wording: describe what the evidence supports ("the drop is concentrated at 6 sites whose framing changed"). Don't make causal claims about weather without the per-site and shift evidence.

### Gaps
- No source here gives a standard rule for how many sites must recur across winters for a valid seen-site temporal test. The "restrict to sites present in all winters" advice is my inference.
- The 2025-26 winter's completeness and label coverage need checking in the project data; this research cannot confirm it.

## Q4. Precedents in camera/webcam environmental monitoring

### Takeaway
Webcam ice and snow studies routinely report a drop when moving to new cameras or winters. Lake-ice segmentation gives about 87% mIoU in-domain vs about 71% across cameras and about 69% across winters. RIce-Net uses a train-2023 / test-2024 temporal split plus a held-out station. A traffic-camera study shows a 6-12 point gap between shuffled and site-held-out splits. I found no PhenoCam classifier with an explicit unseen-site evaluation.

### Cited Findings
- [Evidence] Prabha et al. 2020 (ISPRS Annals V-2-2020, 549): DeepLab v3+ variant for lake ice segmentation from webcams. Abstract: IoU about 71% across cameras and about 69% across winters, and about 60% on crowd-sourced photos. They tested generalisation with "two different winters." — [arXiv 2002.07875](https://arxiv.org/abs/2002.07875); [ISPRS Annals](https://isprs-annals.copernicus.org/articles/V-2-2020/549/2020/); code and data [prs-eth/deeplab-lakeice-webcams](https://github.com/prs-eth/deeplab-lakeice-webcams)
- [Evidence] Tom et al. 2020 (Remote Sensing 12:3555): webcam mIoU about 87% in-domain, with generalisation of about 71% across cameras and 69% across winters. The Photi-LakeIce benchmark has two winters and three cameras. — [DOAJ record](https://doaj.org/article/0bad2400a00e42f3aa70b83780243380); [arXiv 2010.14300](https://arxiv.org/abs/2010.14300v1)
- Conflict note: a DeepAI mirror of the Prabha abstract swaps which figure applies to winters. The arXiv version, used above, is authoritative. Which winter was train and which was test is not stated in the abstracts.
- [Evidence] RIce-Net (Ayyad et al. 2025, Environ. Modelling & Software 190:106454): uses USGS NIMS river cameras, a binary ice classifier, then segmentation. Trained on 2023 images from selected stations and tested on 2024 images, with transferability tested at a station not used in training. Ice flags are reported as well aligned with USGS flags. — [USGS publication page](https://pubs.usgs.gov/publication/70265885); [Stevens research page](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/); data and code [HydroShare](https://hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/)
- [Evidence] Road-surface traffic cameras: shuffle split gave 80.8% / 86.8% vs site-held-out 69.1% / 80.7%; final unseen-camera test accuracy 81.5%. — [arXiv 2510.06440v2](https://arxiv.org/html/2510.06440v2)
- [Evidence] PhenoCam: the `phenocam-snow` package trains snow/no-snow/too-dark classifiers on a single site in its example. A Lund student thesis reports 71.98% cross-site accuracy, but it is unclear whether test sites were fully unseen. — [phenocam-snow on PyPI](https://pypi.org/project/phenocam-snow); [Lund thesis](https://lup.lub.lu.se/student-papers/search/publication/9201327)

### Inferences
- [Recommendation] Cite RIce-Net as the closest precedent for experiment B, since it is the same USGS-style river-camera domain with the same "train one year, test the next" logic. Cite Prabha/Tom for the expected size of the cross-winter drop (in-domain about 87 → cross-winter about 69 mIoU). Note that segmentation mIoU is not directly comparable to binary classification accuracy.
- [Recommendation] Cite Beery et al. and the road-camera study for experiment A, since both directly contrast seen with unseen cameras.

### Gaps
- The exact train/test winter pairing and same-winter baseline numbers for Prabha/Tom need the full PDFs; the abstracts don't give them.
- RIce-Net's reported accuracy numbers, and how much the held-out station's performance differed, were not retrieved.
- No PhenoCam deep-learning study with a clean unseen-site test was found.
