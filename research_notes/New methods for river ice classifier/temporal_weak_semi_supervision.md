# Temporal weak supervision and semi-supervised learning as a new-method contribution for the river-ice webcam classifier

Scope reminder (settled, not re-researched): binary ice vs open water on USGS river webcam photos; ~1,800 labels from field-crew notes at ~250 gages; locked test = 39 unseen gages, balanced accuracy 0.941; frozen DINOv2 embeddings + logistic regression (LR); 8-13% of ice labels contradict the photo; hourly unlabelled frames all winter; daily discharge "ice/estimated" qualifier; a post-hoc sticky 2-state HMM gave a steadier record but no better daily accuracy than a fair threshold; neighbour-day median did not help per-photo accuracy. CPU laptop, optional Colab T4.

Source-verification note for the report writer: items marked "(verified this session)" were seen in search results or fetched pages during this research. Items marked "(ID from prior knowledge)" are canonical, widely cited papers whose arXiv/venue identifiers I did not re-open in this session; they should be spot-checked before final citation.

## Q1. Latent-state weak supervision: jointly training an image head with an HMM over daily states plus annotator-noise channels. Prior work, especially in environmental image time series, and what would be genuinely new

### Takeaway
Every ingredient already exists separately: Dawid-Skene-style annotator confusion learned jointly with a classifier (Raykar et al. 2010), HMM label models for sequences (linked HMMs, Lison et al., CHMM, HMM-Crowd), multi-resolution weak supervision for video (Dugong), and HMMs applied after deep classifiers on PhenoCam and crop time series. I found no paper that trains an image classifier jointly, by EM, with a per-site temporal latent state and noisy witness channels in environmental camera monitoring. No paper I found uses an agency data-quality flag (the USGS discharge "ice" qualifier) as a weak source for imagery. That combination is a defensible application-and-modelling contribution, suitable for a Climate Change AI-style or applied venue. It is not a new ML algorithm, because a reviewer will recognise it as "Raykar/Dawid-Skene + HMM prior + hybrid NN/HMM emissions".

### Cited Findings

**Sequence label models from weak or noisy sources (NLP origin)**
- Linked HMMs (Safranchik, Luo, Bach, AAAI 2020): sequence taggers trained from heuristic rules of unknown accuracy. "Linking rules" vote on whether neighbouring elements share a tag. Rule accuracies are estimated by a linked HMM that is identifiable without labelled data. Reported +7 F1 on average on NER benchmarks vs generative models that assume i.i.d. tags. Peer-reviewed. (verified this session) — [AAAI DOI](https://www.doi.org/10.1609/AAAI.V34I04.6009); [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/6009)
- Lison, Barnes, Hubin, Touileb, ACL 2020, "Named Entity Recognition without Labelled Data: A Weak Supervision Approach": aggregates many labelling functions with an HMM whose emissions model each source's confusion. Peer-reviewed. (arXiv page appeared in search results; content summarised from prior knowledge) — [arXiv 2004.14723](https://ar5iv.labs.arxiv.org/html/2004.14723)
- CHMM / CHMM-ALT (Li, Shetty, Liu, Zhang, Song, ACL-IJCNLP 2021): a "neural HMM". Transition and emission probabilities are computed per token from BERT embeddings instead of being held constant. CHMM-ALT alternates: it fine-tunes an end model on CHMM-inferred labels, then feeds that model's output back as an extra weak source, repeating for several loops. Reported +4.83 average F1 over the strongest baselines on four NER benchmarks. Code: github.com/Yinghao-Li/CHMM-ALT; included in the WRENCH benchmark. (verified this session) — [arXiv 2105.12848](https://arxiv.org/abs/2105.12848); [ACL Anthology](https://aclanthology.org/2021.acl-long.482/)
- HMM-Crowd (Nguyen et al., ACL 2017) models crowd sequence labels with an HMM but uses simpler annotator models that ignore sequential effects on reliability. Simpson & Gurevych's Bayesian sequence combination adds sequential dependencies to the Dawid-Skene confusion matrix, so annotator reliability can depend on the previous label. (verified this session, via the Simpson & Gurevych paper's description) — [arXiv 1811.00780](https://arxiv.org/pdf/1811.00780)
- A PNNL publication, "Labeling sequential data from noisy annotations", describes Dawid-Skene/HMM integration for sequential crowd data using second-order statistics. Venue and date not verified. — [PNNL](https://www.pnnl.gov/publications/labeling-sequential-data-noisy-annotations)
- AggSLC: an iterative method that updates an ML model, worker weights and aggregated sequence labels together. (verified this session; venue not checked) — [arXiv 2109.04470](https://arxiv.org/pdf/2109.04470v2.pdf)

**Weak supervision for video and sensor sequences (closest ML analogue to camera time series)**
- Dugong, "Multi-Resolution Weak Supervision for Sequential Data" (Varma, Sala, Sagawa, Fries, Fu, ... Fatahalian, Priest, Ré; NeurIPS 2019). It models weak sources that label either single elements or whole windows of a sequence (video, sensor data), along with their correlations, and produces probabilistic training labels. Parameters are provably recoverable under mild conditions. Reported +16.0 F1 over traditional supervision and +24.2 F1 over prior weak supervision on video and sensor tasks. Reviewers were mixed on significance. Peer-reviewed. (verified this session) — [NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/93db85ed909c13838ff95ccfa94cebd9-Abstract.html); [arXiv 1910.09505](https://arxiv.org/pdf/1910.09505)
  - Relevance: the field note is an element-level source (one photo or one visit), and the discharge qualifier is a window-level source (a whole day, often extended over a period). This matches Dugong's "multi-resolution" framing exactly.
- FlyingSquid (Fu et al., "Fast and Three-rious", ICML 2020): a closed-form triplet-method label model that handles temporal dependencies in video weak supervision. (ID from prior knowledge) — [arXiv 2002.11955](https://arxiv.org/abs/2002.11955)

**Jointly learning the classifier and the noise model (the "learning from crowds" lineage)**
- Raykar et al., "Learning From Crowds", JMLR 2010: EM that jointly estimates per-annotator confusion matrices and a logistic-regression classifier. This is the direct ancestor of the proposed method. Pre-2018, but foundational. (ID from prior knowledge) — [JMLR](https://www.jmlr.org/papers/v11/raykar10a.html)
- Rodrigues & Pereira, "Deep Learning from Crowds", AAAI 2018: a "crowd layer" that learns annotator confusion end-to-end by backprop instead of EM. (ID from prior knowledge) — [arXiv 1709.01779](https://arxiv.org/abs/1709.01779)
- WeaSEL, "End-to-End Weak Supervision" (Rühling Cachay, Boecking, Dubrawski; NeurIPS 2021). The downstream model is learned directly by maximising agreement with probabilistic labels; those labels come from reparameterising label-model posteriors with a neural encoder that gives per-source attention scores. Encoder and end model are trained jointly. It is reported to be more robust to dependent sources. PyTorch code: github.com/autonlab/weasel. (verified this session) — [arXiv 2107.02233](https://arxiv.org/abs/2107.02233)

**Joint frame classifier + HMM trained by iterative realignment (vision analogue)**
- Weakly supervised action segmentation (Kuehne, Richard, Gall, "Weakly supervised learning of actions from transcripts", CVIU 2017; Richard et al., CVPR 2017). A frame-level classifier gives HMM emissions as scaled likelihoods, Viterbi realignment gives new frame targets, and the classifier is retrained, iterating. This is the closest computer-vision precedent for "train an image head inside an HMM by EM". (ID from prior knowledge) — [arXiv 1610.02237](https://arxiv.org/abs/1610.02237); [arXiv 1703.08132](https://arxiv.org/abs/1703.08132)

**Environmental monitoring with temporal models: what already exists**
- RIce-Net (Ayyad, Temimi, Abdelkader, Henein et al., Environmental Modelling & Software vol. 190, 2025, DOI 10.1016/j.envsoft.2025.106454). Uses USGS ground-based cameras (NIMS/HIVIS): a binary classifier for ice-affected images, then segmentation, ice-fraction calculation and a near-real-time ice flag. Trained on 2023 images and tested on 2024 images from the Milwaukee River near Cedarburg station. One project page reports 94% accuracy, and the ice flags are reported as "well-aligned" with USGS-reported flags. The paper notes that USGS qualifies ice-affected records at a date later than the measurement. The HydroShare page mentions no temporal model or HMM, no use of discharge qualifiers as training labels, and no use of field notes. This is the most important prior work to position against: same camera network, but apparently single-site, manual or segmentation-based labels, and no weak-supervision framing. (verified this session; USGS page returned 403, details from search summary and HydroShare) — [USGS publication](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice); [HydroShare resource](https://hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/)
- Lake-ice webcams: Prabha, Tom, Rothermel, Baltsavias, Leal-Taixé, Schindler (ISPRS Annals 2020) segment lake ice with DeepLab v3+ (and a "Deep-U-Lab" variant) to build ice time series and ice-on/off dates. IoU is ~71% across cameras and ~69% across winters. They release the Photi-LakeIce dataset. The search did not show any temporal model inside training. Tom et al. (Remote Sensing 2020) extend this to MODIS/VIIRS plus webcams. (verified this session) — [arXiv 2002.07875](https://arxiv.org/abs/2002.07875); [ISPRS Annals 2020](https://isprs-annals.copernicus.org/articles/V-2-2020/549/2020/); [Remote Sensing 2020](https://doaj.org/article/0bad2400a00e42f3aa70b83780243380)
- PhenoCam crop phenology (Taylor & Browning 2022): a deep classifier plus an HMM post-processing step. Out-of-sample F1 rose from 0.83-0.85 to 0.86-0.91 after the HMM. Snow-covered field is one class among several. This is post-hoc smoothing, the same family as the user's existing HMM. (verified this session) — [AGRIS record](https://agris.fao.org/search/en/records/65dfcd5f0f3e94b9e5dc62c3)
- PhenoCam snow (Kosmala, Hufkens & Richardson 2018): crowdsourced snow/no-snow labels from 133 cameras, 99.1% agreement with experts, used to train a CNN. Labels are crowd-cleaned, not modelled as noisy, and there is no temporal model. (verified this session via search summary) — [NSF PAR](https://par.nsf.gov/servlets/purl/10104115)
- Multi-year crop mapping (Perantoni, Weikmann, Bruzzone; IGARSS 2024, arXiv 2510.07008): an HMM transition layer on top of a Transformer emission model. Training labels come from existing land-cover products, and the authors point out that temporal correlation of labels across years was previously not modelled. This is the closest remote-sensing analogue of "classifier + HMM"; noise in the labels is motivation, not an explicit annotator channel. (verified this session; arXiv version is a preprint, conference version peer-reviewed) — [arXiv 2510.07008](https://arxiv.org/abs/2510.07008)
- CNN-CRF for tropical crop recognition (La Rosa et al., IBM Research Brazil, CEUR-WS Vol-3052): trained end-to-end with a CRF loss and decoded with Viterbi. Workshop paper. (verified this session) — [CEUR-WS](https://ceur-ws.org/Vol-3052/short14.pdf)
- Torchiana, Rosenbaum, Scott, Souza-Rodrigues (U. Toronto working paper): an HMM whose hidden state is true land use and whose observations are satellite classifications. It corrects misclassification bias in map outputs without ground truth. This is an "HMM as label model over classifier outputs", but it does not train the classifier. Not peer-reviewed. (verified this session) — [Working paper PDF](https://www.economics.utoronto.ca/public/workingPapers/tecipa-672.pdf)
- Time-series label noise with temporal structure: "Learning under Temporal Label Noise" (Nagaraj et al., ICLR 2025) estimates a time-varying noise function and reports that standard noisy-label losses underperform under temporal noise. CTW (IJCAI 2023) uses confident time-warping. Con4m (NeurIPS 2024) enforces label coherence for segmented time series. These are sensor time series, not image sequences. (verified this session) — [arXiv 2402.04398](https://arxiv.org/pdf/2402.04398); [IJCAI 2023](https://ijcai.org/proceedings/2023/450.md); [arXiv 2408.00041](https://pdf.arxiv.org/pdf/2408.00041)
- Discharge-record side: ice-affected streamflow estimation has a long USGS literature, e.g. Melcher & Walker 1990 comparing 17 methods, and Holtschlag & Grewal 1998 using an extended Kalman filter with stage and air temperature. HydroGEM (arXiv 2512.14106, preprint, not peer-reviewed) flags ice-affected periods as places where ML reconstructions diverge from operator corrections. None of these use the ice qualifier as a weak label for imagery. (verified this session via search summary) — [USGS ice-effect methods](https://www.usgs.gov/publications/evaluation-selected-methods-determining-streamflow-during-periods-ice-effect); [HydroGEM arXiv 2512.14106](https://arxiv.org/pdf/2512.14106)

### Inferences

**What would be genuinely new (claim these, and only these):**
1. The USGS discharge ice qualifier used as a weak, window-level labelling source for camera imagery, with its own learned confusion and lag. No precedent found.
2. A joint model (per-camera daily latent ice state, sticky Markov transitions, an asymmetric confusion channel for field notes, a confusion channel for the qualifier, and image emissions from a head on frozen foundation-model features), fitted by EM across ~250 cameras. Its output is both a denoised training set and a deployable image classifier. Prior environmental work (Taylor & Browning; Perantoni et al.; the user's own post-hoc HMM) only smooths predictions. It does not re-estimate the training labels or the label-noise rates.
3. An explicit estimate of field-note error rates. The model's learned P(note = ice | visible state = water) can be checked against the hand-audited 8-13% contradiction rate. That is a falsifiable, scientifically interesting output that USGS users would care about.

**Why the earlier post-hoc HMM did not help, and what that implies.** Smoothing predictions fixes isolated flicker errors. If the remaining errors are persistent (a whole camera-winter biased by viewpoint, snow on banks, night or glare frames) or concentrated at freeze-up and break-up transitions, a sticky HMM cannot fix them and may make transitions worse. The joint method therefore has to earn its gain through (a) cleaner training labels, giving a better decision boundary, and (b) per-camera adaptation using that camera's unlabelled frames. It cannot come from smoothing. A reviewer will ask for this mechanism, so the paper should show an error analysis: persistent vs transient vs transition-day errors under the current LR.

**Better latent structure.** Field notes and the qualifier are probably not conditionally independent given the photo's visible state. The same crews and hydrographers produce both, and the qualifier is often set using the visit notes. Both describe "ice affecting the gage hydraulics", which can differ from "ice visible in this camera view" (for example frazil or anchor ice, or ice outside the frame). A faithful model has two coupled latents per day: g (gage ice-affected) emits the note and the qualifier; v (camera-visible ice) emits the images; and P(v | g) is learned. A single shared latent with independent channels will double-count evidence, because a label model that assumes independence overweights correlated sources. Dugong and the linked-HMM work both stress correlation modelling for this reason.

**Novelty risk.** At an ML venue this reads as an application of known machinery. Pitch it as applied ML or environmental informatics (e.g. Environmental Modelling & Software, Water Resources Research data/methods, a CCAI workshop), where RIce-Net is the direct comparator.

### Gaps
- I could not access RIce-Net's full text (USGS returned 403), so how its labels were made, how many cameras it used, and whether it applies any temporal logic are unverified.
- I found no paper on snow-cover or river-ice webcams that jointly trains the classifier with a temporal label model. The absence is from ~15 searches, not a systematic review.
- No source quantified how often USGS ice qualifiers disagree with on-site visible ice. This must be measured from the user's own data: agreement of qualifier vs note on visit days.
- Lison et al. 2020 and the Kuehne/Richard action-segmentation papers were not re-opened this session. Their descriptions are from prior knowledge.

## Q2. Semi-supervised learning on frozen features with unlabelled sequences: options, feature-level augmentations, expected gains, failure modes

### Takeaway
With strong frozen foundation-model features, a labelled-only probe is already hard to beat. The 2025 NeurIPS study by Zhang et al. found that parameter-efficient fine-tuning on labels alone often matches or beats classic SSL, and that SSL helped mainly when pseudo-labels were denoised by ensembling. Generic SSL (FixMatch with feature noise, mean teacher on a linear head) has a weak mechanism here. The SSL variants with a real mechanism exploit structure this dataset uniquely has: same-camera, same-day frames as natural "augmentations", per-camera temporal graphs, and transductive adaptation to each unseen test camera's own unlabelled winter.

### Cited Findings

**Baseline strength of frozen features**
- Zhang, Mai, Nguyen, Chao, "Revisiting Semi-Supervised Learning in the Era of Foundation Models" (NeurIPS 2025; arXiv 2503.09707): PEFT on labelled data alone "often surpasses traditional SSL methods", even without unlabelled data. Their proposed baseline, V-PET, self-trains on pseudo-labels ensembled across several backbones and PEFT methods, to cut the pseudo-label noise that otherwise reinforces model bias. Code: github.com/OSU-MLB/SSL-Foundation-Models. (verified this session) — [arXiv 2503.09707](https://arxiv.org/abs/2503.09707v2); [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/loc/san-diego/poster/115173)
- DINOv2 (Oquab et al., TMLR 2024) is designed for strong frozen-feature linear probing. (ID from prior knowledge) — [arXiv 2304.07193](https://arxiv.org/abs/2304.07193)

**Feature-level augmentations (needed for FixMatch-style consistency on frozen features)**
- FroFA, "Frozen Feature Augmentation for Few-Shot Image Classification" (Bär et al., 2024): applies image-style augmentations directly to frozen features (brightness/contrast-like pointwise transforms on token features). Beats the linear-probe baseline by 5.2% absolute on mean 10-shot accuracy, but it is a supervised few-shot study, not SSL. (verified this session; venue not checked here) — [arXiv 2403.10519](https://ar5iv.labs.arxiv.org/html/2403.10519)
- FeatMatch (Kuo et al., ECCV 2020): a learned feature-space augmentation that uses information from other instances (class prototypes), combined with image augmentation in a consistency loss. It needs a trainable backbone. (verified this session) — [arXiv 2007.08505](https://arxiv.org/abs/2007.08505)
- "Manifold Contrastive Learning with Variational Lie Group Operators" (arXiv 2306.13544): semi-supervised experiments with a frozen backbone plus a one-hidden-layer MLP, using learned feature-manifold augmentations for consistency. (verified this session; venue not checked) — [arXiv 2306.13544](https://arxiv.org/pdf/2306.13544)
- Other feature-level augmentations: Gaussian noise, dropout on embeddings, mixup between embeddings. Note: FroFA works on patch-token features. With only the pooled CLS/mean embedding stored, the available augmentations reduce to noise, dropout, mixup and scaling. The alternative is to re-embed augmented images (crops, colour jitter) on the T4 once and store K embeddings per frame.

**Core SSL methods (canonical references)**
- FixMatch (Sohn et al., NeurIPS 2020): a weak-augmentation pseudo-label above a confidence threshold (0.95) supervises the strong-augmentation prediction. (ID from prior knowledge) — [arXiv 2001.07685](https://arxiv.org/abs/2001.07685)
- Mean Teacher (Tarvainen & Valpola, NeurIPS 2017): consistency to an EMA-of-weights teacher. Temporal ensembling (Laine & Aila, ICLR 2017). (ID from prior knowledge) — [arXiv 1703.01780](https://arxiv.org/abs/1703.01780); [arXiv 1610.02242](https://arxiv.org/abs/1610.02242)
- Label propagation for deep SSL (Iscen, Tolias, Avrithis, Chum, CVPR 2019): a kNN graph on embeddings, diffusion to pseudo-label unlabelled points, with per-sample certainty weights and class-balance weights. It works directly on fixed features. (ID from prior knowledge) — [arXiv 1904.04717](https://arxiv.org/abs/1904.04717)
- Confirmation bias (Arazo et al., IJCNN 2020, "Pseudo-labeling and confirmation bias in deep semi-supervised learning"): naive pseudo-labelling overfits its own errors. Mixup and a minimum number of labelled samples per batch mitigate this. (ID from prior knowledge) — [arXiv 1908.02983](https://arxiv.org/abs/1908.02983)
- Noisy-label methods that combine with SSL: DivideMix (Li, Socher, Hoi, ICLR 2020) treats likely-noisy labelled samples as unlabelled and applies SSL. Confident learning (Northcutt, Jiang, Chuang, JAIR 2021) estimates a class-conditional noise matrix and prunes. Forward loss correction (Patrini et al., CVPR 2017). (ID from prior knowledge) — [arXiv 2002.07394](https://arxiv.org/abs/2002.07394); [arXiv 1911.00068](https://arxiv.org/abs/1911.00068); [arXiv 1609.03683](https://arxiv.org/abs/1609.03683)
- Co-training (Blum & Mitchell, COLT 1998) needs two views that are each sufficient and conditionally independent given the label. Pre-2018, foundational. (ID from prior knowledge) — [ACM DL](https://dl.acm.org/doi/10.1145/279943.279962)

### Inferences

**Method-by-method assessment for ~1,800 labels + ~30k unlabelled frames:**

| Method | Mechanism here | Main failure mode | Verdict |
|---|---|---|---|
| Self-training with temporal-consistency filter (keep pseudo-label only if the camera-day HMM posterior agrees and is confident, and same-day frames agree) | Adds in-distribution examples from hard conditions (night, snow-on-banks, glare); the filter uses independent evidence (neighbouring days, qualifier), which reduces confirmation bias | Pseudo-labels inherit the probe's persistent per-camera bias; temporal filters cannot catch errors that are consistent across days | Plausible, small gain; best as the M-step of the Q1 model, not standalone |
| FixMatch on frozen features with noise/dropout/mixup augmentation | For a linear head, input-noise consistency is close to an L2/Tikhonov regulariser (Bishop 1995) that the LR C parameter already tunes | Augmentations do not represent real nuisance variation (lighting, weather, snow) | Mostly luck; skip, or use only as an ablation |
| FixMatch with temporal views (weak view = frame at hour h, strong view = same camera, same day, different hour or lighting; or re-embedded crop/colour-jitter views) | Real, semantics-preserving nuisance variation (illumination, shadows, rain on lens), unique to webcam time series; mirrors temporal-coherence learning in video | Ice state can change within a day at freeze-up or break-up; night frames carry no signal | Real mechanism; recommended as one component |
| Mean teacher / temporal ensembling on an LR head | EMA of a convex model's weights is close to the trained model | Nothing to gain | Luck; skip |
| Label propagation on a per-camera graph (temporal edges + DINOv2 kNN within the camera) | Diffuses visit-day labels along the camera's own winter; within-camera kNN removes the scene-identity confound | A global kNN graph clusters by camera (scene) rather than by ice state; test cameras have no labels to propagate | Useful as a pseudo-label generator for training cameras; transductive use on test cameras needs a seed from the classifier |
| Co-training: image view vs a hydro-met view (qualifier, discharge, air-temperature freezing-degree-days) | The hydro-met view's errors (e.g. ice-affected gage but open water in view) are different from the image view's (glare, snow on banks), so each can correct the other | The qualifier is not a learnable view on its own; the views share seasonal confounding, and conditional independence is weak | Better formulated as an extra emission channel inside the Q1 label model than as classic co-training |
| Transductive per-camera adaptation on unseen test gages (fit the per-camera HMM plus a feature centring or bias term on that camera's unlabelled winter) | Targets the main generalisation error, cross-camera shift, using only unlabelled test-camera frames | Must be declared transductive; risk of silent leakage if test notes or qualifiers are used | Strongest mechanism for test-gage accuracy; report separately from the inductive result |

**Expected magnitude.** Zhang et al. 2025 suggest gains over strong frozen/PEFT baselines are modest unless pseudo-label noise is controlled. With balanced accuracy already 0.941, and with 8-13% of ice labels wrong in the test labels too, the measured ceiling under noisy test labels may be close to the current score. Any gain of 1-2 points could be undetectable, or partly an artefact of agreeing more with noisy labels. I found no source giving expected gain numbers for this exact setting; do not promise numbers.

**Noisy labels amplified.** Self-training from noisy note labels plus a systematic over-prediction of ice would multiply false ice on snow-covered-bank scenes. DivideMix-style handling (treat suspected-noisy labels as unlabelled) is a natural and well-motivated ablation partner.

### Gaps
- No published benchmark of FixMatch or label propagation on DINOv2-frozen features at this label/unlabelled ratio for environmental cameras.
- FroFA's gains are few-shot supervised; whether they transfer to 1,800-label SSL is untested.
- Re-embedding throughput for DINOv2 on a T4 was not looked up. A rough planning estimate is that ~30k frames x 4 augmented views is a short Colab job (well under an hour for ViT-S/B), but measure it before committing.

## Q3. Which approaches have a real mechanism to beat a strong frozen-feature linear probe, which would be luck, and a recommended concrete algorithm, hyperparameters, ablations and evaluation

### Takeaway
There are real mechanisms in three places: (1) the probe is trained on asymmetrically noisy ice labels, and independent witnesses (qualifier, temporal neighbours, other frames) can identify and down-weight those errors; (2) unseen-camera shift can be reduced transductively with each camera's own unlabelled winter; (3) temporal same-day views give real augmentation. Generic feature-noise consistency and mean teacher are luck. The recommended method is an EM-trained "temporal Dawid-Skene" label model with hybrid image emissions (TDS-LR), plus an optional transductive per-camera step. It must be evaluated against a hand-audited clean test subset, because the noisy test labels probably cap measurable accuracy near the current 0.941.

### Cited Findings
- Joint EM of classifier + annotator confusion is established and works with logistic regression as the classifier (Raykar et al. 2010). (ID from prior knowledge) — [JMLR](https://www.jmlr.org/papers/v11/raykar10a.html)
- Iterative "classifier gives emissions, HMM realigns, classifier retrains" is established for frame sequences (Kuehne/Richard/Gall). (ID from prior knowledge) — [arXiv 1610.02237](https://arxiv.org/abs/1610.02237)
- Alternating label-model / end-model training with the end model fed back as a source improves weakly supervised sequence labelling (CHMM-ALT, +4.83 F1). (verified this session) — [arXiv 2105.12848](https://arxiv.org/abs/2105.12848)
- Modelling multi-resolution sources (element-level vs window-level) matters for sequential weak supervision (Dugong). (verified this session) — [NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/93db85ed909c13838ff95ccfa94cebd9-Abstract.html)
- Ensembling pseudo-labels reduces self-training noise with foundation models (V-PET). (verified this session) — [arXiv 2503.09707](https://arxiv.org/abs/2503.09707v2)
- Post-hoc HMM improved PhenoCam F1 from 0.83-0.85 to 0.86-0.91 (Taylor & Browning 2022). The user's analogous post-hoc HMM did not improve daily accuracy, so this dataset's errors are probably not flicker-dominated. (verified this session) — [AGRIS](https://agris.fao.org/search/en/records/65dfcd5f0f3e94b9e5dc62c3)
- Noise can vary over time, and standard noisy-label losses underperform under temporally varying noise (Nagaraj et al., ICLR 2025). This supports letting note error rates depend on the season phase, e.g. higher at freeze-up and break-up. (verified this session) — [arXiv 2402.04398](https://arxiv.org/pdf/2402.04398)

### Inferences

**Recommended algorithm A: TDS-LR (Temporal Dawid-Skene with logistic-regression emissions), inductive**

Notation: camera c, day t (one camera-winter is one sequence); latent g_{c,t} in {0 = open, 1 = ice} (gage/camera daily state; see the two-latent variant below); frames x_{c,t,h} (daylight frames only, DINOv2 embeddings); note y_{c,t} (only on visit days); qualifier q_{c,t} in {0, 1} (every day with discharge data).

```
Inputs: train cameras only (test cameras' notes are NEVER used; test qualifiers not used in the inductive run)
Init:
  theta  <- LR fitted on the 1,800 labelled photos (the current baseline; same C)
  A      <- sticky transition, Dirichlet prior: P(stay)=0.95 prior mean, strength 50
  pi_N   <- note confusion 2x2, prior: P(note=ice|open)=0.10, P(note=open|ice)=0.03, strength 20
  pi_Q   <- qualifier confusion 2x2, prior: P(q=1|open)=0.10, P(q=0|ice)=0.10, strength 20
  prior0 <- P(g=ice on first day of sequence) from data
Repeat for EM_ITERS = 10 (fixed):
  E-step, for each camera-winter sequence:
    image log-emission per day:
      e_t(k) = (tau / max(1, n_t)^alpha) * sum_h [ log p_theta(k | x_{c,t,h}) - log P_train(k) ]
      (hybrid NN/HMM scaled likelihood; tau = 1, alpha = 0.5 to discount correlated same-day frames;
       days with no usable frames: e_t = 0)
    note log-emission (visit days):     log pi_N[k, y_{c,t}]
    qualifier log-emission (all days):  log pi_Q[k, q_{c,t}]
    forward-backward with A  ->  posterior gamma_{c,t}(k)
  M-step:
    A, pi_N, pi_Q  <- expected counts + Dirichlet priors (closed form)
    theta <- weighted LR on frames:
       labelled photos:      target y_i with weight w_i = gamma_{c,t}(y_i)   (soft down-weighting of contradicted notes)
                             plus the flipped target with weight 1 - w_i
       unlabelled frames:    only if max_k gamma_{c,t}(k) >= 0.95 AND same-day frame agreement >= 0.8,
                             target argmax gamma, weight lambda_u * max gamma, lambda_u = 0.5,
                             at most 20 frames per camera-day (daylight hours, evenly spaced)
       (avoid self-reinforcement: the E-step for camera c's frames uses theta fitted on
        other cameras' folds, i.e. cross-fitted image emissions, 5 GroupKFold folds by camera)
Output 1 (deployable single-photo model): theta
Output 2 (sequence model): gamma for any camera with frames + qualifier
Output 3 (scientific): pi_N, the estimated note-error rate, compared with the audited 8-13%
```

Notes on design choices:
- Cross-fitting the image emissions is what separates this from naive self-training (confirmation bias, Arazo et al.). A camera's pseudo-labels never come from a model that has already fitted that camera's own noisy labels.
- The soft relabelling of the 1,800 labelled photos is where most of the inductive gain should come from: label-noise correction. The unlabelled frames mainly add hard conditions.
- Two-latent variant (recommended if note-qualifier agreement on visit days is very high, e.g. above 90%): g_{c,t} = gage ice-affected emits notes and qualifier; v_{c,t} = camera-visible ice emits images; P(v | g) is a learned 2x2. This avoids double-counting correlated sources (the Dugong / linked-HMM lesson) and makes "ice at the gage but not visible" an explicit, reportable quantity.
- Optional season-phase dependence: let pi_N differ for the first and last 14 days of each sequence's ice period (freeze-up/break-up), motivated by temporal label noise (Nagaraj et al.).

**Recommended algorithm B: transductive per-camera adaptation on unseen gages (reported separately)**
For each test camera: run the E-step with theta fixed, using that camera's unlabelled frames and (only in an explicitly labelled variant) its qualifier. Then fit a per-camera bias b_c, or a per-camera feature mean-centring, by maximising the HMM marginal likelihood or by one round of pseudo-label refitting restricted to the bias term. Test notes are never touched. This targets cross-camera shift, the likely dominant error.

**Recommended component C: temporal-view consistency (optional, Colab)**
Add a consistency term: frames of the same camera-day (excluding the ±2 days around estimated transitions) should get the same prediction. In LR form this is implemented by giving all frames of a confident day the day-level pseudo-label (as in A). With an MLP head, use FixMatch-style loss where "strong view" means another hour's frame or a re-embedded crop/jitter view.

**What is luck (do not claim as contributions):** Gaussian or dropout feature-noise FixMatch; mean teacher on a linear head; neighbour-day median of predictions (already shown not to help); post-hoc sticky HMM alone (already shown not to help daily accuracy).

**Hyperparameters to fix in advance (pre-register):**
- LR C: the baseline's value, unchanged.
- EM iterations: 10.
- Confidence threshold for unlabelled frames: 0.95. Same-day agreement: 0.8. lambda_u: 0.5. Cap: 20 frames per camera-day.
- Emission temperature tau = 1, frame-count discount alpha = 0.5.
- Dirichlet priors as listed above. Transition prior mean 0.95 (sticky). If changed, choose only by GroupKFold-by-camera CV on training gages, from a small pre-declared grid (alpha in {0, 0.5, 1}; threshold in {0.9, 0.95}).
- Daylight filter rule (sun elevation, or a fixed hour window per time zone) and a frame-quality rule (e.g. drop near-black frames by mean intensity), fixed before any test evaluation.
- 5 random seeds for any stochastic part (frame sampling, MLP variant).

**Ablations reviewers would expect:**
1. Baseline LR (current) and class-weighted LR.
2. Noise-robust supervised baselines without temporal information: confident-learning prune + refit; forward-corrected LR with estimated 2x2 T. These isolate "noise handling" from "temporal handling".
3. Post-hoc sticky HMM on baseline predictions (already done; keep it as a baseline).
4. Label model without images (notes + qualifier HMM only) to show what the images add.
5. TDS-LR without the qualifier channel. This is a key ablation that tests the novelty claim.
6. TDS-LR without temporal transitions (A = i.i.d.; that is Raykar-style DS + LR). This tests the temporal claim.
7. TDS-LR without unlabelled frames (relabel the 1,800 only) vs with them.
8. Symmetric vs asymmetric note confusion; pooled vs per-region confusion.
9. One latent vs two coupled latents (g, v).
10. Cross-fitted vs non-cross-fitted emissions. This shows confirmation-bias control.
11. Naive self-training (threshold only, no temporal filter) to show the filter matters.
12. Inductive vs transductive (B) results, kept separate.
13. Synthetic sanity check: take a hand-audited clean subset, flip a known 10% of ice labels to open and vice versa asymmetrically, and verify that pi_N recovers the injected rate and that theta's accuracy improves over LR trained on the corrupted labels.

**Honest evaluation design:**
- Locked test (39 unseen gages) stays locked. All hyperparameters come from GroupKFold-by-camera CV on training gages. One final run per pre-registered method.
- Fix the noisy-test-label ceiling. If 8-13% of test ice labels contradict the photo, a perfect classifier scores well below 1.0 against them, and a method that learns to agree with the notes can look better while being worse. Hand-audit test photos blind to all model predictions (audit every test photo, or a random sample stratified by note label, never only the disagreements). Report balanced accuracy on (a) original note labels and (b) audited photo labels, with the audited result as primary for photo-level claims. Document the auditing protocol and, if possible, a second rater on a subset (Cohen's kappa).
- Uncertainty: cluster bootstrap over gages (resample the 39 gages, 2,000 replicates) for CIs on balanced accuracy and on paired differences vs baseline. Exact McNemar on paired photo-level predictions as a secondary check. With only 39 gages, expect wide intervals; report them, and do not claim significance from point estimates.
- Calibration: report Brier score, ECE (fixed 10 bins), and reliability plots for theta and for the sequence posterior gamma, because calibrated probabilities are a stated objective.
- Circularity guard: never evaluate daily accuracy against the USGS qualifier if the qualifier is an input; use audited photos or notes only.
- Temporal generalisation: if possible, also hold out a later winter on training gages (RIce-Net used a 2023 to 2024 split; matching that protocol makes comparison easier).
- Report per-condition errors (night/low light, snow on banks, freeze-up/break-up windows, partial ice) to show where gains come from, tied to the mechanism claims.
- Compute: forward-backward over ~250 camera-winters x ~150 days x 2 states is trivial. Weighted LR on ~30k x DINOv2-dim embeddings takes seconds to minutes on CPU. Ten EM iterations x 5 cross-fit folds is a CPU-laptop job. Only the optional re-embedding of augmented views (component C) needs Colab.

### Gaps
- No direct evidence of the size of gain to expect. The cited works report gains in NER, video and PhenoCam, not in this setting.
- Whether notes and qualifiers are nearly redundant is unknown until measured. It decides between the one-latent and two-latent models and limits how much the qualifier can add.
- The test set's true photo-level noise rate is unknown until audited. If audited test BA is already ~0.97-0.99, there may be little room for any method, and the paper's contribution would shift to label-noise estimation and calibrated sequence posteriors rather than accuracy.
- Identifiability of the two-latent model with sparse notes (one note per visit) was not checked theoretically. Linked HMMs and Dugong prove identifiability for their own structures, not this one.
