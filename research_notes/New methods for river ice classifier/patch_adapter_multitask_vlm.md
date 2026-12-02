# Patch-token, adapter, multi-task and vision-language fusion methods for the river-ice webcam classifier

Scope: candidate NEW method contributions on top of the settled baseline (frozen DINOv2-S CLS + logistic regression, balanced accuracy 0.941 on a locked test of 39 unseen gages; ~1,800 labelled photos from ~250 gages). For each family this note gives the closest prior work, the mechanism, novelty, risks, compute, and an evaluation design.

Note on sourcing: claims marked [verified] were checked against a fetched page or search abstract in this session. Claims marked [from memory, not re-fetched] are standard, widely cited papers whose arXiv IDs I am confident of, but I did not open them in this session; the report writer should treat their specific numbers as unverified. "Preprint" means arXiv only, not peer-reviewed, as far as I found.

## Q1. Attention-based MIL (ABMIL / gated attention / TransMIL) over frozen DINOv2 patch tokens: does it beat CLS or mean pooling?

### Takeaway
On strong frozen foundation features, the best evidence (computational pathology, thousands of runs) says attention MIL beats mean pooling only by small, high-variance margins, and the feature extractor matters far more. An ABMIL head on its own is therefore unlikely to give a reliable gain over 0.941. It is still worth running as a step toward Q2 and for the attention maps, but it should not be presented as the contribution.

### Cited Findings
- Closest direct evidence: Wölflein et al., "A Good Feature Extractor Is All You Need for Weakly Supervised Pathology Slide Classification", compared three aggregators (AttMIL, a two-layer transformer, mean pooling) over 12 frozen feature extractors with more than 8,000 training runs. Ranking: "AttMIL performs best, closely followed by the transformer, and finally mean pooling", but "the differences are small and exhibit high variance". Their conclusion: "the primary factor remains the choice [of] feature extractor." [verified] Published as an ECCV 2024 workshop paper per the St Andrews portal — [arXiv 2311.11772](https://arxiv.org/abs/2311.11772v4); [HTML v5](https://arxiv.org/html/2311.11772v5); [St Andrews record](https://research-portal.st-andrews.ac.uk/en/publications/a-good-feature-extractor-is-all-you-need-forweakly-supervised-pat/)
- Mammadov et al. (710 experiments: 10 MIL strategies, 6 SSL methods, 4 foundation models): with a strong SSL feature extractor, "simple instance-based MILs, with very few parameters, obtain similar or better performance" than complex embedding-based MIL. They argue effort should go to the features, not the aggregator. Accepted at J. Medical Imaging (SPIE) [verified] — [arXiv 2505.01109](https://export.arxiv.org/abs/2505.01109)
- A 2025 preprint argues that mean pooling plus an MLP ("SiMLP") adapts patch-level foundation models to slide-level tasks well, against gated-attention ABMIL [verified at abstract level only; preprint] — [arXiv 2502.20823](https://arxiv.org/html/2502.20823v1)
- Outside pathology, attentive probing over frozen patch tokens beats linear probing, especially for masked-image-modelling (MIM) backbones. Psomas et al., "Attention, Please! Revisiting Attentive Probing" (ICLR 2026 poster), propose "efficient probing" (EP), a multi-query cross-attention head with fewer projections. They report it beats linear probing and earlier attentive probes on seven benchmarks, with up to ~10x speed-up and "complementary attention maps" as a side effect [verified at abstract/snippet level] — [arXiv 2506.10178](https://arxiv.org/abs/2506.10178v1); [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10009659)
- "Beyond [cls]" (ICCV 2025) proposes Selective Aggregation of patch tokens for MIM representations. Its motivation is that MIM CLS tokens are weak global summaries [verified at abstract level] — [arXiv 2412.03215](https://arxiv.org/pdf/2412.03215)
- Original methods [from memory, not re-fetched]: Ilse, Tomczak & Welling, "Attention-based Deep Multiple Instance Learning", ICML 2018, introduced attention and gated-attention pooling and showed attention weights localise positive instances — [arXiv 1802.04712](https://arxiv.org/abs/1802.04712). TransMIL (Shao et al., NeurIPS 2021) — [arXiv 2106.00908](https://arxiv.org/abs/2106.00908). CLAM (Lu et al., Nature BME 2021), gated ABMIL plus an instance-clustering auxiliary loss — [arXiv 2004.09666](https://arxiv.org/abs/2004.09666).
- Known DINOv2 artefact [from memory, not re-fetched]: Darcet et al., "Vision Transformers Need Registers" (ICLR 2024) show that DINOv2 without registers produces high-norm "artefact" patch tokens in low-information background regions, and that these corrupt attention maps. Registers fix this. Checkpoints `dinov2_vits14_reg` / `vitb14_reg` exist — [arXiv 2309.16588](https://arxiv.org/abs/2309.16588)

### Inferences
- Why the evidence above may not fully transfer: in pathology the "bag" is thousands of patches and the extractor is in-domain. Here the bag is 256 tokens (224 px, patch 14) or 1,024 (448 px), and the channel can be a small fraction of the frame. MIL's advantage over mean pooling grows when the positive region is a small fraction of the bag, so the small-channel cameras are where ABMIL could help. Prediction: little or no gain on average; possible gains on the subset of cameras where the channel is under ~20% of the frame. This is a hypothesis, and the subset should be defined before looking at test results.
- Strongest mechanism: the baseline already uses CLS, a learned global summary, and DINOv2-B CLS+mean is "about the same". So most of the information is already linearly available. What ABMIL could add is discounting the snow-covered banks. The snow confound is the one error mode that is spatial.
- With ~1,300 training images, a gated-ABMIL head (384→128 projection plus gated attention ≈ 100k parameters) has about 250x more parameters than the logistic regression on CLS (385). Overfitting to camera identity, i.e. memorising each gage's scene, is the main risk. Mitigations: dropout 0.25 on tokens, weight decay, and token dropout (randomly drop 50% of patches per training step; a common MIL augmentation).
- Interpretability: attention maps can serve as a weak segmentation of ice or water. But the maps show "where the classifier looked", not ice extent, and with only image-level labels they often fire on the most discriminative region (e.g. bright snow), not the full ice area. Use registers or a register checkpoint, or the maps will show artefact tokens.
- Concrete algorithm (fix all of this before running):
  1. Re-embed all photos with `dinov2_vits14_reg` at 448x448 (32x32 = 1,024 tokens) and at 224 (256 tokens). Cache last-layer patch tokens and CLS in float16.
  2. Head: LayerNorm → Linear(384,128)+ReLU → gated attention (Ilse 2018; V, U ∈ R^{128x128}, w ∈ R^{128}) → pooled z → concat [z, CLS] → Linear → logit.
  3. Training: AdamW lr 2e-4, wd 1e-2, 40 epochs, batch 32, class-balanced BCE, token dropout 0.5, dropout 0.25. No early stopping on the test set. Pick the epoch count once with GroupKFold on gages inside the training set, then freeze it.
  4. Average 5 seeds (seed ensemble), and report single-seed spread as well.
- Compute: tokens for 1,800 images x 1,024 x 384 x 2 bytes ≈ 1.4 GB at 448 px; ≈ 350 MB at 224 px. Re-embedding DINOv2-S on CPU is roughly tens of minutes to a couple of hours. Head training is minutes on CPU. Colab T4 not required.

### Gaps
- I found no study of ABMIL vs CLS/mean pooling on frozen DINOv2 tokens for natural-scene or environmental-camera classification at ~1–2k images. The evidence comes from pathology and MIM probing, which are different regimes.
- I did not read the full EP / Beyond-[cls] results tables, so I cannot say how much attentive probing helps DINOv2 specifically. DINOv2's CLS is already strong, unlike MAE's, so gains are expected to be smaller there. That is inference.

## Q2. Learned spatial priors (per camera or global) for attention pooling

### Takeaway
This is the most defensible NEW method in this note. Fixed cameras give free per-camera context, and per-camera context has strong precedent (Context R-CNN). No published work I found builds an unsupervised, per-camera spatial prior from foundation patch features and uses it to pool for a weakly labelled environmental classifier. The mechanism directly targets the snow-on-banks confound. The main risk is that a naive "seasonal variance" prior highlights the banks too, because snow is also seasonal.

### Cited Findings
- Closest prior on per-camera context: Beery et al., "Context R-CNN: Long Term Temporal Context for Per-Camera Object Detection" (CVPR 2020). It builds a per-camera memory bank of features from other frames (up to a month) and attends over it. They report +17.9% mAP over a single-frame baseline on Snapshot Serengeti and gains on traffic cameras. The paper's motivation: static cameras have consistent backgrounds and sparse, irregular sampling [verified] — [arXiv 1912.03538](https://arxiv.org/abs/1912.03538v3); [CVPR paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Beery_Context_R-CNN_Long_Term_Temporal_Context_for_Per-Camera_Object_Detection_CVPR_2020_paper.pdf)
- Closest domain prior: RIce-Net (Ayyad et al., Environmental Modelling & Software, 2025, USGS co-authors) uses USGS NIMS ground-based cameras. A binary classifier flags ice-affected images, then a segmentation step estimates the fraction of the image covered by ice to produce a near-real-time ice flag. Trained on 2023 images from selected stations, tested on 2024, plus one unseen station. The abstract gives no numeric metrics, only that flags are "well-aligned with those reported by USGS" [verified] — [USGS publication page](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice); DOI 10.1016/j.envsoft.2025.106454; data and weights on [HydroShare](https://hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/) (as listed in search results)
- Earlier river/lake-ice segmentation on fixed cameras uses pixel labels: Singh et al. 2019/2020, "River Ice Segmentation with Deep Learning" (Alberta rivers; >200 images labelled ice/water, only 50 with 3 classes) — [arXiv 1901.04412](https://arxiv.org/abs/1901.04412v2); Prabha et al. 2020, lake ice from webcams with DeepLab v3+, Photi-LakeIce dataset — [arXiv 2002.07875](https://arxiv.org/pdf/2002.07875v2); IceHrNet, fixed-camera river surface ice segmentation (Water, 2023/24) — [MDPI](https://mdpi.com/2073-4441/16/1/58) [verified at search-snippet level]

### Inferences
- Novelty claim, worded carefully: "an annotation-free, per-camera spatial prior derived from the temporal statistics of frozen foundation-model patch features, used as a log-prior in attention-MIL pooling, for gage-level river-ice classification under leave-gage-out evaluation." I found no paper doing this. The search was a limited one (one domain query plus Context R-CNN), so the novelty statement should say "to our knowledge".
- Three candidate priors, from simplest to richest. Specify all three up front and report every one, not just the best:
  - P0 "no prior": plain gated ABMIL from Q1.
  - P1 "seasonal feature variance": for camera c, take M unlabelled frames (e.g. M = 100, spread across a year). For each patch p, compute the variance of its L2-normalised DINOv2 token over time, summed across dimensions. Normalise to [0,1]: π_c(p).
    - Risk: snow-covered banks, vegetation and sky also vary seasonally, so P1 may highlight banks. That would make the confound worse.
  - P2 "short-term variance": the variance of patch tokens across frames from the same day (frames 15–60 min apart). Flowing water and moving ice change; banks, snow and structures mostly do not over an hour, except for lighting. This mechanism is specific to water. It needs cameras that capture several frames per day (the USGS NIMS image cadence is a gap below).
  - P3 "water-likeness prior": project patch tokens onto a single "water vs not-water" direction. Learn the direction from a handful of patch clicks (≈ 20 cameras x a few clicks), or from text via a VLM patch model (Q5). Then average over each camera's unlabelled frames.
- Pooling rule (zero or almost zero extra parameters, which is good for 1,300 images):
  - (a) Fixed prior-weighted mean pooling, z_c = Σ_p π_c(p) x_p / Σ_p π_c(p), followed by the same logistic regression. This is the cleanest test: no new learnable parameters, so any gain is attributable to the prior.
  - (b) Prior-biased attention, a_p = w^T tanh(V x_p) ⊙ σ(U x_p) + λ log(π_c(p) + ε), with λ = 1 fixed and ε = 0.05.
  - Feature: concat [CLS, z_c] into the logistic regression, same C-grid as the baseline.
- Required control ablations (reviewers will ask):
  1. Shuffled prior: assign each camera another camera's prior map. If this works as well, the gain is not from camera-specific geometry.
  2. Uniform prior (= mean pooling).
  3. Centre-bias prior (2D Gaussian at image centre). This tests whether "rivers are roughly in the middle" explains it.
  4. Prior from K = 10, 25, 50, 100 unlabelled frames (data-efficiency curve).
  5. Oracle prior from a hand-drawn channel mask on ~30 test-set-disjoint cameras. This gives the ceiling.
  6. Registers vs no registers.
- Interpretability bonus: π_c maps are inspectable before any labels are used. Show them for 10 random cameras so readers can judge whether they find the channel.
- Deployment fit: unseen test gages still have plenty of unlabelled frames, so computing the prior on a test gage from unlabelled images is legitimate. This is transductive per camera, not label leakage. It must be stated explicitly, and the frames used must not be the labelled test photos (or, if they are included, say so and run the ablation excluding them).
- Compute: unlabelled frames must be embedded as well (100 frames x ~290 cameras ≈ 29k images). DINOv2-S at 224 on a CPU laptop is roughly hours; on a Colab T4 it is well under an hour. Only the per-patch mean and variance need storing, not all tokens.

### Gaps
- Whether USGS NIMS archives hold several frames per day per camera (needed for P2), and how far back they go, was not checked.
- I did not find PhenoCam or any snow-webcam papers using data-driven per-camera ROIs. PhenoCam is known to use hand-drawn ROIs, but I did not verify that this session.
- RIce-Net's full accuracy numbers, and whether it used leave-station-out testing beyond one station, were not available (USGS pubs page returned 403; the abstract has no metrics).

## Q3. Parameter-efficient fine-tuning (LoRA, adapters, VPT) on DINOv2 with ~1,300 training images

### Takeaway
PEFT reliably beats linear probes on benchmark-scale few-shot data such as VTAB-1k (1,000 images per task), but most of that gain is on tasks far from the pretraining distribution. Here the frozen probe is already at 0.94 balanced accuracy, and the real error sources are label noise, partial ice and unusable photos, none of which fine-tuning addresses. Prior LP-FT ResNet-18 gave nothing. Expect any PEFT gain to fall within gage-level noise. This is the "luck" category unless paired with the Q2 spatial mechanism.

### Cited Findings
- Visual Prompt Tuning (Jia et al., ECCV 2022) beats linear probing on VTAB-1k (800 train + 200 val images per task, close to this dataset's size) with ViT-B. With self-supervised backbones (MAE, MoCo v3), VPT still beats LINEAR but is not the best PEFT method; for MAE, simply tuning the last block ("Partial-1") beats both [verified via search summary of Table 4] — [arXiv 2203.12119](https://arxiv.org/pdf/2203.12119)
- Yoo et al. (ICML 2023) report that VPT is effective for supervised ViTs but often underperforms with self-supervised ones. It improves when prompts are inserted only after later blocks (after block 11 for MAE, block 8 for MoCo v3). This is relevant because DINOv2 is self-supervised [verified via search snippet] — [arXiv 2306.05067](https://arxiv.org/pdf/2306.05067v1.pdf)
- Dutt et al., "Parameter-Efficient Fine-Tuning for Medical Image Analysis: The Missed Opportunity" (MIDL 2024): 16–17 PEFT methods, six medical datasets, >600–700 experiments. Benefits of PEFT "increase as data volume decreases and model size increases", with gains "up to 22%". These comparisons are mainly PEFT vs full fine-tuning, not vs a frozen linear probe [verified at abstract level] — [PMLR](https://proceedings.mlr.press/v250/dutt24a.html); [arXiv 2305.08252](https://arxiv.org/abs/2305.08252v4)
- Baharoon et al. evaluate DINOv2 S/B/L/g on radiology benchmarks under linear probing, few-shot, PEFT (LoRA rank 48, alpha 16, dropout 0.1, LR 2e-4) and full fine-tuning. I did not retrieve the result tables (preprint) — [arXiv 2312.02366](https://arxiv.org/pdf/2312.02366)
- DINO-MX (preprint, 2025) reports LoRA below standard fine-tuning under linear-probe evaluation on small MedMNIST-type sets (e.g. DermaMNIST DINOv2-S ≈ 0.65 vs 0.69). This is a framework paper, so the numbers are indicative only — [arXiv 2511.01610](https://arxiv.org/pdf/2511.01610)
- Original methods [from memory, not re-fetched]: LoRA (Hu et al., ICLR 2022) — [arXiv 2106.09685](https://arxiv.org/abs/2106.09685). LP-FT (Kumar et al., "Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution", ICLR 2022): fine-tuning can hurt OOD accuracy compared with linear probing; LP first, then FT, mitigates this — [arXiv 2202.10054](https://arxiv.org/abs/2202.10054)

### Inferences
- Why PEFT is unlikely to help here:
  - (i) Test gages are unseen cameras, an OOD shift. Kumar et al. say fine-tuning distorts features most exactly in that case.
  - (ii) ~250 gages means ~5 photos per gage on average. LoRA has enough capacity to learn per-camera shortcuts.
  - (iii) The 0.059 error is dominated by label-contradicted photos (no model can fix these) and unusable photos (which need abstention, not better features).
- If run, a fair fixed protocol:
  - LoRA rank 8, alpha 16, on q,v of the last 4 blocks of DINOv2-S/14-reg. LR 1e-4 for LoRA and 1e-3 for the head, 15 epochs, batch 32, 224 px, augmentation = random resized crop (scale 0.6–1), colour jitter, no flip TTA. Initialise the head from the trained logistic regression (LP-FT style). 5 seeds. Colab T4: about 5–15 min per run.
  - Baselines with the same backbone, crops and seeds: LP, LP with the same augmentations (feature-averaged), and last-block-only fine-tune ("Partial-1", per Jia et al.).
  - Report the seed spread. If the 5-seed spread on the 39-gage test overlaps LP, call it null.
- A version with a real mechanism: LoRA trained jointly with the Q2 prior-pooled head, so adaptation is focused on channel patches. That is still mostly a Q2 contribution.

### Gaps
- I found no study of PEFT vs frozen linear probe on DINOv2 for a binary natural-scene task with ~1k images under leave-camera/site-out evaluation. Most PEFT small-data evidence compares PEFT with full fine-tuning, not with LP.
- I did not retrieve the exact LoRA-vs-LP numbers from Baharoon et al. or Dutt et al.

## Q4. Multi-task / ordinal targets (partial ice, unusable) as auxiliary supervision

### Takeaway
Auxiliary heads for partial ice and unusable are unlikely to raise binary balanced accuracy much: there is little new information, and the binary head already sees the same images. Their real value is changing the operating point. An "unusable" head enables selective prediction (abstain), and an ordinal coverage head gives a calibrated graded output like RIce-Net's ice fraction. Frame the contribution as risk-coverage, not as a +x% accuracy gain.

### Cited Findings
- RIce-Net (2025) is the closest domain precedent for producing more than a binary flag: classification plus ice-fraction estimation from segmentation, on USGS NIMS cameras [verified] — [USGS](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice)
- Singh et al. labelled river-ice photos in 3 classes for only 50 of >200 images. Graded labels are expensive and usually scarce in this field, consistent with this project's ~6% partial-ice share [verified at snippet level] — [arXiv 1901.04412](https://arxiv.org/abs/1901.04412v2)
- CLAM (Lu et al. 2021) adds an instance-level clustering auxiliary loss to ABMIL for data efficiency in weakly supervised pathology [from memory, not re-fetched] — [arXiv 2004.09666](https://arxiv.org/abs/2004.09666)
- Ordinal regression with rank-consistent binary heads: CORAL (Cao, Mirjalili & Raschka, Pattern Recognition Letters 2020) [from memory, not re-fetched] — [arXiv 1901.07884](https://arxiv.org/abs/1901.07884)

### Inferences
- Concrete design (all on frozen features, CPU-only):
  - (A) Ordinal ice head: 3 levels {open, partial/shore, full ice} with CORAL (two shared-weight logistic outputs plus thresholds). The binary decision is P(level ≥ partial) or P(level = full), depending on how the USGS field notes define "ice-affected". That definition must be fixed before training.
  - (B) Separate usability head: logistic regression on {usable, unusable} trained on a small hand-labelled set. Unusable is ~11% of photos; label ~300 photos stratified by gage, at about 10 s per photo.
  - (C) Joint fitting: either (i) independent heads on the same features (no sharing, so no multi-task "help" possible; this is the control) or (ii) a shared 128-d projection trained with summed losses, where the auxiliary weight is fixed at 0.5. Only (ii) tests whether auxiliary supervision helps the main task.
- Expected result: with a frozen backbone and a linear head, shared-representation benefits are small, because the "representation" being shared is just a 128-d projection. The more honest claim is "the same accuracy, plus abstention and a coverage estimate".
- Evaluation for abstention: report balanced accuracy at 100%, 95% and 90% coverage (abstaining on the highest P(unusable)), plus the area under the risk-coverage curve. Compare with abstaining on the binary model's own uncertainty, |p − 0.5|. The usability head must beat that baseline to justify itself.
- Label-contradicted photos: do not train on them as a class. Report results with and without them, defined by a rule fixed before looking at the test set.

### Gaps
- Whether USGS field notes contain usable partial-ice descriptors (e.g. "shore ice", "border ice") at scale, i.e. whether the ordinal labels come for free, was not checked here.
- I found no environmental-camera study measuring whether auxiliary partial-ice or quality heads improve the main binary task.

## Q5. Zero/few-shot VLM fusion (SigLIP/CLIP text scores + linear probe)

### Takeaway
The few-shot CLIP literature's main lesson (CLAP, LP++) is that a linear probe initialised from or constrained toward zero-shot text prototypes is a strong, near-hyperparameter-free baseline. Text priors help most at 1–16 shots, and with ~650 photos per class their advantage over a plain probe should mostly vanish in-distribution. The one plausible mechanism here is robustness on unseen gages: a camera-independent text prior ("ice on the river" vs "snow on the banks") as a regulariser. Test it with a WiSE-FT-style interpolation on the logits, with α chosen once by grouped CV.

### Cited Findings
- CLAP (Silva-Rodríguez, Hajimiri, Ben Ayed & Dolz, CVPR 2024): state-of-the-art efficient-transfer-learning adapters only look strong when hyperparameters are tuned per task on a validation set. A linear probe initialised with zero-shot text prototypes (ZS-LP) beats many complex adapters. CLAP adds a class-adaptive penalty, solved with an augmented-Lagrangian method, that keeps class prototypes near the zero-shot prototypes. On ImageNet domain-shift targets (RN50) they report 42.91 (CLAP) vs 36.58 (ZS-LP) vs 40.61 (zero-shot) average accuracy [verified] — [arXiv 2312.12730](https://arxiv.org/abs/2312.12730); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Silva-Rodriguez_A_Closer_Look_at_the_Few-Shot_Adaptation_of_Large_Vision-Language_CVPR_2024_paper.pdf); [code](https://github.com/jusiro/CLAP)
- LP++ (Huang et al., CVPR 2024): the linear classifier's weights are learnable functions of the text embeddings, with class-wise blending multipliers between image and text knowledge. Full-batch optimisation with implicit step sizes means no learning-rate search; it runs orders of magnitude faster than competing few-shot CLIP methods [verified at abstract level] — [arXiv 2404.02285](https://www.arxiv.org/abs/2404.02285); [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Huang_LP_A_Surprisingly_Strong_Linear_Probe_for_Few-Shot_CLIP_CVPR_2024_paper.html)
- Tip-Adapter (Zhang et al., ECCV 2022): a training-free key-value cache of few-shot image features blended with zero-shot CLIP logits; the -F variant fine-tunes the keys. 16-shot ImageNet: 62.03% (training-free) vs 63.59% (CLIP-Adapter) vs 65.51% (Tip-Adapter-F) [verified] — [arXiv 2207.09519](https://arxiv.org/abs/2207.09519v1); [ECCV PDF](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950487.pdf)
- WiSE-FT (Wortsman et al., CVPR 2022): interpolate zero-shot and fine-tuned weights, θ_α = (1−α)θ_zs + αθ_ft. Gains of +2 to +10 pp OOD on ImageNet distribution shifts with ~+1 pp in-distribution vs standard fine-tuning, at no extra cost [verified] — [arXiv 2109.01903](https://arxiv.org/pdf/2109.01903)
- CLIP-Adapter (Gao et al., IJCV 2023) [from memory, not re-fetched] — [arXiv 2110.04544](https://arxiv.org/abs/2110.04544). SigLIP (Zhai et al., ICCV 2023) [from memory, not re-fetched] — [arXiv 2303.15343](https://arxiv.org/abs/2303.15343). Cross-modal adaptation (Lin et al., CVPR 2023) treats text embeddings as extra training samples for the linear probe [from memory, not re-fetched] — [arXiv 2301.06267](https://arxiv.org/abs/2301.06267)

### Inferences
- Mechanism, and why it might help on unseen gages: the text classifier does not depend on any training camera, so it cannot memorise per-gage scene features. Its weakness is low in-domain accuracy: CLIP-type zero-shot is often poor on niche imagery. That is exactly the trade-off WiSE-FT addresses, so a fixed interpolation is the principled test.
- A subtle confound reviewers will catch: SigLIP image features are a different backbone from DINOv2. Any gain could come from SigLIP image features, not text. The mandatory ablation is a SigLIP-image-only linear probe, and a DINOv2+SigLIP feature concat (the project already found feature ensembles gave no gain, which lowers the prior for this family).
- Concrete fixed algorithm:
  1. Embed all photos with SigLIP ViT-B/16 (CPU feasible; T4 faster).
  2. Prompt sets fixed in advance, e.g. 8 prompts per class:
     - ice: "a webcam photo of a frozen river covered with ice", "a river with ice floes", ...
     - open: "a webcam photo of a river with open flowing water", "open water in a river with snow on the banks", ...
     The second open-water prompt deliberately encodes the snow-bank confound.
  3. Zero-shot score s_zs = mean-prompt logit difference.
  4. Probe: (i) plain LP on SigLIP image features; (ii) ZS-LP / CLAP initialisation (CLAP code); (iii) LP++.
  5. Fusion: logit_final = α·logit_DINOv2-LP + (1−α)·logit_zs (after standardising each), with α picked once from {0.5, 0.7, 0.9} by GroupKFold-by-gage on train, then frozen.
- Predicted outcome: zero-shot alone is clearly below 0.94. Fusion may help on a few gages with unusual scenes and be neutral on average. Report per-gage wins/losses.
- Also useful: text scores for "a blurry/foggy/dark/obscured camera image" as a zero-label usability detector for Q4's abstention. That application is cheap and more likely to be useful than the main-task fusion.

### Gaps
- I found no published zero-shot CLIP/SigLIP accuracy numbers for river-ice photos.
- The CLAP and LP++ gains are reported at 1–16 shots on ImageNet-style benchmarks. I found no data on how much text priors help at ~650 labels per class with a site-level shift.

## Cross-cutting: which families have a real mechanism, and the evaluation design

### Takeaway
Ranking by plausibility of a real gain: (1) camera-specific spatial-prior pooling (Q2): targets the snow-bank confound, novel, cheap. (2) Selective prediction via a usability head (Q4): targets the 11% unusable photos, but changes the metric. (3) VLM fusion for unseen-gage robustness (Q5): weak prior. (4) Plain ABMIL (Q1): small and noisy per pathology evidence. (5) PEFT (Q3): most likely luck, prior LP-FT already null. Because the locked test has only 39 gages, any claimed gain under ~2–3 points of balanced accuracy will probably not be statistically distinguishable. The design has to be built around that.

### Cited Findings
- Aggregator differences on strong frozen features are "small and exhibit high variance" (pathology), so many seeds and runs are needed to separate them — [Wölflein et al.](https://arxiv.org/html/2311.11772v5)
- Few-shot adapters look good mainly when tuned on validation sets; a validation-free protocol changes the ranking (CLAP). This is a direct argument for fixing hyperparameters in advance — [Silva-Rodríguez et al.](https://arxiv.org/abs/2312.12730)

### Inferences
- Protocol (pre-register in the repo before running):
  1. All development uses GroupKFold by gage (5 folds x 3 repeats) on the ~211 training gages. Each method's hyperparameters are frozen from that CV.
  2. The locked 39-gage test is evaluated once per final method.
  3. Uncertainty: a cluster (gage-level) bootstrap of balanced accuracy, 10,000 resamples of gages. Report paired differences vs baseline (same resampled gages) with a 95% CI. Photo-level McNemar is not valid here because photos within a gage are correlated.
  4. Secondary: the train-CV estimate (~211 gages), which has more power, reported alongside the locked test. Say clearly that the CV gages informed method design.
  5. Stratified error analysis on predefined subsets: partial ice, unusable, label-contradicted, small-channel cameras, snow-on-banks photos. The proposed mechanism should improve its targeted subset (e.g. snow-on-banks false positives for Q2). A gain elsewhere is a warning sign of luck.
- Ablation checklist reviewers will expect:
  - Q1/Q2: CLS / mean / CLS+mean / ABMIL / prior-mean / prior-ABMIL, all on the same tokens and resolution; shuffled-camera prior; centre prior; oracle hand-mask prior; number of unlabelled frames; register vs non-register backbone; 224 vs 448 px; 5 seeds.
  - Q3: LP vs Partial-1 vs LoRA vs LP-FT with the same augmentations; seed spread.
  - Q4: independent vs shared heads; abstain-by-usability-head vs abstain-by-confidence; risk-coverage curves.
  - Q5: zero-shot; SigLIP-image LP; ZS-LP/CLAP; LP++; DINOv2-LP; fused at fixed α; prompt-set sensitivity (two prompt sets fixed in advance).
- Rough power intuition (inference, not computed from the project's data): with 39 gages and a baseline error of ~6%, a few gages with many errors drive the variance. A method that fixes 1–2 gages' worth of errors can move balanced accuracy by about 1–2 points by chance. Compute the actual bootstrap CI of the baseline first; it tells you the minimum detectable effect.

### Gaps
- Number of photos per test gage and per-gage error distribution were not available to me, so I could not compute a minimum detectable effect.
- I did not verify USGS NIMS imaging cadence or archive depth, which decide whether the P2 short-term-variance prior is feasible.
