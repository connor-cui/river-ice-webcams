# Site shift, few labels per site, and weak metadata labels: why fixed-camera classifiers stop improving, and what helps

Scope: methodological evidence from WILDS (iWildCam, FMoW, Camelyon17), camera-trap work (Beery et al., Schneider et al., Pantazis et al.), PhenoCam snow classification (Kosmala et al.), and the spurious-correlation, semi-supervised, label-noise and learning-curve literature. For each method, the notes say whether it fits the project setup: frozen DINOv2 features, logistic regression, a laptop and a free Colab T4.

Project facts used for the inferences below (given in the assignment, not research findings): 1,350 labelled photos (286 ice) from 246 gages; 1-8 labels per gage; thousands of unlabelled photos per camera; evaluation on unseen gages grouped by 10 km; about 0.90-0.93 balanced accuracy on development CV and about 0.94 on new gages; background-only model 0.73-0.79; month-only model 0.77.

## (a) Why models trained on few labels per site plateau on new sites (WILDS, camera traps, PhenoCam evidence)

### Takeaway
Across camera-trap, pathology and satellite benchmarks, accuracy on unseen sites stays well below accuracy on seen sites. Robustness methods built for this (CORAL, IRM, Group DRO) generally do not beat plain ERM. The things that did help were a better pretrained backbone, data augmentation, and, in camera traps, using a camera's own other frames. More images per already-seen location helped little. Site diversity and per-site context mattered more.

### Cited Findings
**WILDS v1 (Koh et al., ICML 2021)**
- ERM in-distribution vs out-of-distribution (OOD): iWildCam macro F1 47.0 vs 31.0 (gap 16.0); Camelyon17 accuracy 93.2 vs 70.3 (gap 22.9); FMoW worst-region accuracy 48.6 vs 32.3 (gap 16.3). — [Koh et al. 2021, WILDS](https://ar5iv.labs.arxiv.org/html/2012.07421)
- OOD results by method (ERM / CORAL / IRM / Group DRO): iWildCam macro F1 31.0 / 32.8 / 15.1 / 23.9; Camelyon17 accuracy 70.3 / 59.5 / 64.2 / 68.4; FMoW worst-region 32.3 / 31.7 / 30.0 / 30.8. The authors conclude these methods "generally fail to improve over" ERM. The one exception was CivilComments, where the gain came partly from upsampling the minority domain. — [Koh et al. 2021](https://ar5iv.labs.arxiv.org/html/2012.07421)
- The iWildCam train and test splits use disjoint camera traps (over 200 cameras in training). The shift is attributed to "drastic variation in illumination, color, camera angle, background, vegetation, and relative animal frequencies" across cameras. Each fixed river webcam has the same kinds of per-camera nuisances. — [Koh et al. 2021](https://ar5iv.labs.arxiv.org/html/2012.07421)

**WILDS leaderboard (archived)**
- iWildCam OOD macro F1: the ResNet-50 ERM baseline scores 30.8. The top four entries all use CLIP ViT-L: AutoFT 52.0, FLYP 46.0, Model Soups 43.3, and plain ERM on CLIP ViT-L 41.4. The best augmentation entry (targeted copy-paste) scores 36.5. — [WILDS leaderboard](https://wilds.stanford.edu/leaderboard/)
- FMoW worst-region: ERM 31.3. The top entries are CLIP-based: Latent Domain Modeling with a GeoCLIP location encoder 55.7, AutoFT 51.8, Freeze-Embed 50.3. Camelyon17: ERM 70.3; Freeze-Embed on CLIP ViT-L 96.5. — [WILDS leaderboard](https://wilds.stanford.edu/leaderboard/)

**Recognition in Terra Incognita (Beery, Van Horn & Perona, ECCV 2018)**
- Caltech Camera Traps subset CCT-20: 20 locations, 57,868 images. "Cis" locations are seen in training (split by day parity); "trans" locations are unseen. — [Beery et al. 2018](https://ar5iv.labs.arxiv.org/html/1807.04975)
- Top-1 classification error, cis vs trans: whole images 19.06% vs 41.04% (+115% relative); bounding-box crops 8.14% vs 19.56% (+140%). Cropping to the object roughly halved error at both kinds of location, but the relative gap to new locations stayed the same. — [Beery et al. 2018](https://ar5iv.labs.arxiv.org/html/1807.04975)
- More images per location barely helped. Training on 1/4, 1/2 and all images per training location gave trans accuracy of 80.6%, 83.0% and 83.4%. Trans performance was flat once there were more than 2 training locations (tested up to 10). The authors expect the gap to shrink only when there are far more than 10 locations, which they did not test. — [Beery et al. 2018](https://ar5iv.labs.arxiv.org/html/1807.04975)
- To reach the same error, trans locations needed about 20x more examples (about 500 vs about 10,000 for 5.33% box-classification error). — [Beery et al. 2018](https://ar5iv.labs.arxiv.org/html/1807.04975)

**Schneider et al. 2020 (Ecology and Evolution), 36 locations, 55 classes**
- DenseNet201 reached 95.6% top-1 on trained locations (random image split) and 68.7% ± 5.7 on untrained locations (five-fold split by location). The authors attribute the drop "likely" to models learning classes only together with the backgrounds seen in training. They note that static camera backgrounds make this problem worse. — [Schneider et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7141055)
- Internal inconsistency: the Conclusion says "65.5% accuracy for untrained locations", but Table 3 lists 63.5-68.7% across models. — [Schneider et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7141055)

**PhenoCam snow (Kosmala, Hufkens & Richardson, PLOS ONE 2018)**: the closest analogue to this project
- Binary snow / no-snow on daily midday images from 133 PhenoCam cameras. The method is the same as this project's: frozen Places365-VGG features (4096-d fc layer) fed to a linear SVM, with no fine-tuning. — [Kosmala et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6307743/)
- Accuracy against crowd labels, random image split vs by-site split (10-fold): all camera types 97.0% vs 91.6%; Types I+II 97.2% vs 93.7%; Type I 97.2% vs 93.5%. Places365 scene labels alone scored 83.2-85.5%. — [Kosmala et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6307743/)
- Most errors were missed snow (small or patchy snow); by-site sensitivity was 83.3-86.0%. Of the missed-snow images, 43% had non-unanimous crowd labels, compared with 6% overall. "Phantom snow" came from ice on lakes and rivers, fog, glare and lens precipitation. White objects (vehicles, buildings) were mistaken for snow at sites not seen in training. No temporal smoothing was used; the authors suggest it as future work because snow persists from day to day. — [Kosmala et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6307743/)
- Crowd labels matched expert labels 99.1% of the time. — [Kosmala et al. 2018 (abstract)](https://doaj.org/article/60b68c88154144e0a8de456a35202651)

**Background reliance (Xiao et al., ICLR 2021)**
- On ImageNet-9, a ResNet-50 trained only on backgrounds scores 43.6% (chance 11.1%). A standard ImageNet-pretrained ResNet-50 drops from 96.2% to 76.3% when backgrounds are randomly swapped (Mixed-Rand). More accurate models tend to depend less on backgrounds, but not strictly. — [Xiao et al. 2021](https://ar5iv.labs.arxiv.org/html/2006.09994)

### Inferences
- The project's numbers look like a typical case, not an outlier. Kosmala et al.'s frozen-CNN plus linear-SVM snow classifier lost about 4-5 points going to new sites (97 to about 92-94%). This project's new-gage score (about 0.94) is in that same range. That fits a ceiling set by the frozen-feature-plus-linear approach and by label noise, not by tuning.
- "Bigger backbone gave about 0 on held-out" contrasts with WILDS, where the backbone was the biggest single lever (iWildCam ResNet-50 ERM 30.8 vs CLIP ViT-L ERM 41.4). The likely reason is that DINOv2 already sits at the strong-backbone end, so further backbone gains are small. What remains is probably label noise and genuine ambiguity, not missing features (see section d).
- The background-only score (0.73-0.79) is about the same as the month-only score (0.77). This suggests the background carries mostly seasonal information (snowy banks, leafless trees). That is a shortcut, but a correlated one: in winter it usually points the right way. Beery and Xiao both show this kind of context reliance breaks on new or unusual contexts: an early-winter open river with snowy banks, or a late-spring river with ice and bare banks.
- Beery's data-scaling result (more images per seen location gives little; location diversity matters) suggests that 2x more photos at the same 246 gages will help less than adding gages. This is an analogy from a 10-location setting; the project has 246 gages, which is the "N much larger than 10" regime Beery could not test.

### Gaps
- No primary source found that measures per-site generalization gaps on river-ice or lake-ice webcam classification specifically. Other notes in this folder may cover that.
- The WILDS v1 page fetch did not show iWildCam average accuracy or FMoW average accuracy (only macro F1 and worst-region).

## (b) Methods that actually beat ERM in camera-trap / fixed-camera / remote-sensing benchmarks, and which run on frozen features

### Takeaway
Methods that reliably beat ERM on site shift, ranked by evidence:
1. Stronger pretrained backbones (already used here).
2. Per-camera context from the camera's own other frames (Context R-CNN: +17.9 to +19.5 mAP).
3. Augmentation.
4. Self-supervised or Noisy-Student training on in-domain unlabelled data (large gains on Camelyon17, smaller on FMoW, none on iWildCam).

Domain-invariance and worst-group methods (CORAL, IRM, DANN, Group DRO) mostly did not beat ERM. Of the shortcut fixes, last-layer retraining on a group-balanced set (DFR) is the one that maps directly onto logistic regression on frozen features.

### Cited Findings
**Context R-CNN (Beery et al., CVPR 2020)**
- Builds a per-camera memory bank of frozen-detector features (including empty frames) and attends over it when classifying the current frame. mAP@0.5: Snapshot Serengeti 37.9 to 55.9 (+17.9); Caltech Camera Traps 56.8 to 76.3 (+19.5); CityCam traffic 38.1 to 42.6 (+4.5). All evaluated on held-out camera locations. — [Beery et al. 2020](https://ar5iv.labs.arxiv.org/html/1912.03538)
- Memory built from COCO-only features (never trained on camera-trap images) still beat the single-frame model by 12.4 mAP on Serengeti. — [Beery et al. 2020](https://ar5iv.labs.arxiv.org/html/1912.03538)
- Longer memory windows helped (Serengeti mAP): 1 minute 50.3, 1 hour 52.1, 1 day 52.5, 1 week 54.1, 1 month 55.6. The authors' explanation is that static backgrounds let the model learn to suppress recurring false positives (rocks, bushes), the same objects come back over days, and frame rates are irregular. — [Beery et al. 2020](https://ar5iv.labs.arxiv.org/html/1912.03538)

**Deep Feature Reweighting (Kirichenko et al., ICLR 2023)**
- Keep the ERM features and refit only the last linear layer (L1-regularised, averaged over 10 balanced subsets) on a small group-balanced held-out set. Worst-group / mean accuracy:
  - Waterbirds: ERM 74.9 / 98.1; JTT 86.7 / 93.3; Group DRO 91.4 / 93.5; DFR 92.9 / 94.2.
  - CelebA: ERM 46.9 / 95.3; Group DRO 88.9 / 92.9; DFR 88.3 / 91.3.

  — [Kirichenko et al. 2023](https://ar5iv.labs.arxiv.org/html/2204.02937)
- Even when ERM relies on the spurious feature, the features still encode the core one. On 100%-spurious Waterbirds, worst-group accuracy was 38.4% on the original test images but 94% on foreground-only images. — [Kirichenko et al. 2023](https://ar5iv.labs.arxiv.org/html/2204.02937)
- DFR needs group labels on the held-out set. Gains come with a small drop in mean accuracy (Waterbirds 98.1 to 94.2). — [Kirichenko et al. 2023](https://ar5iv.labs.arxiv.org/html/2204.02937)

**Training on decorrelated backgrounds (Xiao et al. 2021)**
- Training on Mixed-Rand (randomly swapped backgrounds) improved Mixed-Rand accuracy by about 17-18 points, brought background-only accuracy down to about 15% (near chance), and cost some accuracy on original images. — [Xiao et al. 2021](https://ar5iv.labs.arxiv.org/html/2006.09994)

**Cropping to the region of interest (Beery et al. 2018)**
- Classifying the box crop instead of the whole image cut trans-location error from 41.04% to 19.56%. Adding sequence information cut it to 12.06%. — [Beery et al. 2018](https://ar5iv.labs.arxiv.org/html/1807.04975)

**Group DRO, IRM and CORAL on WILDS**
- No gain over ERM, or worse; see the section (a) table. IRM on iWildCam collapsed to 15.1 macro F1, against 31.0 for ERM. — [Koh et al. 2021](https://ar5iv.labs.arxiv.org/html/2012.07421)

**Augmentation**
- Improved OOD on all three WILDS image datasets; Camelyon17 rose from 70.8 to 82.0. — [Sagawa et al. 2022, WILDS 2.0](https://ar5iv.labs.arxiv.org/html/2112.05090)

### Inferences (feasibility with frozen DINOv2 features + logistic regression on a laptop or T4)
- **DFR-style group rebalancing: cheap, feasible, directly applicable.** Define groups by label × a context variable such as month bin (early / mid / late winter) or "snowy banks yes/no", using the background-only model's prediction as a proxy. Refit the logistic regression with group-balanced sample weights, or on a group-balanced subset. It runs in seconds. The aim is to keep the classifier from using season as a stand-in for ice. Expect a possible small drop in average balanced accuracy and a gain on the "hard" groups: open water in deep winter, ice in shoulder seasons. Report worst-group accuracy, not only average.
- **Group DRO, IRM, CORAL/DANN-style invariance**: the WILDS evidence says not to expect gains. A reweighted logistic regression version of Group DRO is cheap, but the prior is about 0.
- **Region-of-interest cropping or water masking at training time**: feasible. Embed a crop of the water region or hydraulic control with DINOv2. Beery's crop result is the strongest analogue: about halving error at both seen and unseen locations. The project's water-masked experiment shows the background carries 0.73-0.79 worth of signal. The complementary experiment is a "water-only" model. If water-only roughly matches the full image, cropping is the de-shortcutting step. The cost is one polygon per camera (480 cameras), drawn by hand or with a segmenter.
- **Per-camera context features (Context R-CNN lite)**: feasible. Precompute DINOv2 embeddings for a sample of each camera's unlabelled frames once on the T4. At inference, concatenate the photo's embedding with summary statistics of the same camera's other frames: the mean embedding, an open-water "reference" embedding, or the difference between the photo and the reference. Context R-CNN's +12.4 mAP from frozen COCO-only features shows the gain does not need fine-tuning. See section (c).
- **Backbone fine-tuning (FLYP / AutoFT / model soups)**: these are the leaderboard winners, but they fine-tune CLIP ViT-L and need GPU time. On a T4 that is feasible only for small backbones (ViT-S/B) with few epochs. The project already found that bigger frozen backbones gave about 0 held-out gain, so this is low priority.

### Gaps
- No found study applies DFR to a seasonal or background confound in remote-sensing or webcam data. The transfer from Waterbirds and CelebA is an inference.
- The WILDS leaderboard does not report frozen-feature linear-probe baselines for DINOv2 on iWildCam, so there is no direct number for "frozen DINOv2 + linear head" under camera shift.

## (c) Exploiting the large amount of unlabelled imagery per camera

### Takeaway
Generic semi-supervised methods (pseudo-labelling, FixMatch) did not help on iWildCam. Even with foundation models, fine-tuning on the labelled data alone often matches semi-supervised learning. What did help was structure specific to the camera: a camera's own frames used as context (Context R-CNN), positive pairs chosen by camera and time for self-supervised learning (gains largest at 1-10% labels), and per-domain statistics (feature or batch-norm alignment). Temporal persistence (ice and snow do not flicker) is a strong prior that the PhenoCam snow work explicitly left unused.

### Cited Findings
**Semi-supervised and self-training under WILDS shift (Sagawa et al., ICLR 2022, WILDS 2.0)**
OOD results:

| Method | iWildCam (macro F1) | FMoW (worst-region acc) | Camelyon17 (acc) |
|---|---|---|---|
| ERM + aug | 32.2 | 34.8 | 82.0 |
| CORAL | 27.9 | 34.1 | 77.9 |
| DANN | 31.9 | 34.6 | 68.4 |
| Pseudo-Label | 30.3 | 33.7 | 67.7 |
| FixMatch | 31.0 | 32.1 | 71.0 |
| Noisy Student | 32.1 | 37.8 | 86.7 |
| SwAV pretrain + fine-tune | 29.0 | 36.3 | 91.4 |

— [Sagawa et al. 2022](https://ar5iv.labs.arxiv.org/html/2112.05090)
- On iWildCam, none of the methods improved OOD over ERM. Noisy Student and SwAV were the only clear successes, on Camelyon17 and FMoW. — [Sagawa et al. 2022](https://ar5iv.labs.arxiv.org/html/2112.05090)
- Important detail: iWildCam's unlabelled data came from 3,215 *extra* cameras (819,120 images), disjoint from the train and test cameras. Camelyon17's unlabelled patches (about 3.0M) came from the same five hospitals, test hospitals included. — [Sagawa et al. 2022](https://ar5iv.labs.arxiv.org/html/2112.05090)
- The fetched summary also reported "fully-labeled ERM" upper bounds (44.0 iWildCam, 58.7 FMoW) well above every semi-supervised method. I could not confirm exactly how this oracle was built for iWildCam, so treat these as unverified. — [Sagawa et al. 2022](https://ar5iv.labs.arxiv.org/html/2112.05090)

**Semi-supervised learning with vision foundation models (Zhang, Mai, Nguyen & Chao, NeurIPS 2025)**
- Parameter-efficient fine-tuning on labelled data alone "often matches" semi-supervised performance. Frozen-feature linear probes do well on standard SSL benchmarks but struggle on their harder benchmark. Their remedy for noisy pseudo-labels is to ensemble several PEFT methods and backbones to produce pseudo-labels, then self-train (V-PET). — [Zhang et al. 2025](https://arxiv.org/html/2503.09707v4)

**Camera-context self-supervised learning (Pantazis et al., ICCV 2021, "Focus on the Positives")**
- Positives for contrastive learning are sampled by closeness in camera (deployment ID) and capture time. Linear-probe top-1 accuracy (ResNet-18, CCT20) at 1% / 10% / 100% labels: standard SimCLR 65.75 / 75.36 / 76.37; context positives 68.67 / 77.60 / 78.02. On MMCT at 1% / 10% labels: 54.93 / 69.83 standard vs 64.01 / 73.93 context. Gains are largest when labels are scarce. Positive selection mattered more than the choice of SSL algorithm. — [Pantazis et al. 2021](https://ar5iv.labs.arxiv.org/html/2108.06435)
- Adding images from test-set locations during self-supervised pretraining improved MMCT. The authors take this as evidence that in-location unlabelled data helps. It is not a clean held-out comparison. — [Pantazis et al. 2021](https://ar5iv.labs.arxiv.org/html/2108.06435)

**Per-camera context**
- Context R-CNN: per-camera memory over up to one month of frames; +17.9 / +19.5 mAP on held-out cameras; gains grow with memory length (1 minute 50.3 up to 1 month 55.6). — [Beery et al. 2020](https://ar5iv.labs.arxiv.org/html/1912.03538)

**Per-domain feature-statistics alignment**
- CORAL aligns second-order statistics (covariances) of source and target features without target labels and "can be implemented in four lines of Matlab code". — [Sun, Feng & Saenko 2016](https://arxiv.org/abs/1511.05547)
- Deep CORAL inside WILDS training did not beat ERM on iWildCam: 32.8 vs 31.0 in v1, and 27.9 vs 32.2 in v2. — [Koh et al. 2021](https://ar5iv.labs.arxiv.org/html/2012.07421); [Sagawa et al. 2022](https://ar5iv.labs.arxiv.org/html/2112.05090)

**Test-time adaptation (TTA)**
- Search found no clean report of TTA gains on iWildCam with standard methods. A domain-aware batch-norm paper evaluated on five WILDS image testbeds reports that adapting directly can perform worse than no adaptation. A NeurIPS 2021 supplement notes that adaptation and ARM methods did not improve some WILDS domain-generalisation problems. — [Domain-aware BN TTA, arXiv 2312.10165](https://arxiv.org/pdf/2312.10165); [NeurIPS 2021 supplement](https://papers.neurips.cc/paper_files/paper/2021/file/c705112d1ec18b97acac7e2d63973424-Supplemental.pdf)
- A 2025 few-shot test-time adaptation method on frozen CLIP reports +2.1 and +5.1 macro F1 on iWildCam over the prior method (VDPG), and notes that CLIP zero-shot is weak there. — [arXiv 2506.17307](https://arxiv.org/pdf/2506.17307)
- One WILDS baselines study finds a strong correlation between domain and label on iWildCam, and a weak correlation between validation and test performance. That makes small method gains there hard to trust. — [Irie et al., "Improving Baselines in the Wild", arXiv 2112.15550](https://arxiv.org/pdf/2112.15550)

**Temporal persistence**
- Kosmala et al. did not smooth over time and named it as future work, citing day-to-day snow persistence. — [Kosmala et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6307743/)
- Context R-CNN found that sequence and long-horizon context gave the largest gains in static-camera data. — [Beery et al. 2020](https://ar5iv.labs.arxiv.org/html/1912.03538)
- In Terra Incognita, sequence information cut trans box-classification error from 19.56% to 12.06%. — [Beery et al. 2018](https://ar5iv.labs.arxiv.org/html/1807.04975)

### Inferences: options ranked by expected value and feasibility on a laptop or T4
1. **Temporal smoothing at prediction time (cheapest, likely useful).** Compute per-frame logistic probabilities for a window of frames around each labelled photo (for example ±12-48 h). Combine them with a median or mean of log-odds, or a 2-state hidden Markov model with a low switching probability. This is pure post-processing on precomputed embeddings and needs no GPU beyond embedding the extra frames. It also targets transient nuisances directly: glare, fog, rain on the lens and night frames, which Kosmala identifies as causes of phantom snow. Caveat: break-up and freeze-up do happen on hour scales at some sites, so the window must be shorter than real transitions. Tune the window on development CV only.
2. **Per-camera reference or difference features (cheap, Context R-CNN-inspired).** For each camera, embed a sample of unlabelled frames. Then build features from either (i) the camera's mean embedding (subtract it: per-camera centering) or (ii) a per-camera "reference" embedding from frames assumed open water (for example July-August midday). Feed the photo-minus-reference difference to the logistic regression.
   - Option (ii) is more principled for a binary state. Centering on a mean taken over all frames mixes in the camera's ice fraction: a camera with a long ice season has an "icier" mean, which partly cancels the signal. Sample the frames for the mean evenly across the year.
   - Cost: about 100-300 frames × 480 cameras is roughly 50k-150k DINOv2 forward passes. That is a few hours or less on a T4 for ViT-S/B, and the result can be cached.
   - Main evidence: frozen-feature memory gave +12.4 mAP in Context R-CNN. The weaker evidence is that CORAL-style alignment did not help on iWildCam, but that was alignment across the whole source and target sets, not a per-camera reference.
3. **Self-training a logistic regression on confident pseudo-labels from unlabelled frames of the *training* cameras (cheap, low prior).** WILDS shows Pseudo-Label and FixMatch gave about 0 or negative change on iWildCam. Zhang et al. 2025 find labelled-only training often matches SSL. If it is tried, use an ensemble of backbones (V-PET style) to make the pseudo-labels, use temporal agreement as a confidence filter, and treat it as exploratory.
4. **Using unlabelled frames from the test gages themselves (transductive or test-time adaptation).** This includes per-camera centering at test time, which counts as test-time adaptation. Per-camera statistics computed from a held-out gage's unlabelled photos never touch its labels, so the step is legitimate under the project's own protocol. It must be reported as transductive and kept identical across all compared models.
5. **Contrastive or self-supervised fine-tuning with camera and time positives (Pantazis-style).** The evidence is good at 1-10% label rates, but it means training a backbone. On a T4 it is feasible only for a small ViT or ResNet over many GPU-hours, and it would stop using DINOv2 frozen. Lowest priority for a high-school timeline.

### Gaps
- No primary study found that tests per-camera mean-embedding subtraction on frozen foundation-model features in a fixed-camera benchmark. Its value is an inference from Context R-CNN, AdaBN/CORAL-style alignment and Pantazis's in-location SSL result.
- No paper found that reports HMM or temporal-window smoothing gains for webcam ice or snow classification with numbers.
- TTA evidence on iWildCam is thin and mixed. I did not fetch the full tables of arXiv 2312.10165.

## (d) Weak supervision from metadata (time-offset labels, labels about a nearby location): label noise, MIL, smoothing

### Takeaway
The project's labels come from a field note about the hydraulic control, matched to a photo up to about 80 minutes away. The note may not describe what the camera frame shows. That makes the labels systematically noisy, and noise is most likely on partial or transitional ice, the same small or patchy cases where PhenoCam's crowd labels disagreed. Label smoothing is a simple, sourced remedy that is competitive with loss correction. Treating the several frames around each visit as a "bag" (multiple-instance learning) fits the time-offset structure, but no direct webcam evidence was found.

### Cited Findings
- Label smoothing is competitive with established loss-correction methods under label noise. Smoothing is equivalent to adding symmetric label noise, yet it still helps, and smoothing the teacher helps when distilling from noisy data. — [Lukasik et al., ICML 2020](https://proceedings.mlr.press/v119/lukasik20a.html)
- In PhenoCam snow, 43% of the images the classifier missed (small or patchy snow) had non-unanimous crowd labels, against 6% of all images. The errors cluster where the label itself is uncertain. — [Kosmala et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6307743/)
- SimCLR stayed robust to positive-pair noise until about 90% of pairs were wrong. Representation learning tolerates heavy noise in pairing signals, though this is not the same as label noise. — [Pantazis et al. 2021](https://ar5iv.labs.arxiv.org/html/2108.06435)
- Terra Incognita "oracle sequence" results (box error 5.52% cis / 12.06% trans) show that aggregating over a sequence of frames of the same event sharply reduces error. That is the multiple-instance setting: one label per event, many frames. — [Beery et al. 2018](https://ar5iv.labs.arxiv.org/html/1807.04975)

### Inferences
- **Multiple-instance learning over visit frames (feasible, cheap).** Take all frames in the -80 to +80 min window around a visit as one bag with the visit's label. Simple versions on frozen features: (i) average the frame embeddings, then run logistic regression; (ii) score each frame and take the mean or max of log-odds per bag; (iii) attention-MIL as a small PyTorch head trained on CPU. This turns 1,350 single photos into 1,350 bags of several photos. It reduces the noise from picking a single frame that may be glare-hit, dark or mismatched.
- **Label smoothing or soft labels**: in scikit-learn logistic regression, emulate by duplicating each example with weights (1-ε, ε) on the two classes, or set targets with a custom loss. Lukasik et al. found a smoothing value larger than the true noise rate could help further. Tune ε on development CV only.
- **Estimating the label-noise ceiling**: hand-check a random sample (for example 100 photos). The rate of disagreement between the field note and what is visible in the photo bounds achievable accuracy. If the disagreement is about 5%, a model at about 0.94 on new gages is near that ceiling, which would explain the plateau better than any modelling cause. This is an inference. It is the cheapest diagnostic for the plateau and needs no compute.
- **Label models (Snorkel-style)**: combining several noisy "labelling functions" (field note, month prior, air temperature, ice-affected flags in the discharge record) needs at least two to three roughly independent label sources. If ice-affected discharge codes are available per gage-day, they could serve as a second weak source. I did not fetch a primary Snorkel source in this pass, so no numbers are given.

### Gaps
- No primary source found on time-offset labels from field visits matched to webcam frames, or on MIL for weakly labelled fixed-camera environmental monitoring with numbers.
- Did not retrieve the Snorkel or data-programming papers or attention-MIL (Ilse et al. 2018) numbers in this pass.

## (e) Data scale: would 2x or 5x more labels help, and more sites vs more photos per site? How to estimate this from the project's own data

### Takeaway
Camera-trap evidence says more images per seen location give small gains for new locations (+2.8 points from 1/4 to all images in Terra Incognita). Unseen locations need about 20x more examples than seen ones to reach the same error. Location diversity is the lever, but its returns were flat between 2 and 10 locations and are untested beyond that. Learning-curve extrapolation can estimate the payoff from the project's own data, but it is unreliable when fitted only on small fractions of the data.

### Cited Findings
- Terra Incognita: trans accuracy 80.6 / 83.0 / 83.4% with 1/4, 1/2 and all images per training location. Flat beyond 2 locations (tested 2-10). About 20x more examples needed at trans locations to match cis error. — [Beery et al. 2018](https://ar5iv.labs.arxiv.org/html/1807.04975)
- Schneider et al.: per-class recall at trained locations rose with training images (under 500: 0.750; 500-999: 0.874; 1,000 or more: 0.971). A logarithmic fit gave r² = 0.834. The authors recommend 1,000 or more images per class and "as many different background locations as possible", but did not experiment with location count. — [Schneider et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7141055)
- Mahmood et al. (CVPR 2022): power laws fit learning curves well but are unreliable for estimating how much data is needed to hit a target. Most regression functions significantly over- or under-estimate. Extrapolating from about 10% of the data diverges, while about 50% extrapolates much better. The guidance is to use several rounds and correction factors learned on earlier tasks. Even a small extrapolation error can give a poor data estimate. — [Mahmood et al. 2022](https://arxiv.org/abs/2207.01725); [NVIDIA project page](https://research.nvidia.com/labs/toronto-ai/estimatingrequirements); [CVPR poster](https://research.nvidia.com/labs/toronto-ai/estimatingrequirements/assets/CVPR_2022_poster.pdf)

### Inferences: how to run the estimate on the project's own data (laptop, minutes)
- **Two-axis subsampling design.** Inside the grouped CV, subsample training gages at 25 / 50 / 75 / 100% of 246, keeping all their photos. Separately, keep all gages and subsample photos per gage, capping at 1, 2, 4 and all. Plot held-out balanced accuracy (and log-loss, which is smoother) against labelled-photo count on both axes, with 10+ random repeats per point to get error bars. Logistic regression on cached embeddings makes this cheap.
- **Fit and caveat.** Fit acc(n) = a - b·n^(-c) per axis and extrapolate to 2x and 5x. Following Mahmood et al., trust only extrapolations fitted on the 50-100% points, and report a range, not a single value. If the 50 to 100% step gains less than the CV standard error, say so plainly: more data of the same kind is unlikely to move held-out scores measurably.
- **What would tell the two stories apart.** If the gage-subsampling curve is still rising at 100% while the photos-per-gage curve is flat, more sites is the lever, as Beery's argument predicts. If both are flat, the ceiling is probably label noise (section d) or truly ambiguous images, and neither more data nor model tricks will move it. That would also be consistent with the observed +0.02 dev / about 0 held-out from model changes.
- Because positives (ice, 286 photos) are the minority, also subsample ice and open photos separately. The ice-class count may be the binding constraint. Schneider's per-class recall curve suggests recall for a class keeps climbing well past a few hundred images.

### Gaps
- No found study varies number of sites against images per site at a fixed budget with more than about 10 sites in fixed-camera or remote-sensing data. Spatial-CV learning-curve literature in remote sensing was not retrieved in this pass.
- No published learning curves found for frozen DINOv2 linear probes under site shift.
