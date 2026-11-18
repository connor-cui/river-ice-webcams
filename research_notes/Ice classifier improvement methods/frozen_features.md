# Improving a frozen-foundation-model probe (DINOv2 ViT-S/14 CLS + logistic regression) for river ice vs open water

Context for the report writer: the current pipeline is frozen DINOv2 ViT-S/14, CLS token at 224x448 input, then logistic regression. It scores balanced accuracy 0.90 in 5-fold site-grouped CV on 1,350 images (286 ice). For comparison, a ResNet-18 linear probe scores 0.84 and ResNet-18 LP-FT scores 0.87. Compute is a Windows laptop CPU with about 1 GB free RAM, plus a free Colab T4.

Research date: 2026-11-17. About 18 tool calls. No source tested river or webcam imagery, so every gain size below comes from benchmark datasets and has to be treated as a prior, not a prediction.

## Bigger or other frozen backbones (DINOv2 B/L/g, registers, DINOv3, CLIP/OpenCLIP, SigLIP/SigLIP 2)

### Takeaway
The cheapest likely gain is to swap ViT-S/14 for DINOv2 ViT-B/14 or ViT-L/14 (with or without registers), or for DINOv3 ViT-B/16 or L/16. On the DINOv2 paper's 12-dataset linear-probe suite, the average rises from 87.7 (S) to 90.1 (B) to 91.2 (L). The register variants change classification by only about 0.5 points. CLIP-family models (OpenCLIP, SigLIP 2) are roughly on par for global classification and are worth adding as a second, different view for an ensemble.

### Cited Findings
- DINOv2 torch.hub models, with ImageNet k-NN / linear accuracy. `dinov2_vits14`: 21M params, 79.0 / 81.1. `dinov2_vitb14`: 86M, 82.1 / 84.5. `dinov2_vitl14`: 300M, 83.5 / 86.3. `dinov2_vitg14`: 1,100M, 83.5 / 86.5. Load with `torch.hub.load('facebookresearch/dinov2', '<name>')` — [DINOv2 GitHub README](https://github.com/facebookresearch/dinov2)
- Register variants, with the same k-NN / linear columns. `dinov2_vits14_reg`: 79.1 / 80.9 (no better than plain S). `dinov2_vitb14_reg`: 82.0 / 84.6. `dinov2_vitl14_reg`: 83.8 / 86.7. `dinov2_vitg14_reg`: 83.7 / 87.1 — [DINOv2 GitHub README](https://github.com/facebookresearch/dinov2)
- Linear probes on 12 transfer datasets, using logistic regression on precomputed frozen features (DINOv2 paper, Table 8). Average accuracy: ViT-S/14 87.7, B/14 90.1, L/14 91.2, g/14 92.1, and OpenCLIP ViT-G/14 91.9. Per-dataset gaps from S to L are larger on harder datasets, for example Cars 81.6 to 90.1, Aircraft 74.0 to 81.5, SUN 74.4 to 78.7, and DTD (textures) 80.6 to 84.0. On easy datasets they are tiny, for example Flowers 99.6 to 99.7 and Pets 95.1 to 96.6 — [DINOv2 paper, arXiv 2304.07193](https://arxiv.org/html/2304.07193)
- OpenCLIP ViT-G is clearly ahead of DINOv2-g on SUN (scenes, by 5.3 points) and Cars (by 4.7 points). DINOv2-g wins on Aircraft, CUB, C100, Pets and Flowers — [DINOv2 paper](https://arxiv.org/html/2304.07193)
- Registers paper: high-norm "artifact" tokens appear in DINOv2 at Large size and up (the text says the three largest models), and also in OpenCLIP and DeiT-III at Base and Large. DINO v1 B/16 does not show them. With registers, DINOv2's ImageNet linear-probe accuracy goes from 84.3 to 84.8 and ADE20k mIoU from 46.6 to 47.9. LOST object discovery jumps from 35.3 to 55.4. So the benefit is mainly to dense or attention maps, not classification — [Darcet et al., Vision Transformers Need Registers, arXiv 2309.16588](https://arxiv.org/html/2309.16588)
- DINOv3 exists (released 2025-08-14). Distilled ViT-S/16 (21M), S+/16 (29M), B/16 (86M), L/16 (300M) and H+/16 (840M) are available, plus a 7B teacher and ConvNeXt T/S/B/L. A ViT-L/16 and a 7B trained on satellite imagery (SAT-493M) are also released. Loading works through torch.hub (`dinov3_vits16`, `dinov3_vitb16`, ...), Hugging Face Transformers 4.56 or later (`facebook/dinov3-vits16-pretrain-lvd1689m`), or timm 1.0.20 or later. The weights are gated (an access request, under the "DINOv3 License") — [DINOv3 GitHub](https://github.com/facebookresearch/dinov3)
- DINOv3 versus DINOv2 at matched size (DINOv3 paper, Table 14). IN-ReaL: S 87.0 vs 87.3, B 89.3 vs 89.0, L 90.2 vs 89.7. Robustness (IN-R): S 60.4 vs 54.0, B 76.7 vs 68.4, L 88.1 vs 79.1. ObjectNet: S 50.9 vs 47.8, B 64.1 vs 57.3, L 74.8 vs 64.7. ADE20k segmentation: S 47.0 vs 45.5, L 54.9 vs 48.8. DINOv3 S+ (29M) reaches IN-ReaL 88.0 and IN-R 68.8 — [DINOv3 paper, arXiv 2508.10104](https://arxiv.org/html/2508.10104)
- DINOv3 uses patch size 16 and 4 register tokens. Base training used 256 px global crops, and a later high-resolution phase used 512 and 768 px. The paper reports stable features at very high resolution. The ImageNet linear eval uses the CLS token — [DINOv3 paper](https://arxiv.org/html/2508.10104)
- SigLIP 2 comes in B/16 (86M), L/16 (303M), So400m and g (1B), at 224 to 512 px. A NaFlex variant preserves the native aspect ratio. Its ImageNet 10-shot accuracy beats SigLIP at every matched size, for example B/16-224 72.1 vs 69.9, L/16-384 79.5 vs 78.7 and So/14-384 80.4 vs 79.4. The paper reports no full linear probes and no DINOv2 comparison — [SigLIP 2 paper, arXiv 2502.14786](https://arxiv.org/html/2502.14786)
- In the DINOv3 paper's Table 14 at B size, SigLIP 2 B scores IN-ReaL 89.3, IN-R 80.6 and ObjectNet 66.9, versus DINOv3 B 89.3 / 76.7 / 64.1. On dense tasks SigLIP 2 is far worse (ADE20k 41.6 vs 51.8) — [DINOv3 paper](https://arxiv.org/html/2508.10104)
- OpenCLIP ImageNet zero-shot accuracy. ViT-L-14 LAION-2B 75.3%, DataComp-1B 79.2%, DFN-2B 82.2%. SigLIP2 ViT-L-16-256 82.5%, ViT-SO400M-16-SigLIP2-384 84.1%. Load with `open_clip.create_model_and_transforms(name, pretrained=tag)`. The repo has an experimental `scripts/linear_probe.py` but publishes no linear-probe table — [OpenCLIP GitHub](https://github.com/mlfoundations/open_clip)
- Kornblith et al. 2019: across 16 ImageNet networks and 12 datasets, ImageNet accuracy correlates strongly with fixed-feature transfer accuracy (r = 0.99) and with fine-tuned transfer (r = 0.96). Regularisers that slightly improve ImageNet accuracy make penultimate features transfer worse. On two small fine-grained datasets, ImageNet pretraining gave minimal benefit — [Do Better ImageNet Models Transfer Better?, arXiv 1805.08974](https://arxiv.org/abs/1805.08974)

### Inferences
- Gain size for this task: S to B gave +2.4 points on average across 12 datasets, and S to L gave +3.5. Gains were larger where the base model was weaker, which fits a task stuck at 0.90. A rough prior is +1 to +4 balanced-accuracy points for B or L over S. With 286 ice images and site-grouped folds, gains of 1 to 2 points may sit inside fold-to-fold noise, so compare paired on identical folds and report per-fold differences.
- Registers: for ViT-S the register variant is no better on ImageNet. For L and g it is +0.4 to +0.6, so it is worth trying only alongside a size change, and mainly if patch tokens are used (see feature design).
- DINOv3's biggest gains over DINOv2 are in robustness to domain shift (IN-R and ObjectNet, +6 to +10 points at B and L). Webcam images across sites, seasons and lighting are a distribution-shift problem, so DINOv3 B/16 or L/16 is a strong candidate. Plain ImageNet accuracy is nearly tied at S.
- DINOv3 uses patch 16, so the current 224x448 input divides evenly (14x28 patches). The gated download needs the user to accept Meta's licence on Hugging Face themselves.
- Compute (inferred from parameter counts, not measured). In fp16, ViT-B is about 0.17 GB of weights, ViT-L about 0.6 GB and ViT-g about 2.2 GB, all of which fit easily in a T4's 16 GB. Embedding about 2,000 images once is a minutes-scale job for S, B or L on a T4, and should stay under an hour even for g at 224x448.
- On the 1 GB-free-RAM laptop CPU, ViT-L in fp32 (about 1.2 GB of weights) is not practical. Embed on Colab, save the `.npy` features, and train heads on the laptop. ViT-B in fp32 (about 0.35 GB) might run on CPU, but slowly.
- CLIP and SigLIP models were trained on captioned web images, which include many "frozen river" and "ice" photos. Their features may encode ice versus water semantically better than DINOv2 does, as hinted by OpenCLIP's advantage on SUN (scenes). That is a hypothesis and needs testing.

### Gaps
- I found no published T4 throughput (images/s) or peak memory for DINOv2 or DINOv3 at 224x448. The compute estimates above are inferred from parameter counts.
- The DINOv3 paper's per-dataset fine-grained linear-probe table (Tab. 22) was not read. Only the 7B "Fine-S" average (93.0 vs DINOv2-g 92.6) was found, so there is no DINOv3 S/B/L transfer average.
- No SigLIP 2 full linear-probe numbers were found, only 10-shot ImageNet.
- I did not verify whether the DINOv3 Hugging Face checkpoints auto-approve access requests.

## Feature design (CLS vs CLS + mean-pooled patches, multi-layer, resolution, aspect ratio, TTA)

### Takeaway
The official DINOv2 linear eval treats "CLS alone vs CLS concatenated with average-pooled patch tokens" and "last 1 vs last 4 layers" as hyperparameters chosen on validation, not fixed choices. Both are cheap to test on stored features, and on a texture-like, spatially spread cue such as ice they plausibly help. I found no classification ablation giving their exact gain.

### Cited Findings
- DINOv2 Appendix B.3 linear-probe recipe. A grid over 13 learning rates (1e-4 to 0.5), number of output layers (1 or 4), and whether to concatenate average-pooled patch tokens with the class token. SGD for 12,500 iterations with random-resized-crop augmentation. The best configuration on validation is reported — [DINOv2 paper, arXiv 2304.07193](https://arxiv.org/html/2304.07193)
- The DINOv2 12-dataset transfer table uses logistic regression on precomputed frozen features, following Chen et al. 2020 — [DINOv2 paper](https://arxiv.org/html/2304.07193)
- Multi-layer concatenation is ablated in the DINOv2 paper only for depth, where using 4 layers instead of 1 cut NYUd RMSE from 0.384 to 0.333 for ViT-L. For segmentation, "+ms" (last 4 layers plus multiscale testing) raised ViT-g ADE20k from 49.0 to 53.0 mIoU. Several changes are mixed together, and there is no classification ablation — [DINOv2 paper](https://arxiv.org/html/2304.07193)
- The Hugging Face `Dinov2Model` returns `last_hidden_state` of shape (batch, 1 + num_patches, hidden). Index 0 is CLS and the rest are per-14x14-patch embeddings. `output_hidden_states=True` returns every layer's output, so multi-layer and mean-patch features take a few lines of code — [HF Transformers DINOv2 docs](https://huggingface.co/docs/transformers/model_doc/dinov2)
- The DINOv3 ImageNet linear eval uses CLS alone. CLS concatenated with mean-pooled patches is used for its text-alignment model — [DINOv3 paper](https://arxiv.org/html/2508.10104)
- Resolution: DINOv3 was trained at 256 px, then adapted to 512 and 768 px, and is described as stable at much higher resolution — [DINOv3 paper](https://arxiv.org/html/2508.10104). SigLIP 2 10-shot accuracy rises only slightly with resolution (B/16: 72.1 at 224, 73.1 at 256, 74.7 at 384, 75.2 at 512) — [SigLIP 2 paper](https://arxiv.org/html/2502.14786)
- Aspect ratio: SigLIP 2 NaFlex keeps the native aspect ratio with a variable token count, and the paper reports it beats the standard variant mainly on retrieval and OCR-like tasks. On natural images, standard B is better and So400m is about on par — [SigLIP 2 paper](https://arxiv.org/html/2502.14786)
- Frozen Feature Augmentation (FroFA) augments the frozen features themselves and reports consistent few-shot gains across 3 architectures, 3 pretraining sets and 8 transfer sets. Simple pointwise augmentations such as brightness work well. The abstract gives no gain sizes — [FroFA, arXiv 2403.10519](https://arxiv.org/abs/2403.10519)

### Inferences
- Concrete test 1: store, for each image, the CLS token and the mean of patch tokens from each of the last 4 blocks (after the final norm for the last block). That gives 384 x 8 = 3,072 dimensions for ViT-S. Then compare CLS (384-d), CLS + mean-patch (768-d), last-4 CLS (1,536-d) and last-4 CLS + mean-patch (3,072-d) on the same folds. This needs one embedding pass and costs nothing extra to evaluate.
- Ice cover shows up as surface texture and brightness spread across the river region, so mean-pooled patches, or patches pooled only over the river area, are a plausible gain. This is untested.
- Concrete test 2: resolution 448x896 with ViT-S/14 gives 32x64 = 2,048 tokens, about 4x the tokens and much more than 4x the attention cost. That is fine on a T4 but slow on CPU. DINOv2 torch.hub models interpolate position embeddings for non-224 inputs, which the current 224x448 run already relies on. Expect small gains unless the ice cue is fine-grained (thin shore ice). A cheaper variant is a crop or mask on the river region of each camera, which spends the tokens where the signal is.
- TTA: horizontal flip is the safe choice for river scenes. Average the flipped and unflipped embeddings, or the probabilities. Multi-crop averaging can cut out the river if crops are random. Typical TTA gains for linear probes are small (under 1 point), but I found no source for that number, so it is a gap.
- With only 286 positives, a high-dimensional concatenation (3,072-d) risks overfitting. Pair it with stronger L2 regularisation chosen by inner CV, or with PCA.

### Gaps
- I found no published classification ablation (gain size) for CLS vs CLS + avgpool, or for 1 vs 4 layers in DINOv2. The paper treats them as search parameters only.
- No measured TTA gain for frozen-ViT linear probes was found.
- No source on the best handling of extreme aspect ratios (padding vs stretching vs tiling) for DINOv2 classification.

## Heads on frozen features (logistic regression vs linear SVM vs MLP vs kNN; L2-norm, PCA whitening, regularisation)

### Takeaway
On small labelled sets, a well-regularised logistic regression (or linear SVM) on frozen features is the standard and safest head, and it is what the DINOv2 transfer benchmarks use. kNN is usually weaker than a linear probe. A small MLP sometimes wins, but the evidence is thin and domain-specific. The most important knob is regularisation strength chosen by nested CV, plus class balancing.

### Cited Findings
- The DINOv2 12-dataset transfer evaluation uses logistic regression on frozen features (the Chen et al. 2020 protocol) — [DINOv2 paper](https://arxiv.org/html/2304.07193)
- ImageNet kNN accuracy is 2 to 3 points below linear for every DINOv2 size, for example ViT-S 79.0 vs 81.1 and ViT-L 83.5 vs 86.3 — [DINOv2 GitHub](https://github.com/facebookresearch/dinov2)
- Radiology study with DINOv2: kNN was the weakest method. ViT-L/14 on CheXpert had AUROC 0.771 with kNN vs 0.821 with a linear probe, and on NIH 0.663 vs 0.763 — [Baharoon et al., DINOv2 on radiology benchmarks, arXiv 2312.02366](https://arxiv.org/html/2312.02366v3)
- An astronomy study (Euclid images, DINOv2 features, 1% labels) reported an MLP head beating a linear head in all 12 paired runs, by about 0.04 to 0.23 macro-F1. This is a search-result summary from a single domain, and I did not read the paper directly — [Euclid VIS pipeline, arXiv 2609.32753](https://arxiv.org/pdf/2609.32753)
- A 2026 study of heads on frozen multimodal embeddings is summarised as saying logistic regression or SVM remains appropriate at very low shot counts, in high dimensions, or near ceiling, and that kNN and logistic regression can be miscalibrated. I saw a search snippet only — [TabPFN beyond Tabular Data, arXiv 2607.11007](https://arxiv.org/html/2607.11007)
- Kornblith et al.: frozen-feature transfer accuracy depends on how the network was trained, because regularisers change penultimate-feature quality. This means head choice cannot fully fix a weaker backbone — [arXiv 1805.08974](https://arxiv.org/abs/1805.08974)

### Inferences
- Concrete tests, all CPU-cheap on stored features:
  - Logistic regression with C on a log grid (1e-4 to 1e2), chosen by inner site-grouped CV, with `class_weight='balanced'` (ice is 21% of images).
  - L2-normalise the features first. This is standard for kNN and cosine-style probes, and it often stabilises logistic regression.
  - Standardise or PCA-whiten to 64 to 256 dimensions. Whitening is most useful when concatenating features from several layers or models.
  - Linear SVM. Expect it to come out about the same as logistic regression.
  - A 1-hidden-layer MLP with dropout and weight decay. Report it only if it beats logistic regression in paired folds.
  - kNN (k from 5 to 20, cosine) as a sanity baseline.
- The "TabPFN on embeddings" line of work suggests a TabPFN head on PCA-reduced embeddings as a further option. Treat it as speculative, because I saw only a snippet.
- Balanced accuracy depends on the decision threshold. Tuning the probability threshold on inner folds, instead of using 0.5, can matter as much as head choice when positives are 21% of the data. This is an inference with no source found.

### Gaps
- I found no controlled study on small natural-image binary tasks comparing LR, SVM, MLP and kNN on DINOv2 features. The two MLP and TabPFN sources were seen only as search snippets and should be verified before citing.
- No source quantified the effect of PCA whitening or L2 normalisation on DINOv2 linear probes.

## Light fine-tuning of the backbone (LoRA, last-block tuning, LP-FT) on about 1k images

### Takeaway
The evidence is mixed. LP-FT is the principled recipe when fine-tuning: about +1 point in-distribution and about +10 points out-of-distribution versus plain fine-tuning on large benchmarks. With DINOv2, LoRA and BitFit gave only small gains over a linear probe (about +0.5 AUROC points) even on large medical datasets, and full fine-tuning of ViT-L sometimes did worse than the probe. For 1,350 images with 286 positives and site-level distribution shift, a frozen-feature probe on a bigger backbone is likely the better use of effort. Fine-tuning is a testable "stretch" experiment on a Colab T4, not a clear win.

### Cited Findings
- LP-FT (Kumar et al. 2022): full fine-tuning is about 2% better in-distribution than a linear probe but about 7% worse OOD across 10 distribution-shift datasets. LP-FT (first a linear probe, then full fine-tuning) beats fine-tuning by about 1% ID and about 10% OOD. The mechanism is that fine-tuning with a random head distorts pretrained features — [Kumar et al., Fine-Tuning can Distort Pretrained Features, arXiv 2202.10054](https://arxiv.org/abs/2202.10054)
- DINOv2 ViT-g/14 on chest X-rays (AUROC, NIH / CheXpert): linear probe 0.759 / 0.818, LoRA (8M params, 0.7% of the model) 0.767 / 0.823, BitFit (0.8M params) 0.768 / 0.817, full fine-tuning 0.769 / 0.848 — [arXiv 2312.02366](https://arxiv.org/html/2312.02366v3)
- In the same study, full fine-tuning of DINOv2 ViT-L/14 scored below its linear probe on both datasets (NIH 0.717 vs 0.763, CheXpert 0.786 vs 0.821) — [arXiv 2312.02366](https://arxiv.org/html/2312.02366v3)
- The same study's linear probes by size (S / B / L / g): on NIH, AUROC was 0.747 / 0.755 / 0.763 / 0.759. On the small Brain Tumor set (3,064 images) it was 0.962 / 0.972 / 0.974 / 0.976. Gains from size flatten after L — [arXiv 2312.02366](https://arxiv.org/html/2312.02366v3)
- DINO-MX (MedMNIST) reports linear-probe, kNN and LoRA results for DINOv2 variants. A search summary says standard-fine-tuned DINOv2-small sometimes beat LoRA and kNN sometimes beat the linear probe, but the extracted table was garbled and I did not verify it — [DINO-MX, arXiv 2511.01610](https://arxiv.org/pdf/2511.01610)

### Inferences
- The user's own result (ResNet-18 LP 0.84, then LP-FT 0.87, +3 points) shows LP-FT can help a weaker backbone. With a stronger DINOv2 probe already at 0.90, the room left is smaller, and the risk of overfitting to site-specific cues with 286 positives is larger.
- If tried on a T4, the recipe would be:
  - Start from the trained logistic-regression head (LP-FT).
  - Unfreeze only the last 1 to 2 blocks, or add LoRA rank 4 to 8 on the qkv projections with the `peft` library.
  - Use a low learning rate (about 1e-5 for the backbone), light augmentation (flip, colour jitter) and a few epochs.
  - Use the same site-grouped folds, with early stopping on an inner validation site.
- ViT-S fine-tuning at 224x448 fits easily on a T4. ViT-B LoRA should too. This is inferred from model size, not measured.
- Expected gain on this data is 0 to +2 points, with a real risk of a drop. Report it as an experiment either way.

### Gaps
- I found no study fine-tuning DINOv2 ViT-S or ViT-B with LoRA on a roughly 1k-image natural-image binary task with grouped or OOD splits.
- I found no LoRA-for-ViT small-data benchmark from a primary source (for example the original LoRA paper is NLP-only, and VTAB-1k PEFT results were not fetched).

## Ensembling probes from several backbones

### Takeaway
DINO-family and CLIP-family features are reported to be complementary: CLIP is stronger on semantics and scenes, DINOv2 on geometry and fine detail. Averaging the probabilities of separately trained probes, or concatenating normalised features, is a cheap, testable improvement. I found no clean benchmark of plain concatenation versus a single model.

### Cited Findings
- On the DINOv2 paper's linear-probe suite, OpenCLIP ViT-G wins on SUN and Cars while DINOv2-g wins on Aircraft, CUB and others. Different pretraining gives different per-dataset strengths — [DINOv2 paper](https://arxiv.org/html/2304.07193)
- DINOv3's Table 14 shows SigLIP 2 and PE-core strong on global robustness benchmarks but much weaker on dense tasks than DINOv3. At L size, ADE20k is 43.6 for SigLIP 2 vs 54.9 for DINOv3, while IN-R is 89.2 vs 88.1. The models encode different information — [DINOv3 paper](https://arxiv.org/html/2508.10104)
- The ComBo work probes and combines frozen features from several models and layers, including CLIP and DINOv2. It argues their complementary representations should be harnessed and notes that most prior combination methods use only final-layer outputs. Its method is an adapter, not plain concatenation. I saw this in search results only — [ComBo poster](https://bramtoula.github.io/combo/static/pdfs/poster.pdf)

### Inferences
- Concrete test: train separate logistic-regression probes on DINOv2-B (or DINOv3-B), on SigLIP 2 B/16 or OpenCLIP ViT-L-14, and on the existing ViT-S. Then compare:
  - averaging their probabilities;
  - concatenating L2-normalised (or PCA-whitened) features into one probe;
  - each model alone.
  Use the same folds throughout. The cost is one extra embedding pass per model on Colab, and everything else runs on CPU.
- With 286 positives, probability averaging (no new parameters) is less likely to overfit than one large concatenated probe.
- Ensembling the ResNet-18 LP-FT model with the DINOv2 probe is also nearly free, because both already exist.

### Gaps
- I found no primary-source number for the gain from concatenating DINOv2 and CLIP features in a linear probe on a small dataset.
- No source compared probability averaging against feature concatenation for frozen foundation models.
