# Probe-head, reweighting, weak-label and covariate options for fixing false "ice" on open water with snowy banks (frozen DINOv2-B + logistic probe, site-grouped CV)

Scope note: I used 15 web tool calls. Several primary papers could only be read at abstract or snippet level (flagged inline). Effect sizes below come from benchmark papers whose setting (known spurious attribute, large group imbalance, worst-group accuracy metric) differs from this project's (balanced accuracy, site shift, ~1,350 photos). The transfer of those numbers is an inference, not a finding.

Local context used for the arithmetic (from `results/temporal_dev_descriptives.csv`, frames with a neighbouring-day match, so approximate for the full dev set): about 262 ice (y=1) vs about 954 open (y=0) frames, i.e. roughly 20% ice / 80% open.

## Q1. Group-robust last-layer retraining (DFR, JTT, group-balanced reweighting, AFR) with groups defined by an observable attribute

### Takeaway
On spurious-correlation benchmarks these methods raise worst-group accuracy by 10–40 points, but they do it by trading away mean accuracy (DFR on Waterbirds: mean 98.1 -> 94.2). Since the project already fits a class-balanced logistic regression on frozen features, which is close to what DFR is, the remaining lever is reweighting by an observable subgroup ("snowy bank, open water"). That shifts errors between subgroups more than it removes them, and under balanced accuracy a net gain of +0.013–0.016 looks unlikely.

### Cited Findings
- DFR (Kirichenko, Izmailov, Wilson, ICLR 2023) retrains only the last layer of an ERM model, as logistic regression, on a small reweighting set where the spurious correlation does not hold. It uses ℓ1 regularisation with one tuned strength (the validation set is split in half for tuning), and it averages weights over 10 fits on random group-balanced subsets — [arXiv HTML v2](https://arxiv.org/html/2204.02937v2)
- DFR Table 2 (worst-group / mean %):
  - Waterbirds: ERM 74.9/98.1, JTT 86.7/93.3, Group DRO 91.4/93.5, DFR(Val→Tr) 92.9/94.2.
  - CelebA: ERM 46.9/95.3, JTT 81.1/88.0, Group DRO 88.9/92.9, DFR 88.3/91.3.
  - Every robust method lowers mean accuracy by 3–7 points — [arXiv HTML v2](https://arxiv.org/html/2204.02937v2)
- The DFR paper says group-balanced *subsampling* matters, and that group-balanced sampling alone does not yield robust classifiers. Its reweighting set is normally group-labelled — [arXiv HTML v2](https://arxiv.org/html/2204.02937v2)
- On ImageNet, DFR reduced background and texture reliance, but the covariate-shift gains were small. ImageNet-R went 23.8 -> 27.2 with stylised data added, and ImageNet-C went 39.8 -> 40.7 (and fell to 36.7 with stylised data alone) — [arXiv HTML v2](https://arxiv.org/html/2204.02937v2)
- JTT trains an ERM model, upweights the examples it got wrong, and retrains. It needs group labels only on a small validation set for tuning, and it closes about 75% of the ERM-to-Group-DRO worst-group gap across four tasks (73% and 85% in other versions of the paper) — [arXiv 2107.09044](https://arxiv.org/pdf/2107.09044); [ICML 2021 entry](https://mlanthology.org/icml/2021/liu2021icml-just/)
- AFR (Qiu et al., ICML 2023) retrains the last layer with a weighted loss on held-out data drawn from the training distribution. It upweights poorly predicted examples, needs no group labels, and is cheap. It claims the best results among no-spurious-label methods on Waterbirds and MultiNLI (I did not retrieve the exact numbers) — [PMLR](https://proceedings.mlr.press/v202/qiu23c.html); [arXiv](https://arxiv.org/abs/2306.11074v1)
- Simple class or group balancing by subsampling or reweighting matches complex methods on worst-group accuracy, for example about 88.9 worst-group on Waterbirds. The authors argue group labels matter mostly for model selection, not training — [Idrissi et al., CLeaR 2022](https://proceedings.mlr.press/v177/idrissi22a.html); [arXiv](https://arxiv.org/abs/2110.14503)
- "Features learned by simple ERM are highly competitive" with group-robust training. The gains come mainly from the last layer and backbone quality — [Izmailov/Kirichenko et al., via NSF PAR](https://par.nsf.gov//servlets/purl/10438115)

### Inferences
- **The project is already a DFR-like setup.** A class-balanced logistic regression on frozen features is DFR at the class level. Turning it into DFR at the subgroup level means defining a "snowy bank" attribute and balancing (open+snow, open+no-snow, ice) cells. The benchmarks show what to expect: the rare cell's error falls and the common cells' error rises.
- **Balanced-accuracy arithmetic, using the approximate 954 open / 262 ice counts.**
  - Each false "ice" that is fixed adds about 1/(2·954) ≈ 0.0005 balanced accuracy.
  - Each newly missed ice photo costs about 1/(2·262) ≈ 0.0019, about 4 times as much.
  - Reaching +0.014 balanced accuracy from false-positive fixes alone needs about 27 net fixed false positives, and every new false negative cancels about 4 of them.
  - Subgroup reweighting toward "open with snow" pushes the boundary toward predicting "open" on snowy scenes, and ice photos also have snowy banks. This is exactly the case where false negatives get created, so a gain at or above the MDE is unlikely.
- **JTT/AFR on frozen features** amounts to upweighting the probe's own out-of-fold errors. With about 90 total errors in 1,350 photos, that is a small, noisy set that probably includes label-noise cases from field-visit notes (dates that don't match the photo state). Upweighting label noise is a known failure mode of error-based reweighting. This is an inference; I found no source that tests it on noisy-label data.
- **An observable attribute such as month or snow is not a spurious attribute in the Waterbirds sense.** Snow on the banks is causally linked to cold, and cold is linked to ice. Its correlation with the label may be partly real signal, so "breaking" it could remove valid information.
- **Expected size:** a likely change in balanced accuracy of -0.01 to +0.01, with the snowy-bank subgroup's false-positive rate falling and the ice recall falling. Reporting subgroup false-positive and false-negative rates would be more informative than reporting balanced accuracy alone.

### Gaps
- I found no paper applying DFR/JTT/AFR with groups defined by an observable covariate that is causally related to the label (rather than spurious), and none evaluated by balanced accuracy under site shift.
- I could not retrieve AFR's exact numbers, or the WILDS results for Group DRO on site-shift datasets such as iWildCam and Camelyon. The WILDS leaderboard was found but not parsed — [WILDS leaderboard](https://wilds.stanford.edu/leaderboard).

## Q2. Hard-negative mining / weak labels / pseudo-labelling with foundation features

### Takeaway
Pseudo-label self-training is the main source of gains in CLIP-era domain adaptation, but its benefit depends on pseudo-label accuracy, and naive versions suffer confirmation bias. The most promising low-risk variant here is narrow. It means adding weakly labelled *hard* negatives: winter frames with snowy banks, from cameras whose gage water-temperature sensor reads clearly above 0 °C. Summer and autumn frames are easy negatives and probably won't move the decision boundary where the errors are.

### Cited Findings
- In CLIP-based unsupervised domain adaptation, "the improvements are mainly attributed to pseudo-labeling-based self-training of target domain data", and the need for labelled source data shrinks — [Rethinking DA/DG in the era of CLIP, arXiv 2407.15173](https://arxiv.org/html/2407.15173v1)
- A systematic study across eight distribution-shift datasets, including BREEDs and WILDS, found that self-training and contrastive pretraining give complementary gains. Self-training mainly improves linear transfer, and contrastive pretraining raises the ceiling — [arXiv 2312.03318 (as summarised in search results)](https://arxiv.org/pdf/2312.03318.pdf)
- Fine-grained CLIP self-training (FAIR) reports +2.78% averaged over 13 datasets — [arXiv 2507.09615](https://arxiv.org/html/2507.09615v1). These are fine-grained classification benchmarks, not site shift.
- Naive pseudo-labelling "overfits to incorrect pseudo-labels due to the so-called confirmation bias". Label noise and mixup reduce the effect — [Arazo et al., arXiv 1908.02983](https://arxiv.org/abs/1908.02983v5)
- FixMatch accuracy "fluctuates greatly", which the authors attribute to the gap between the pseudo-labelling function and the true labelling function — [Debiased self-training, arXiv 2202.07136](https://arxiv.org/pdf/2202.07136v1)
- USGS parameter code 00010 is water temperature in °C, served through Water Services, and continuous secondary temperature sensors are posted as provisional data — [USGS DV service docs](https://waterservices.usgs.gov/docs/dv-service/_print); [USGS QW memo](https://water.usgs.gov/admin/memo/QW/qw12.02.html)
- USGS flags "Ice-Affected" data when ice blocks sensors or causes backwater, so sensor records near ice can themselves be unreliable — [USGS Water Data blog, web flags](https://waterdata.usgs.gov/blog/webflags)
- NWISWeb is being decommissioned in favour of Water Data for the Nation, so data-access code should target the new APIs — [USGS Water Data blog](https://waterdata.usgs.gov/blog/webflags)

### Inferences
- **Two kinds of weak negative.**
  - Summer and autumn frames are easy negatives, with green banks and no snow. The probe already gets these right, so in logistic regression they add little gradient near the boundary. Adding many of them mainly shifts the class prior and the intercept, which acts like label shift and may *raise* the ice threshold, cutting ice recall.
  - Hard negatives are winter frames, with snow present, where water temperature is above about 1–2 °C on the frame's day (and, ideally, the previous days). Physically, a full ice cover is unlikely when the water is measurably above freezing, though border ice can persist. This physical reasoning is my inference and is not sourced here.
  - Hard negatives target the exact error subgroup. The weak label has an asymmetric failure: shelf or border ice with warm sensor water would be mislabelled "open".
- **The water-temperature filter has a selection bias.** Winter water temperature above 1–2 °C occurs mainly at spring-fed, regulated (below dams) or groundwater-dominated sites, so the added negatives may be site-specific. Weak negatives must come only from training-fold sites, or leakage into the held-out folds will inflate the CV score.
- **Pseudo-labelling unlabelled winter frames with the current probe** (keeping only confident ones) will mostly add frames the probe already classifies correctly. The confident false-ice frames on snowy banks are exactly the ones that would get *wrong* pseudo-labels, which is confirmation bias in its most damaging form. Filtering pseudo-labels with a physical rule (water temperature) is better than filtering by confidence.
- **Expected size:** uncertain, plausibly 0 to +0.01 balanced accuracy. Even a perfect fix of the snowy-bank subgroup's false positives is capped by the arithmetic in Q1: about 0.0005 per fixed false positive, so the subgroup would need about 27 or more false positives in dev to reach the MDE. Count the subgroup's out-of-fold false positives before committing to this experiment. If there are fewer than about 25, no method aimed only at this subgroup can clear the MDE.

### Gaps
- I did not confirm how many USGS camera sites (NIMS) have a co-located continuous water-temperature sensor (00010), or what share of winter days read above 1 °C.
- I did not find the official USGS remark-code vocabulary for ice-affected temperature values.
- I found no study of weak negatives from water temperature for image ice classifiers.

## Q3. Other probe heads (MLP, attention pooling, kNN, DINOv2 + CLIP/SigLIP ensembles) and evidence from LP-FT / CLIP robustness

### Takeaway
The robustness literature favours keeping the frozen-feature linear probe: full fine-tuning lost about 7% out-of-distribution versus linear probing in Kumar et al. A more flexible head mostly adds variance at n ≈ 1,350. Concatenating a second backbone (CLIP or SigLIP) is the head-side change with the best evidence of complementary information, but I found no direct DINOv2+CLIP linear-probe robustness benchmark. Its gain here is unknown and could plausibly be of the order of the MDE.

### Cited Findings
- Across 10 distribution-shift datasets, full fine-tuning beat linear probing by about 2% in-distribution but lost about 7% out-of-distribution. LP-FT gave +1% in-distribution and +10% out-of-distribution over plain fine-tuning — [Kumar et al., ICLR 2022, arXiv 2202.10054](https://arxiv.org/abs/2202.10054)
- Models pre-trained on larger, more diverse data (CLIP) can break the "accuracy on the line" ID/OOD trend, including CLIP linear-probe models — [Miller et al., arXiv 2106.15831](https://arxiv.org/pdf/2106.15831v1.pdf). A follow-up argues CLIP's effective-robustness gains shrink when several in-distribution test sets are used — [arXiv 2302.01381 (via search snippet)](https://arxiv.org/pdf/2302.01381)
- CLIP is reported as stronger on semantics and DINOv2 on dense geometric features. Libraries of diverse frozen extractors "significantly outperform" single extractors in one ensemble study. Neither source tested a DINOv2+CLIP linear probe under site shift — [arXiv 2507.05807](https://arxiv.org/html/2507.05807v1); [arXiv 2312.02366](https://web3.arxiv.org/pdf/2312.02366)
- Soup-Adapter, which averages adapters over DINOv2 and CLIP backbones, reports improved robustness under distribution shift in a few-shot setting (preprint) — [search result summary; DINOv2 topic page](https://www.emergentmind.com/topics/dinov2-features)
- The DINOv2 paper evaluates frozen features with linear probes on domain-generalisation benchmarks — [arXiv 2304.07193](https://arxiv.org/pdf/2304.07193)

### Inferences
- **MLP head vs logistic.** With about 180 site groups and about 1,500 feature dimensions (CLS plus mean patch), an MLP's extra capacity mostly fits site-specific appearance. Expect ±0.005, below the MDE. Not worth a pre-registered test.
- **kNN.** kNN on frozen features is usually a little worse than a linear probe, and under site shift it is worse still, because the neighbours come from visually similar sites. Treat it as a diagnostic only. This is an inference; I did not retrieve DINOv2's kNN vs linear numbers.
- **Patch-attention or ROI pooling.** This is the one head change that targets the mechanism directly. Snowy banks dominate the mean-patch feature, and pooling only water-region patches would stop the banks from voting. It could be implemented without hand labels by weighting patches by their similarity to a "water" prototype, or with a fixed river mask per camera. No source was found for river-camera ROI pooling, so its size is unknown, but it is mechanistically aligned with the error.
- **DINOv2 + CLIP/SigLIP concatenation.** Cost is low: one extra feature extraction pass on free Colab, then the same logistic regression. CLIP-family features carry semantic concepts ("frozen river", "snow on riverbank") that may separate the subgroup. The gain is plausibly around the MDE, but with doubled dimensions the inner-CV choice of C matters more.
- **WiSE-FT and LP-FT require fine-tuning the backbone.** That is feasible on Colab for ViT-B, but at 1,350 photos and 180 sites the fine-tuning variance across folds is likely larger than the MDE. Evidence favours LP-FT over full fine-tuning, but not clearly over a plain linear probe for small datasets.

### Gaps
- I found no published DINOv2-vs-CLIP-vs-concatenation linear-probe comparison on a site- or camera-shift benchmark (for example iWildCam).
- I did not retrieve WiSE-FT numbers.

## Q4. Physical covariates (air/water temperature) alongside image features

### Takeaway
River-ice hydrology routinely predicts ice occurrence from cumulative freezing degree-days with logistic regression, so temperature is a well-established, physically causal predictor. Camera-based ice classifiers, including USGS's own RIce-Net, appear to be image-only. Adding temperature is the option most directly aimed at "snowy banks but open water": snow persists after mild spells, while ice needs sustained cold.

### Cited Findings
- On the River Noteć (Poland), logistic regression on cumulated negative degree-days predicted ice-cover onset. Site-specific thresholds ranged from about -16 to -73.5 °C·days — [Noteć study (CEEOL PDF)](https://www.ceeol.com/content-files/document-725998.pdf)
- A 2024 Cryosphere study used logistic regression of air temperature on ice cover to estimate expected ice days, and isolated reservoir (dam) effects as departures from it — [The Cryosphere 18, 2509 (2024)](https://tc.copernicus.org/articles/18/2509/2024/)
- Peace River large ice-jam floods were best explained by accumulated winter precipitation plus temperature — [search result, IAHR/CRIPE](https://cripe.ca/files/proceedings/21/Jasek-et-al-2021.pdf)
- USGS RIce-Net is a binary ice classifier plus segmentation on NIMS ground-camera images. It was trained on 2023 images from selected stations, tested on 2024 and on an unseen station, and its ice flags are "well-aligned" with USGS records. The abstract reports no numeric accuracy and no covariates — [Stevens research portal](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/); DOI 10.1016/j.envsoft.2025.106454
- Webcam lake-ice segmentation (Deeplab v3+) reached about 71% IoU across cameras and about 69% across winters. Earlier work had found cross-camera generalisation poor — [Prabha et al., ISPRS 2020, arXiv 2002.07875](https://arxiv.org/pdf/2002.07875); [arXiv 2010.14300](https://arxiv.org/pdf/2010.14300)
- A 2025 SAR ice/water graph neural network added weather-station air temperature as an input, arguing that air temperature is correlated with ice formation (search-result summary; paper not opened) — [search result](https://ar5iv.labs.arxiv.org/html/2310.00310)

### Inferences
- **Feature design:** a small number of temperature features appended to the image features, for example accumulated freezing degree-days over the previous 7 or 14 or 30 days and mean air temperature on the photo day. They should be standardised and given their own regularisation strength (or used in a late-fusion logistic regression) so 1,500 image dimensions don't swamp them.
- **Data sources:** Daymet (1 km daily, North America) or ERA5 for air temperature give full coverage. USGS water-temperature sensors (00010) exist at only a subset of gages, so missingness would be informative and site-dependent.
- **Leakage and confound risk:** the project's season confound means temperature also proxies "month". The model could learn "cold month = ice", which raises false positives in cold, open, turbulent reaches. Site-grouped CV handles site leakage, but a per-subgroup error breakdown (snowy-bank open water, cold-but-open sites) is needed to show the covariate fixes the right errors.
- **Size:** of all the options, this one plausibly clears the MDE, because it adds information the image lacks (thermal history) rather than reweighting existing information. That is not shown by any source for camera classifiers. An image-free temperature-only logistic regression baseline should be run as a reference: if it alone reaches high balanced accuracy, the image model's added value is a separate question.
- **Interpretation:** a temperature-augmented model is no longer an "image classifier". The framing changes to "camera + weather fusion", which may or may not fit the project's question.

### Gaps
- I found no camera-based river-ice classifier paper that fuses temperature with images and reports accuracy. RIce-Net's full text, including its failure modes and any snow-related false positives, was not accessible (403 on the USGS pubs page).
- No accuracy figures were found for degree-day logistic models; they are reported as thresholds and ice-day counts.

## Q5. Which options can produce a gain detectable against an MDE of +0.013–0.016 balanced accuracy?

### Takeaway
Ranked by expected gain relative to the MDE (inference from the evidence above):
1. Temperature covariates: most likely to clear it.
2. Second-backbone concatenation (CLIP/SigLIP) or water-region patch pooling: plausible but uncertain.
3. Hard negatives filtered by water temperature: plausible only if the subgroup has enough errors.
4. Subgroup reweighting (DFR/JTT/AFR-style), MLP and kNN heads, and confidence-based pseudo-labelling: unlikely to clear it, and they risk losing ice recall.

### Cited Findings
- Group-robust last-layer methods trade 3–7 points of mean accuracy for worst-group gains on benchmarks — [DFR Table 2](https://arxiv.org/html/2204.02937v2)
- Simple balancing is as good as complex group-robust methods, so there is little to gain from the more elaborate variants — [Idrissi et al. 2022](https://proceedings.mlr.press/v177/idrissi22a.html)
- Linear probes on strong frozen features are already the robust choice under shift — [Kumar et al. 2022](https://arxiv.org/abs/2202.10054)
- Temperature (degree-days) is an established, physically causal predictor of river ice — [Noteć study](https://www.ceeol.com/content-files/document-725998.pdf); [The Cryosphere 2024](https://tc.copernicus.org/articles/18/2509/2024/)

### Inferences
- **Ceiling check before any subgroup-targeted method.** With about 954 open vs 262 ice, fixing one false positive is worth about 0.0005 balanced accuracy and one false negative about 0.0019. Before any experiment aimed at the snowy-bank false positives, count that subgroup's out-of-fold false positives in the existing predictions. Fewer than about 27 means even a perfect fix cannot reach +0.014, and the experiment should be framed as a subgroup-error result, not a balanced-accuracy result.
- **Comparison with the learning curve.** It gives about +0.01–0.02 per doubling of sites, and the options above would each need to be worth about one doubling of sites. Only an option that adds *new information* (temperature, a second backbone's features, region-focused pooling) has a mechanism to do that. Reweighting and pseudo-labelling recycle the same information.
- **Testing more than one option.** Pre-register a single primary comparison, or correct for multiple comparisons. Paired, site-grouped bootstrap or permutation tests on the same folds reduce variance compared with comparing separate runs.
- **Cheap secondary outcomes** to pre-specify alongside balanced accuracy: the snowy-bank subgroup's false-positive rate and ice recall.

### Gaps
- The MDE arithmetic uses approximate class counts from the temporal-descriptives file, not the exact dev split. The count of snowy-bank false positives was not checked here.
- No source gives effect sizes for any of these methods on a dataset of this size (about 1,350 photos, 180 groups) with balanced accuracy as the metric.
