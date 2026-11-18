# Scale the backbone, then spend one look

The improvement most likely to help is a bigger frozen backbone: DINOv2 ViT-B/14 or ViT-L/14, or DINOv3 B/16 or L/16. Embed with it once on the Colab T4, and read out CLS plus mean-pooled patch tokens from the same pass. Median-aggregating several frames per field visit is the second-best bet. Everything else (TTA, head swaps, ensembles, LoRA) is small, unmeasured or risky. Published linear-probe priors put **ViT-S to B at +2.4 points and S to L at +3.5** on average ([DINOv2 paper](https://arxiv.org/html/2304.07193)). In fixed-camera lake-ice work, daily and 3-day medians added **almost 3%** ([Prabha et al. 2020](https://ar5iv.labs.arxiv.org/html/2002.07875)). The catch is that those gains are the same size as the noise. When you pick the best of about 10 candidates by cross-validation, the winner's score is inflated by roughly 1.5 standard deviations by chance alone. And a 209-image test set cannot confirm a 2 to 3 point gain. The honest path is to select on dev data only, with a paired site-level comparison corrected for the number of candidates. Then score the single winner once more on the used test set, label that look non-confirmatory, and save the word "confirmed" for a fresh winter. A result of "no reliable improvement" is legitimate and reportable.

## Backbone size is the only gain with a measured prior

No source tested river or webcam imagery, so every gain below is a prior from other domains, not a forecast.

| Rank | Method | Expected gain (BA pts) | Cost | Basis |
|---|---|---|---|---|
| 1 | DINOv2-B/L or DINOv3-B/L, frozen, same LR head | +1 to +4 | One T4 embedding pass (minutes); heads on laptop | Measured on 12 benchmarks |
| 2 | CLS + mean-patch tokens, optionally last 4 layers | 0 to +2 | Free from the same pass | DINOv2's own probe grid |
| 3 | Median P(ice) over 3 to 5 frames near visit time | +1 to +3 | Download extra frames; needs sequences at deployment | Lake-ice webcams |
| 4 | Average probabilities: DINO probe + SigLIP 2/OpenCLIP probe | 0 to +2 | One more T4 pass | Complementary strengths |
| 5 | Horizontal-flip TTA | under 1 (unsourced) | Doubles embedding time | None found |
| 6 | Head tuning: C grid, L2-norm, class weights | 0 to +1 | CPU seconds | Standard practice |
| 7 | Water-mask patch pooling | Unknown | Needs masks for every camera | No ablation exists |
| 8 | LP-FT or LoRA on last blocks | -2 to +2 | Hours of T4; overfitting risk | Mixed |

The backbone gain grows where the smaller model struggles. From S to L, Cars rose from 81.6 to 90.1 and textures (DTD) from 80.6 to 84.0, while near-ceiling Flowers barely moved ([DINOv2 paper](https://arxiv.org/html/2304.07193)). A task stuck at 0.90 fits the high-gain pattern. DINOv3 deserves a slot because its advantage is robustness to shift, not raw ImageNet accuracy. At matched size it beats DINOv2 by **+6 to +10 points on ImageNet-R and ObjectNet at B and L** ([DINOv3 paper](https://arxiv.org/html/2508.10104)), and new sites, seasons and lighting are exactly a shift problem. Its weights are gated behind a licence the student must accept personally ([DINOv3 GitHub](https://github.com/facebookresearch/dinov3)). Its patch size of 16 divides 224x448 evenly. Register variants add only about 0.5 ImageNet points, and only at L and above ([DINOv2 GitHub](https://github.com/facebookresearch/dinov2)). On the laptop, ViT-L's roughly 1.2 GB of fp32 weights will not fit in 1 GB of free RAM. So embed on Colab, save `.npy` features, and train every head locally.

Pooling choices are free once the patch tokens are saved. DINOv2's official linear evaluation treats "CLS vs CLS + average-pooled patches" and "1 vs 4 layers" as hyperparameters to search, not fixed settings ([DINOv2 paper](https://arxiv.org/html/2304.07193)). Ice is a texture spread across the river, so mean pooling is a reasonable bet, but nobody has published its gain on classification. A 3,072-dimension concatenation against 286 ice images needs stronger regularization chosen in inner folds.

Frame aggregation matters because the hard cases are degraded frames. ETH's St. Moritz system turned **95% pixel accuracy into 98-100% correct daily ice calls** using a per-day median, and both residual errors fell on days near 50% cover ([Xiao et al. 2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/isprs-annals-IV-2-311-2018.pdf)). Expect the median to fix glare, fog and lens-snow frames, which published systems simply removed by hand, not genuinely partial ice.

## Fine-tuning, fancier heads and fusion rank last

LP-FT is the right recipe if you fine-tune. It beat plain fine-tuning by about 1% in-distribution and about 10% out-of-distribution ([Kumar et al. 2022](https://arxiv.org/abs/2202.10054)). With DINOv2, though, LoRA added only about 0.5 AUROC points over a linear probe on large chest X-ray sets. Full fine-tuning of ViT-L scored *below* its probe on both datasets ([Baharoon et al.](https://arxiv.org/html/2312.02366v3)). The ResNet-18 LP-FT jump (0.84 to 0.87) started from a weaker probe. kNN runs 2 to 3 points below linear at every DINOv2 size ([DINOv2 GitHub](https://github.com/facebookresearch/dinov2)), and MLP-head evidence comes from one astronomy paper seen only as a snippet. Keep logistic regression. No fixed-camera study fuses air temperature with images, and any gain there must beat a temperature-only baseline to show it adds more than season.

## Selection noise is as large as the gain you are hunting

Cawley and Talbot found that over-fitting the selection criterion costs about as much as the real differences between learning algorithms. On 11 of 13 benchmarks, selecting once on all the data and then re-splitting gave a significantly optimistic estimate, even with only two hyperparameters ([Cawley & Talbot 2010](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf)). Small samples make this worse. CV error bars run about **±10% at n = 100**, and the fold standard error understates them ([Varoquaux 2018](https://arxiv.org/abs/1706.07581)). Here the effective sample is about 177 sites, not 1,350 images.

My own calculation shows the scale. If K candidates are truly equal, the CV winner sits on average **1.54 SD above the truth for K = 10 and 1.87 SD for K = 20**. With an SD of 1 to 2 points, the "best of 15" can look 1.5 to 3.5 points better by luck. That is the whole hoped-for gain. Fold reuse also misleads naive tests. In scikit-learn's example, the uncorrected paired t-test gave p = 0.005 and the Nadeau-Bengio corrected test gave p = 0.227 ([scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html)).

The test set cannot rescue this. On 62 ice and 147 open images, one model's balanced accuracy has a 95% half-width of about ±3.5 points even if images were independent (my calculation). Site clustering widens it to about **±6-8 points** ([Field & Welsh 2007](https://ideas.repec.org/a/bla/jorssb/v69y2007i3p369-390.html) on cluster resampling; estimate from this project's Phase 3 planning). A paired comparison needs 1.5 times the current test size to detect +3 points when the two models disagree on 3% of images. At 6% disagreement and +2 points it needs 6.7 times, before a site design effect of roughly 1.4 to 2.2. Reuse adds its own danger. Reusing a holdout adaptively overfits it, and the number of safe reuses grows only with holdout size ([Dwork et al. 2015](https://arxiv.org/abs/1506.02629); [Google Research](https://research.google/blog/the-reusable-holdout-preserving-validity-in-adaptive-data-analysis/)). Kaggle-scale studies saw little overfitting from reuse ([Roelofs et al. 2019](https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning)), but those test sets were thousands of times larger than 39 sites.

## Eight steps from frozen plan to fresh winter

| Step | Action |
|---|---|
| 1. Freeze | Commit a dated plan before computing any candidate. It lists a capped candidate set (under 10, staged: backbone and pooling first, then add-ons on the stage winner). It also names the metric (balanced accuracy at 0.5), the baseline, the minimum gain, the test and the tie-break. |
| 2. Dev only | Use the five locked site-grouped folds plus two or three extra fold seeds (no site ever split). Tune C and anything else inside the training folds only ([scikit-learn nested CV](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)). |
| 3. Pair | Score every candidate and the baseline on identical images. Save the per-image out-of-fold probabilities. |
| 4. Test | Run a paired site-cluster bootstrap of the BA difference against the baseline at a Bonferroni level of 0.05/K. Also report the Nadeau-Bengio corrected t on fold differences. |
| 5. Decide | Adopt only if the corrected lower bound is above 0, the mean gain clears the preset minimum (about +1 point), and the gain is positive in every fold seed. Ties go to the cheaper model. Otherwise keep the baseline. |
| 6. Disclose | Report every candidate, failures included. Call the winner's CV score selection-biased. |
| 7. One look | Retrain the single adopted model on all dev data. Score it once on the locked test and once on winter 2022-23, next to the baseline's first-look numbers, with paired CIs. Label it "second look, candidate chosen on CV only, non-confirmatory." Never score a second candidate there. |
| 8. Confirm | Freeze a plan for the 2026-27 winter. Size it from the disagreement rate and site ICC measured in dev, and run one paired baseline-vs-candidate comparison. Only this counts as confirmation. |

Step 7 can only catch a large regression. It cannot rank models. If the candidate does worse there, report it and do not try the next one. Moving thresholds or re-selecting after a test result turns the test into a validation set ([Cawley & Talbot 2010](https://jmlr.org/papers/v11/cawley10a.html)).

## Conclusion

The binding limit here is evidence, not accuracy. A DINOv2-L or DINOv3 probe with frame medians may well be 2 to 4 points better, but 177 dev sites and 39 test sites cannot separate that from luck once 10 recipes are tried. The real design work is keeping K small and staged, and planning next winter's collection for many ice-bearing sites rather than many images per site.
