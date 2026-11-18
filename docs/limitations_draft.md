# Known limitations: factual list (AI-drafted, for Connor to check and rewrite)

<!-- AI-assisted (Claude), 2026-11-17, see ai_log.md -->

This is a **list of facts**, written by Claude, about what limits this study. It is not the project's
conclusions. Connor decides which of these matter, how much, and writes the limitations section in his
own words. Every number points to a file in `results/` or an entry in `notebook.md`.

## Labels
1. **Labels are not drawn from the photos.** Each label is the field crew's `control_condition` code for
   the gage control on the day of a USGS visit, paired with a photo taken 45–80 min before the first
   reading or 20–80 min after the last. Ice can form or break up in that gap, and the code describes the
   control section, which may not be the part of the river the camera shows.
2. **The blind label check was done by the AI, not a person:** 93% agreement on crew-free frames
   (notebook.md, G1b). Connor's own check is still to do.
3. **Only two classes.** "Ice - Cover" vs Nov–Apr "Clear". Shore ice (182 paired images, 173 pass QC)
   and anchor ice (12) were left out of the main task, so the hardest in-between cases are not tested.

## Data and sampling
4. **One network, one region.** All 302 cameras are USGS NIMS cameras in 14 states, and **58% of images
   come from Wisconsin** (909 of 1,559). Test rivers are new to the model but come from the same network and
   region. Other camera networks, other countries and night-time images were not tested.
5. **Season is a strong shortcut.** Knowing only the month gives 0.76 balanced accuracy on dev; the
   month-matched subsets that remove it are smaller (542 dev images, 80 test images).
6. **Quality filter.** On the final data the QC filters remove ice and open-water frames at almost the
   same rate (4.4% vs 4.3%; Laplacian variance < 100: 4.1% vs 4.0%, from `manifest_qc.csv`). An earlier
   version of the data showed more ice removed (5.9% vs 4.7%), so the blur rule *can* favour open water and
   should be watched. Fogged lenses are not caught.
7. **Overlay crops were set by eye** (100 px top, 120 px for two Alaska cameras, bottom crops for 24
   cameras), so some overlay text may remain in a few frames.
8. **FDD is approximate.** Air temperature comes from the nearest valid airport station within 50 km,
   not at the river. 74 dev and 10 test images have no FDD value and are left out of the FDD and fusion
   rows.

## Test set and statistics
9. **The locked test set is small:** 209 images, 62 ice, from 39 gages, and only 20 of those gages have
   any ice image. The DINOv2 test CI is about ±0.04 and paired differences about ±0.085 (the protocol
   expected ±0.06–0.08), so models within a few points of each
   other cannot be ranked (stated in advance in `docs/phase3_protocol.md`).
10. **Test size deviates from the plan:** 13.7% of gages (13.4% of images), not about 20%, because only
    never-scored gages at least 10 km from any dev gage could enter it (notebook.md).
11. **The Phase 2 comparisons were not pre-registered** (they were fixed after first-round results).
    The Phase 3 protocol was committed before the test set was touched (git history; `verify_pipeline.py`
    checks it).
12. **Images are not independent:** several photos per gage. All CIs therefore resample whole gage groups.

## Methods
13. **The leakage demo uses already de-duplicated data** (one frame per gage per day), so it shows a
    *lower bound* on how much random splitting inflates scores. A fine-tuned network was not part of
    the demo.
14. **Shortcut tests rely on automatic water masks** (SegFormer-b0 trained on ADE20K, which has no ice
    class). They use one mask per camera from its open-water dates, so changing water levels and camera
    shifts make the masks imperfect. The masks were accepted or rejected by eye from thumbnails **by the
    AI** (145 of 244 kept), so the shortcut tests cover 828 of 1,350 dev images. With all 244 masks the
    verdict is the same but the gaps are smaller (results/phase3_shortcut_summary_allmasks.csv).
    **What the banks carry:** a probe that sees only the background scores 0.737, close to month alone
    (0.757) on the same images, so by the protocol's rule the banks mostly carry season. On the
    month-matched subset it still scores 0.671 (month alone 0.50). About 30% of cross-class swaps follow
    the banks, not the water. "Uses the water" means "mainly", not "only".
    **Mask and fill caveats:** masks are a majority vote over each camera's open frames (3 frames of one
    camera are misaligned; dropping it changes nothing). The blur fill keeps the removed region's mean colour.
    The AI's mask eye check was not blind to the existence of variant predictions.
    **The test set has no ice in April** (57 April images, all open). The two Alaska glacial rivers in the
    test set (one open image each) were both called ice.
15. **The best model is a vision transformer (DINOv2), not a CNN.** It is used frozen; its patch maps are
    illustrations, not exact explanations.
16. **LP-FT on test is one training run per seed.** The pre-specified comparison uses seed 0, which
    turned out to be the lowest of the three on test (0.867 vs 0.891 and 0.896).
17. **AI involvement:** Claude ran the data collection, the label check, the models and the analyses,
    and made several design decisions under Connor's delegation (`ai_log.md`). This must be disclosed if
    the project is entered in a fair.

## Extra test on winter 2022-23
18. The new-winter test is mostly **seen rivers in a new year** (230 of 256 images). Only 23 images (6 ice) come
    from new rivers, too few to conclude anything about new cameras from that winter; the locked test remains the
    main evidence for new rivers. Many 2022-23 visits were lost because cameras were registered later.

## Improvement experiments
19. The improved model (DINOv2-base, CLS + mean patch) beat the frozen model on dev data by a pre-set rule, but on the
    held-out sets the difference was not measurable (+0.005 on the locked test, −0.002 on 2022-23). Its dev score is
    inflated by choosing the best of several candidates, and the held-out sets were already used once. Only a new
    winter can show whether it is really better.
20. **v3 (all labelled photos) has no fair test.** Its 0.932 is a cross-validation estimate over photos that also
    guided the choice of recipe. Use it as the practical model, but report v1's locked-test score as the result.

## Label and image quality (error review, 2026-11-18)
21. **Some "Ice - Cover" labels show open water in the photo** (AI visual check, blind): of all "Ice - Cover" labels, the photo shows open water in 3 of 62 (4.8%) on the locked test, 5 of 37 (13.5%) in winter 2022-23 and 2 of 21 (9.5%) in the fresh set (pooled 10 of 120, 8.3%). Measured accuracy
    against USGS labels understates the model: on clear held-out photos it is 0.975 (v1) / 0.989 (v2) against the photo.
22. **About 11% of photos are unusable** (fog, river hidden, night infrared, lens covered) yet pass the QC filter.
23. **Some "crew-free" photos show a crew** (about 1% of held-out photos, 6% of the fresh recovered photos).
24. **Older photos at a few cameras keep a bottom timestamp bar** (crop rules were set from recent photos).
