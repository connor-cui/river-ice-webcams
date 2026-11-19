# Weather fusion and a review flag (plan, frozen before any outcome is computed)

<!-- AI-assisted (Claude), 2026-11-19, see ai_log.md -->

**Written 2026-11-19 by Claude** (Connor: "don't stop until project is done ... before each major decision, use the
deep-research skill and also do a critique"). Background: `reports/Next experiment after temporal null.md`. That report
found that a model that "sees better" can reach only about +0.005 of dev balanced accuracy, because most dev errors are
on photos whose USGS label the photo contradicts, partial ice, or unusable photos. Two follow-ups are fixed here.

## Part A: weather late fusion (development data only; scored once; exploratory)

**Question.** Does adding air temperature to v2's image prediction raise balanced accuracy on gages the model never
trained on, beyond what re-fitting a stacker on the image score alone does?

**Revised after the experiment-critic review (before any weather result existed).** A dry run of the stacker on the
image logit alone (F0, main folds) gave F0 − S = −0.0017 [−0.0125, +0.0099] with 6 photos fixed and **26 broken**
(groups 4 for, 20 against): re-fitting a stacker by itself shifts calls toward "ice" (it learns on inner logits from
models trained on 3/5 of dev and is applied to outer logits from models trained on 4/5). So F − S would mix that
recalibration cost with the weather effect. **The primary comparison is therefore F − F0.**

**Expected effect, written down first.** The earlier fusion (DINOv2-S cut to 32 PCA components + FDD) gave −0.008
[−0.024, +0.007] (`results/phase2_paired.csv`). Best case if fusion fixed every label-contradicted, unusable and genuine
error: about +0.039. Realistic: −0.005 to +0.015. The smallest detectable difference at 80% power is about **+0.016 to
+0.022** (from the dry run's CI width and the phase-2 fusion), so **the most likely outcome is "inconclusive".**

**Data.** The 1,350 dev photos. Weather from `data/interim/visit_fdd.csv` (`src/compute_fdd.py`): the nearest station
with complete Nov–Mar coverage; AFDD_net accumulated through the day before the visit's local date (d−1), and tmean_c =
(Tmax + Tmin)/2 on d−1. All 1,276 dev values are raw station days (none interpolated), so no visit-day or later
temperature is used. Limitation: the station is chosen for full-season coverage, which a real-time system could not know
in advance. The other 74 photos (59 open, 15 ice, 26 groups) keep v2's prediction in every arm. Deviation from the
report: it suggested a recent thaw-degree-day term; this plan uses tmean_c on d−1 instead, fixed now.
AFDD has been used on these photos before (phase-2 fusion, FDD baselines); tmean_c has not been modelled before.

**Model (fixed now; `src/weather_fusion.py`).** For each outer fold k:
1. Image score for the outer test photos: v2's out-of-fold logit (reproduces `p_c3` in
   `results/error_analysis_predictions.csv`; asserted).
2. Image score for the training photos: an inner out-of-fold logit, from v2's recipe refit with the four training folds
   as inner folds.
3. Stackers: logistic regression, class-balanced, C = 1.0, standardised inputs, fitted on the training photos with
   weather and applied to the test photos with weather:
   - **F0:** image logit only (reference);
   - **F:** image logit + sqrt(AFDD_net) + tmean_c (**the only candidate; no month**);
   - **FM:** image logit + month one-hot (descriptive calendar control).

**Analysis.** **Primary: F − F0** balanced accuracy, paired gage-group bootstrap (B = 2,000, seed 1), main folds, and
the two repeat fold runs; exact McNemar; exact gage-group sign test; class-balanced log loss (secondary); the smallest
detectable difference is reported. **Deployment secondary: F − S**; "F is better than v2" only if this CI is also above
0. Descriptive (main folds): F0 − S, FM − F0, F − FM; F − F0 on the month-matched subset (`mm_eval`) and on January–
February; fixed and broken photos by photo verdict, label and month; stacker coefficients per fold.

**Decision rule.** Adopt F (dev only, exploratory) only if all four hold for F − F0: CI above 0; gain ≥ +0.005; group
sign test p < 0.05 **with more groups for than against**; positive in all three fold runs. Otherwise "no gain" if the
CI's upper end is below +0.01, else "inconclusive".

**Interpretation guard.** Among photos F fixes relative to F0 that have a photo verdict, if at least half have a verdict
that contradicts the USGS label (O labelled ice, or I labelled open), F is reported as "camera plus weather predicts the
USGS ice flag", not "sees ice better". Verdicts exist for only 51 of v2's 70 dev errors and 140 of its 1,280 correct
photos, so the number of changed photos without a verdict is reported and the guard is **provisional** until those are
reviewed blind (mixed 1:1 with random unchanged photos; reviewer blind to label, prediction and arm).

**Confirmation.** None is planned: F is exploratory. If it is adopted, a dated amendment may add it to the 2026-27 plan
before any 2026-27 data is collected (weather can be fetched after the winter).

## Part B: a review flag (rule fixed on dev now; tested on winter 2026-27)

**Question.** Can the model mark a small share of photos "review" that holds most of its errors (disagreements with the
USGS record), and do neighbouring days add anything beyond the model's own uncertainty?

Dev has already been looked at for both margin and neighbour disagreement (`results/temporal_dev_descriptives.csv`, the
report's margin count), so dev numbers here are **development only**. The test is winter 2026-27: **Amendment 4** of
`docs/winter_2026_27_protocol.md`, written before any 2026-27 data exists, with the wording the experiment critic
proposed.

**Scores (fixed now; `src/review_flag.py`).** For each photo, v2's P(ice) p, and the noon frames on d−1 and d+1 (same
rules as the temporal plan):
- **M (margin):** |p − 0.5|; smaller = more doubtful.
- **MN (margin + neighbours):** any photo with a d−1 or d+1 frame on the other side of 0.5 from the photo ranks ahead
  of every photo without one; within each group, by M. MN needs d+1, so it is a **next-day** review queue.
- **MN-pre (real-time variant, descriptive):** as MN with d−1 only.

**Budget.** Flag the 8% most doubtful photos (rounded up), ranked by the score only, never by labels.

**Dev (development; descriptive):** share of errors flagged by each rule at 8% with gage-group bootstrap CIs; paired
MN − M difference (bootstrap) and exact McNemar on errors flagged by only one rule; the dev margin threshold that flags
8% (written to file, a secondary for 2026-27); failure-AUROC and AUGRC; the risk–coverage curve; error rate on
unflagged photos; share of photos with a neighbour frame; photo-verdict make-up of flagged errors and flagged correct
photos.

## Order of work
1. This plan and both scripts were reviewed by the experiment-critic agent (verdict: run with changes; all adopted) and
   are committed before Part A is run.
2. Part A is scored once. Part B's dev numbers are computed.
3. Amendment 4 and the code for 2026-27 are committed before any 2026-27 data is collected (`confirm_winter.py` refuses
   to collect before 2027-05-31).
