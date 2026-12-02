# Venues, novelty bar and evidence standards for an applied river-ice webcam CV method paper

Scope note: research run 2026-12-02. About 26 search/fetch calls. Several primary pages (ScienceDirect, USGS Pubs, Elsevier guide for authors) returned HTTP 403, so some journal-level details are listed under Gaps instead of being guessed. "Inferences" are my reasoning, not sourced facts.

## Q1. Venues and their bars (2025-2027 cycles)

### Takeaway
The best fit for "known ML adapted to a new environmental problem, with a twist" is the Climate Change AI (CCAI) "Tackling Climate Change with ML" workshop Papers track (4 pages; it states that methods need not be new to ML if the setting is new). The next steps up are the WACV Applications track (reviewers are told not to reject for lack of algorithmic novelty) and the domain journals: Environmental Modelling & Software, where RIce-Net appeared, and AMS AIES, which takes both applications and method development. CVPR EarthVision is for overhead remote-sensing imagery, so it fits ground webcams poorly.

### Cited Findings
**Climate Change AI workshops (NeurIPS/ICLR/ICML)**
- NeurIPS 2025 CCAI workshop had three tracks: Papers, Proposals, Tutorials. Papers were capped at 4 pages and Proposals at 3; references don't count, and appendices are "read at the discretion of the reviewers." — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025)
- Papers track = "Work that is in progress, published, and/or deployed." It needs "experimental or theoretical validation of the method presented" and must say "what gap the method fills." — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025)
- Key novelty rule: "Algorithms need not be novel from a machine learning perspective if they are applied in a novel setting." Authors must also show a "pathway to climate impact." — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025)
- Proposals track = "Early-stage work and detailed descriptions of ideas for future work," with preliminary results optional, but "Proposals will be subject to a very high standard of review." — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025)
- Tutorials track = executable notebooks judged on "potential impact, pedagogical value, and usability," as well as clarity and code quality. — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025)
- NeurIPS 2025 papers/proposals were due about Aug 20-22, 2025 via CMT. The workshop was Dec 7, 2025 in San Diego (hybrid). — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025)
- NeurIPS 2026 CCAI: theme "Fostering Ground-Up Innovation in AI and Climate." It favours community-led datasets, open-source tools and interdisciplinary collaborations. Length is "3 or 4 pages." Deadlines: abstract Aug 29, 2026 (extended), full submission Aug 29, 2026, reciprocal reviews Sep 15, decisions Sep 29, workshop Dec 11, 2026 (Sydney). — [CCAI NeurIPS 2026](https://www.climatechange.ai/events/neurips2026); [NeurIPS 2026 virtual page](https://neurips.cc/virtual/2026/workshop/137516)
- NeurIPS 2026 also has a mentorship program, with applications due Aug 1, extended to Aug 5, 2026. Mentees are encouraged to submit "a Paper or Proposal." Non-ML fields are welcomed ("Yes, absolutely!"), but authors should explain the domain for an ML audience. — [CCAI NeurIPS 2026](https://www.climatechange.ai/events/neurips2026)
- Prior-publication policy: work already published at ML venues "is likely not eligible." Work from non-ML venues may be eligible. A previously accepted CCAI paper must have "changed or matured substantively" to come back. Authors with two or more prior CCAI acceptances must supply a reciprocal reviewer. — [CCAI NeurIPS 2026](https://www.climatechange.ai/events/neurips2026)
- Earlier editions ran at ICLR 2023/2024/2025 and NeurIPS 2019-2025, and accepted papers are listed per event. — [CCAI ICLR 2025](https://climatechange.ai/events/iclr2025); [CCAI papers index](https://www.climatechange.ai/papers)
- Cambridge's Environmental Data Science has run a "Tackling Climate Change with Machine Learning" call for papers tied to CCAI, a possible journal route after the workshop. — [EDS call](https://www.cambridge.org/core/journals/environmental-data-science/announcements/call-for-papers/call-for-papers-tackling-climate-change-with-machine-learning)

**WACV Applications track**
- WACV 2027: Applications papers are judged on "systems-level innovation, novelty of the domain and comparative assessment." Algorithms papers are judged on "algorithmic novelty and quantified evaluation against current, alternative approaches." — [WACV 2027 CFP](https://wacv.thecvf.com/Conferences/2027/CallForPapers)
- WACV 2027 deadlines: Round 1 paper due June 26, 2026 (final decisions Oct 9). Round 2 paper due Aug 28, 2026. Camera-ready Nov 2, 2026. — [WACV 2027 CFP](https://wacv.thecvf.com/Conferences/2027/CallForPapers)
- WACV 2026 reviewer guidelines: application papers "should not be evaluated solely on the basis of algorithmic novelty"; it is "okay not to have it"; reviewers should "embrace novel, brave applications and concepts, even if they have not been tested on many datasets"; and not beating SOTA accuracy is not grounds for rejection "by itself." — [WACV 2026 Reviewer Guidelines](https://wacv.thecvf.com/Conferences/2026/ReviewerGuidelines)
- WACV Area Chair guidance warns that some reviewers have recommended rejecting application papers for lacking algorithmic novelty, and tells ACs to remind them of the criteria. This is a known risk of the track. — [WACV 2026 AC Guidelines](https://wacv.thecvf.com/Conferences/2026/AreaChairGuidelines) (via search snippet)

**CVPR workshops**
- EarthVision's full name is "Large Scale Computer Vision for Remote Sensing Imagery." The 2026 edition was June 4, 2026 in Denver, with papers in CVF open-access workshop proceedings. — [CVF EarthVision 2026](https://openaccess.thecvf.com/CVPR2026_workshops/EarthVision); [GRSS EarthVision 2026](https://www.grss-ieee.org/events/earthvision-2026/)
- EarthVision 2024 asked for "anonymous, 8-page (references excluded)" submissions. CVPR 2026 requires workshops with proceedings to follow CVPR style, length and camera-ready rules. — [EarthVision 2024](https://www.grss-ieee.org/?p=5677); [CVPR 2026 Call for Workshops](https://cvpr.thecvf.com/Conferences/2026/CallForWorkshops)
- A CV4EO workshop has been held at WACV (ORNL GeoAI call for papers). — [CV4EO-WACV CFP](https://geoai.ornl.gov/cv4eo-wacv/?p=42)
- Camera-trap/ecology workshops are accepting foundation-model applications. For example, a March 2026 arXiv workshop paper paired low-cost camera traps with visual foundation models for plant phenology. — [arXiv 2603.07817](https://arxiv.org/pdf/2603.07817)

**Journals**
- AIES (AMS) covers "development and application of methods" in AI/ML, data science and statistics for meteorology, hydrology, climate, etc. Article limit is 7,500 words. A "Lessons Learned" type is capped at 3,000 words and 3 figures/tables. — [AIES scope](https://ametsoc.org/ams/publications/journals/artificial-intelligence-for-the-earth-systems)
- AIES was founded partly because other AMS journals "primarily publish applications of AI/ML and statistics, rather than the development of novel methodologies." It therefore welcomes both. — [AMS new journal announcement](https://ametsoc.org/index.cfm/ams/publications/journals/new-journal-announcement)
- Conflict: one AMS page gives AIES "up to 5000 words" instead of 7,500. Check current guidance. — [AMS AIES page](https://ametsoc.org/ams/index.cfm/publications/journals/artificial-intelligence-for-the-earth-systems)
- Environmental Data Science (Cambridge) describes "Application papers" ("tackling a real-world problem ... enabled by data science") and "Methods papers" ("Novel data science methodology inspired by an environmental problem ... demonstrated in one or more environmental applications"). The current article-type list on the instructions page shows data, survey and position papers, so check which labels are live. — [EDS instructions](https://www.cambridge.org/core/journals/environmental-data-science/information/instructions-for-authors); [EDS preparing materials](https://cambridge.org/core/journals/environmental-data-science/information/author-instructions/preparing-your-materials)
- Environmental Modelling & Software published RIce-Net (vol. 190, art. 106454, 2025), the most direct precedent for this exact problem. — [Stevens record](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/)
- EMS scope (secondary sources) "especially welcome[s] papers that focus on the evaluation and application of environmental software." It asks for quantitative backing of usability/reliability/validation and clear licensing/open-source statements. — [environmental-expert EMS listing](https://www.environmental-expert.com/magazines/environmental-modelling-software-3626) (secondary; official Elsevier guide returned 403)
- Cold Regions Science and Technology has published several camera-based river-ice CV papers (2021-2026; see Q4). It is a natural domain venue. — [CRST 2024 oblique photography](https://www.sciencedirect.com/science/article/abs/pii/S0165232X24001848); [CRST 2022 public camera](https://www.sciencedirect.com/science/article/abs/pii/S0165232X22002555)

**High-school-friendly options**
- JEI (Journal of Emerging Investigators) publishes original research by grade 6-12 students. Reviewers are PhD candidates and advanced investigators. A teacher or mentor is listed last. A strict template applies, and meeting it "does not guarantee acceptance." — [JEI Submission Guide](https://emerginginvestigators.org/submissions/guidelines); [JEI author eligibility](https://emerginginvestigators.org/submissions/author-eligibility)
- Fee conflict: a third-party listing says $49 submission fee (waivers available), but a 2021 Scholarly Kitchen post called JEI no-fee. Verify. — [Polygence blog](https://www.polygence.org/blog/guide-publishing-research-journal-emerging-investigators); [Scholarly Kitchen 2021](https://scholarlykitchen.sspnet.org/2021/10/26/guest-post-empowering-young-scientists-through-publication-10-years-of-the-journal-of-emerging-investigators/)

### Inferences
- **Tiering for this project:** (1) CCAI NeurIPS/ICLR Papers track, the realistic first target, since it is non-ML-novel friendly, 4 pages and offers mentorship. (2) A full journal paper in EMS, AIES, EDS or CRST once a method is added. (3) WACV Applications for a CV-community audience. Its bar is higher on comparative assessment and it is an 8-page-class conference paper (page limit not confirmed on fetched page).
- The Proposals track is the wrong choice: results already exist, and proposals face "a very high standard."
- The CCAI rule (work published at ML venues is "likely not eligible") means the order matters. Do CCAI first, then a journal. Going the other way may be allowed (a non-ML venue first), but verify with organizers.
- EarthVision is a stretch because its framing is overhead remote sensing. A ground-camera paper would need to argue the link, for example "ground truth for satellite ice products."
- A CCAI workshop paper (4 pages, workshop) and a JEI paper target different audiences. Check each venue's dual-publication rules before using both.

### Gaps
- No acceptance rates found for any CCAI edition (searched; not on event pages).
- Whether CCAI papers are archival vs non-archival was not stated on the 2025/2026 pages.
- ICML 2026 / ICLR 2026 CCAI editions: not verified whether they ran.
- WACV page limit and acceptance rate: not on the fetched CFP page.
- Remote Sensing (MDPI), Water Resources Research, CRST author guidelines: not fetched. Their novelty bars and fees are unverified.
- Regeneron STS: no source fetched. Eligibility (seniors), report format and deadlines must be checked on societyforscience.org.
- arXiv: no source fetched on first-time submitter endorsement rules for cs.CV / eess.IV. Check arxiv.org/help/endorsement.
- CV4Animals is out of scope (animal imagery). Not researched further.

## Q2. Accepted "known ML method + new environmental problem + twist" examples: what made the contribution count?

### Takeaway
At CCAI, the contribution counts when the paper shows (a) a new setting or data source, (b) a reliability/uncertainty or label-efficiency angle on top of an off-the-shelf model, and (c) a clear pathway to climate impact. Recent accepted examples include reliability-aware foundation models and fine-tuned geospatial foundation models. No webcam river/lake-ice CCAI paper turned up in the portion of the index I could read.

### Cited Findings
- CCAI's own rule: algorithms "need not be novel from a machine learning perspective if they are applied in a novel setting," but must fill a stated gap and show validation and an impact pathway. — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025)
- NeurIPS 2025 CCAI accepted "SHRUG-FM: Reliability-Aware Foundation Models for Earth Observation." The twist is reliability/abstention on top of existing foundation models for burn scars. — [CCAI papers index](https://www.climatechange.ai/papers) (path /papers/neurips2025/41)
- NeurIPS 2025 CCAI accepted "Detection and Simulation of Urban Heat Islands Using a Fine-Tuned Geospatial Foundation Model..." (/papers/neurips2025/50) and "AI-based Waste Mapping for Addressing Climate-Exacerbated Flood Risk" (aerial and street-view imagery; /papers/neurips2025/6). — [CCAI papers index](https://www.climatechange.ai/papers)
- NeurIPS 2025 CCAI accepted "Bugs in Citizen-Science Data: Robust Biodiversity AI Begins with Clean Images" (data-quality angle; /papers/neurips2025/4) and "Understanding Ice Crystal Habit Diversity with Self-Supervised Learning" (/papers/neurips2025/44). — [CCAI papers index](https://www.climatechange.ai/papers)
- Outside CCAI, a 2026 camera-trap phenology workshop paper argued its value as event-driven sampling with "greater temporal precision" than NEON biweekly field observations. The selling point is a new capability versus the existing monitoring product, not accuracy. — [arXiv 2603.07817](https://arxiv.org/pdf/2603.07817)
- ETH lake-ice webcam work counted as a contribution through a new benchmark (Photi-LakeIce), generalisation across cameras and winters, and first results on crowd-sourced images, plus a modest architecture variant (Deep-U-Lab). — [Prabha et al. 2020, arXiv 2002.07875](https://arxiv.org/abs/2002.07875); [ISPRS Annals V-2-2020](https://isprs-annals.copernicus.org/articles/V-2-2020/549/2020/)

### Inferences
- The recurring pattern is: off-the-shelf backbone + a domain-specific twist (reliability/abstention, weak labels, new sensor, new benchmark) + an operational comparison with the incumbent monitoring product. This project's existing conformal + LTT review flag and HMM daily record already match the SHRUG-FM-style "reliability" twist.
- Of the candidate methods, temporal latent-state weak supervision with noisy witnesses (crew notes + USGS daily qualifiers) is the most "domain-twisted." It uses a data structure that only exists in this setting, which is what CCAI and WACV-Applications reviewers reward. Attention-MIL or VLM prompt fusion are generic and would read as "tried another backbone head."

### Gaps
- Could not read the full CCAI index (684k characters; only the first 100k parsed), so 2023-2024 webcam/snow/flood/camera-trap examples were not enumerated. A follow-up could fetch https://www.climatechange.ai/papers with offsets or search per-year pages.
- Reviewer comments on accepted CCAI papers are not public, so "what made it count" is inferred from the call text plus the titles.

## Q3. What evidence do reviewers expect for a method claim?

### Takeaway
Applied-CV reviewers expect a comparative assessment against the strongest simple baseline, honest generalisation splits, and reproducibility. Applications reviewers at WACV are explicitly told not to demand SOTA accuracy. REFORMS (Science Advances 2024) is a citable checklist for ML-based-science papers, covering leakage, splits, reproducibility and reporting.

### Cited Findings
- WACV Applications: "comparative assessment" is a core criterion. Algorithms papers need "quantified evaluation against current, alternative approaches." Failing to exceed SOTA accuracy is not grounds for rejection "by itself." — [WACV 2026 Reviewer Guidelines](https://wacv.thecvf.com/Conferences/2026/ReviewerGuidelines); [WACV 2027 CFP](https://wacv.thecvf.com/Conferences/2027/CallForPapers)
- CCAI Papers: must include "experimental or theoretical validation" and state "what gap the method fills." Datasets should be documented for provenance and contents. — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025)
- CCAI: essential material must not be in the appendix, which is read only at reviewer discretion. — [CCAI NeurIPS 2026](https://www.climatechange.ai/events/neurips2026)
- REFORMS: 32 items in 8 modules, built by consensus of 19 researchers. It is meant for authors, referees and journals. Module 2 asks for documented compute infrastructure and a reproduction script that generates all reported results. Authors report where each item is addressed. — [REFORMS site](https://reforms.cs.princeton.edu/); [Science Advances / PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361); [arXiv 2308.07832](https://arxiv.org/abs/2308.07832)
- EMS scope (secondary): validation/reliability should be "backed up with quantitative results," and licensing/open-source access "clearly specified." — [EMS listing](https://www.environmental-expert.com/magazines/environmental-modelling-software-3626)

### Inferences (checklist for any new-method claim in this project)
- **Baselines:** the frozen DINOv2 + logistic regression (BA 0.941) is the baseline the new method must be compared against, using the same locked test and the same 39 unseen gages. Add trivial baselines too (seasonal climatology / day-of-year prior; "copy USGS daily qualifier"). Include RIce-Net-style CNN classification if feasible.
- **Ablations:** remove each witness (crew notes only, qualifiers only), remove temporal coupling, and vary unlabeled data amount. This shows the twist is what helps.
- **Variance:** multiple seeds plus site-grouped bootstrap confidence intervals. Paired test at the gage level (for example a paired bootstrap or Wilcoxon over gages) rather than over images, since images within a gage are correlated.
- **Leakage:** site-grouped and time-blocked splits are already done. State them explicitly in REFORMS terms.
- **Compute:** report GPU/CPU hours. A frozen-backbone method is cheap, and that is a selling point for USGS deployment.
- **Release:** code + image IDs/URLs + label-derivation script. USGS images are public, so this is feasible.
- **Failure analysis:** night/glare/snow-on-lens, partial ice, freeze-up and breakup transitions. Per-gage error map.

### Gaps
- No source found giving explicit numeric expectations (number of seeds, specific statistical test) for CCAI or WACV Applications. The checklist above is inference from general practice and REFORMS.
- NeurIPS main-track paper checklist (compute, error bars) was not fetched. It is likely relevant if submitting to a NeurIPS workshop that adopts it.

## Q4. Closest existing work on river/lake ice from cameras

### Takeaway
RIce-Net (Ayyad et al., EMS 2025) is the direct competitor. It is a supervised binary classifier followed by segmentation for ice fraction, on USGS NIMS cameras, trained on 2023 images from selected stations, tested on 2024, with transfer to one held-out station. ETH lake-ice work is fully supervised pixel segmentation (DeepLab v3+ / Deep-U-Lab). Other camera-based river-ice papers (CRST 2022, 2024) are supervised classification/segmentation pipelines on one or a few cameras. None found use weak supervision from field notes, temporal latent-state models, conformal calibration, or many-gage held-out evaluation.

### Cited Findings
- RIce-Net: Ayyad, Temimi, Abdelkader, Henein, Engel, Lotspeich, Eggleston (Stevens + USGS). Environmental Modelling and Software 190, 106454 (30 May 2025), DOI 10.1016/j.envsoft.2025.106454. — [Stevens record](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/)
- RIce-Net method: a binary classifier flags ice-affected images, which are then segmented to compute ice-cover fraction and produce a near-real-time ice flag. It was trained on images from selected NIMS stations in 2023 and tested on 2024 images, with transferability tested at one station not used in training. Its flags are "well-aligned with those reported by USGS." — [Stevens record](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/); [USGS pub page](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice)
- Training data reportedly came from the Milwaukee River near Cedarburg station (USGS HIVIS/HydroShare record). Code is at github.com/stevensismart/RIce-Net. A deployment page notes that outputs are provisional. — [HydroShare resource](https://hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/); [RIce-Net project page](https://ricenet-9c7132.gitlab.io); (search summaries)
- A secondary project page claims about 94% accuracy for RIce-Net without giving the test setup. Treat as unverified. — [Frank Engel river-ice page](https://frank-engel.github.io/projects/river-ice/)
- USGS journal-name conflict: the USGS record says "Environmental Engineering & Software," and Stevens says Environmental Modelling and Software. Use the DOI. — [USGS Pubs 70265885](https://pubs.usgs.gov/publication/70265885)
- ETH lake ice (Prabha, Tom, Rothermel, Baltsavias, Leal-Taixé, Schindler, ISPRS 2020): pixel-wise semantic segmentation with DeepLab v3+ and a variant, Deep-U-Lab. About 71% IoU across cameras, about 69% across winters, about 60% on crowd-sourced images. Introduced the Photi-LakeIce dataset. — [arXiv 2002.07875](https://arxiv.org/abs/2002.07875); [ISPRS Annals](https://isprs-annals.copernicus.org/articles/V-2-2020/549/2020/)
- Earlier ETH webcam lake ice: ISPRS Annals IV-2 (2018). — [ISPRS Annals IV-2-311-2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/isprs-annals-IV-2-311-2018.pdf)
- Tom, Prabha et al. (Remote Sensing 2020) combined VIIRS/MODIS satellite data with webcams for Swiss lakes (satellite mIoU above 93%). — [arXiv 2010.14300](https://arxiv.org/abs/2010.14300v1)
- "Deep learning based river surface ice quantification using a distant and oblique-viewed public camera" (CRST, about 2022): a rooftop public camera over five freeze-up seasons, with a classification, rectification and segmentation pipeline. — [ScienceDirect S0165232X22002555](https://www.sciencedirect.com/science/article/abs/pii/S0165232X22002555)
- "River Ice Detection and Classification using Oblique Shore-based Photography" (CRST, 2024). Details not retrievable (403). — [ScienceDirect S0165232X24001848](https://www.sciencedirect.com/science/article/abs/pii/S0165232X24001848)
- IceHrNet (arXiv 2023): texture-sensitive semantic segmentation from a fixed bank-mounted camera across the ice-melting process, plus style-transfer "zero-shot" learning. — [arXiv 2310.00310](https://arxiv.org/html/2310.00310)
- Other recent river-ice DL work is mostly non-webcam: drone-image regression for frazil ice concentration (CRST 2025), Sentinel-2 YOLOv8 river-ice classification (CRST 2026), GF-2 satellite segmentation benchmark (2025), and IceMaskNet aerial photography (CRST 2021). — [CRST 2025 drone](https://www.sciencedirect.com/science/article/pii/S0165232X25002393); [CRST 2026 Sentinel-2](https://www.sciencedirect.com/science/article/pii/S0165232X26003125); [GF-2 benchmark](https://www.researchgate.net/publication/395173484_River_Ice_Fine-grained_Segmentation_A_GF-2_Satellite_Image_Dataset_and_Deep_Learning_Benchmark); [IceMaskNet](https://www.sciencedirect.com/science/article/abs/pii/S0165232X21001051)
- Review article on river-ice observation technologies (Hydrology, 2024). — [doi 10.3390/hydrology11080126](https://doi.org/10.3390/hydrology11080126)
- Two searches (one extended) found no 2025-2026 arXiv paper using foundation models on USGS webcams for river ice. — [search result summary; RIce-Net remains closest](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice)

### Inferences
- Clear differentiation from RIce-Net: (1) labels come free from field notes instead of manual annotation; (2) evaluation on 39 unseen gages instead of 1 held-out station; (3) a frozen foundation-model probe instead of trained CNN + segmentation; (4) calibrated uncertainty (conformal / LTT) and a daily HMM record checked against USGS daily qualifiers with placebo tests. Any new method should keep these differences and add one more: learning from noisy temporal witnesses.
- Because RIce-Net already compares its flags to USGS ice flags, a "daily product agrees with USGS" result alone is not new. Novelty must come from label source, scale of held-out gages, calibration, or the weak-supervision method.
- Reviewers at EMS/CRST will expect a direct comparison with RIce-Net (its code is public). Running it on the same locked test is high-value evidence.

### Gaps
- RIce-Net backbone names, station count and metrics were not retrievable (ScienceDirect/USGS 403). Read the paper or GitHub repo directly.
- Authors and details of the 2024 CRST oblique-photography paper and the 2022 public-camera paper were not retrieved.
- Search coverage of late-2026 preprints may be incomplete.

## Q5. Is "similar accuracy but new capability" an acceptable contribution?

### Takeaway
Yes, for applications venues, if framed and evidenced properly. WACV's reviewer guidelines say outright that not beating SOTA accuracy is not by itself grounds for rejection. CCAI accepts non-novel ML in novel settings with an impact pathway. The claim must then be about the capability, such as "matches the supervised probe with zero hand labels" or "calibrated coverage on unseen gages," and that capability needs its own measured evidence.

### Cited Findings
- WACV Applications: "the fact that a proposed method does not exceed the state-of-the-art accuracy" is not grounds for rejection "by itself"; algorithmic novelty is optional; judged on systems-level innovation, domain novelty, comparative assessment. — [WACV 2026 Reviewer Guidelines](https://wacv.thecvf.com/Conferences/2026/ReviewerGuidelines)
- CCAI: "Algorithms need not be novel from a machine learning perspective if they are applied in a novel setting," plus a required gap statement and climate-impact pathway. — [CCAI NeurIPS 2025](https://climatechange.ai/events/neurips2025)
- EDS "Application papers" are defined by tackling a real-world environmental problem enabled by data science, not by beating a benchmark. — [EDS preparing materials](https://cambridge.org/core/journals/environmental-data-science/information/author-instructions/preparing-your-materials)
- Accepted CCAI 2025 work such as SHRUG-FM frames its contribution as reliability-awareness of existing foundation models, not raw accuracy. — [CCAI papers index](https://www.climatechange.ai/papers)
- WACV AC guidance notes that some reviewers still reject application papers for lacking algorithmic novelty, so the framing must preempt this. — [WACV 2026 AC Guidelines](https://wacv.thecvf.com/Conferences/2026/AreaChairGuidelines)

### Inferences
- If the new method (for example, temporal weak supervision) gets BA about 0.94 with no image-level labels, or improves daily-record agreement or calibration while holding BA, that is a capability claim. Present it as a Pareto result: accuracy vs labels used / coverage / review burden.
- For a methods-type journal paper (EDS Methods, AIES), a method that adds complexity but doesn't beat the frozen probe on any axis will be a hard sell. Report it honestly as a negative result or a "Lessons Learned" piece (AIES has that type, at 3,000 words).
- Recommended single-sentence contribution template: "We show that [method] trained only on free, noisy USGS witnesses matches a supervised foundation-model probe (BA within X on 39 unseen gages) while [new capability: calibrated daily ice record / no manual labels / per-camera adaptation], at [compute]."

### Gaps
- No venue publishes a quantitative threshold for "enough improvement." This remains a reviewer judgement call.
