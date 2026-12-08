# Releasing the river-ice webcam data as a citable dataset / benchmark

Scope: whether a released dataset/benchmark strengthens the paper, which venues value it, what documentation and licensing a release needs, how to design the benchmark, and what the unlabelled frames and daily qualifiers add. Project facts used here come from `docs/results_summary.md` (1,815 labelled photos; 1,350 dev / 209 locked test on 39 gages / 256 winter 2022-23 / 108 fresh; ~11% unusable photos; AI photo verdicts not yet checked by a person; 13,882 noon frames on 74 camera-winters for the season layer). Research done 2026-12-07; 21 tool calls.

## 1. Do venues value small, well-documented environmental datasets? Which examples exist?

### Takeaway
Yes, but the venues judge different things. Data journals (Scientific Data, ESSD, Environmental Data Science "Data papers") review data quality and documentation rather than novelty or size, so a ~1,800-photo, well-validated set with a clear Earth-system variable (river ice) fits them well. NeurIPS's dataset track (renamed "Evaluations and Datasets" for 2026) judges at main-track stringency and enforces hosting + Croissant rules, so a small set needs a strong benchmark angle (site shift, label noise, temporal) to compete. The closest prior work, RIce-Net (USGS NIMS cameras, one river, CC BY data on HydroShare), shows the niche is open but not empty; a multi-site, field-note-labelled set would be clearly larger in site coverage.

### Cited Findings
**NeurIPS Datasets & Benchmarks / Evaluations & Datasets track**
- 2025 scope covers "new or carefully curated datasets, including collections built on previously available data", benchmarks, and dataset audits; private datasets cannot be contributions; review standard is as stringent as the main track; data must be available to reviewers at submission without a personal request to the PI, and "non-compliance justifies the desk rejection" — [NeurIPS 2025 D&B CFP](https://neurips.cc/Conferences/2025/CallForDatasetsBenchmarks)
- 2025 made Croissant metadata mandatory; one Croissant file per dataset, each with the dataset URL; data/code are not "supplementary" and must be final at the paper deadline — [NeurIPS 2025 D&B FAQ](https://neurips.cc/Conferences/2025/DatasetsBenchmarks-FAQ); [NeurIPS blog, Mar 2025](https://blog.neurips.cc/2025/03/10/neurips-datasets-benchmarks-raising-the-bar-for-dataset-submissions/)
- The chairs' post-conference report says the track required persistent public hosting with mandatory Croissant, and most accepted papers complied though gaps appeared in initial submissions — [NeurIPS blog, Dec 2025](https://blog.neurips.cc/2025/12/05/neurips-datasets-benchmarks-track-from-art-to-science-in-ai-evaluations/)
- An independent (non-official) count found 426 of 497 accepted 2025 D&B papers (85.7%) had a retrievable Croissant document — [Croissant Baker, arXiv 2605.15079](https://arxiv.org/pdf/2605.15079)
- For 2026 the track is the "Evaluations and Datasets Track"; same hosting rules apply when "a dataset is a key part of the contribution" — [NeurIPS 2026 hosting guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsHosting)
- Submissions may be single- or double-blind (author's choice) — [NeurIPS 2025 D&B CFP](https://neurips.cc/Conferences/2025/CallForDatasetsBenchmarks)

**Scientific Data (Nature)**
- Peer review "evaluates the technical quality of the experiments used to generate the data and the completeness of the description", not novelty/impact; Data Descriptors should not contain tests of new hypotheses or extensive new-insight analyses — [Scientific Data, For Referees](https://www.nature.com/sdata/for-referees); [Guide to Authors](https://www.nature.com/sdata/for-authors)
- Sections include Methods, Data Records, Technical Validation ("experiments or analyses that are needed to support the technical quality of the dataset"), optional Usage Notes, and Code Availability — [Data Descriptor template](https://media.nature.com/original/nature-cms/uploads/ckeditor/attachments/1175/SciData-Data_Descriptor-document_template_v3.docx); [Scientific Data blog](https://blogs.nature.com/scientificdata/2013/09/19/the-data-descriptor-making-your-data-reusable/)
- Environmental camera precedent: PhenoCam Dataset v2.0 (393 cameras, 1,783 site-years, curated with outlier detection and expert inspection) published as a Scientific Data descriptor, with data at ORNL DAAC (DOIs 10.3334/ORNLDAAC/1674, /1689) — [Seyednasrollah et al. 2019, Sci Data 6:222](https://pmc.ncbi.nlm.nih.gov/articles/PMC6805894); [ORNL DAAC PhenoCam V2](https://daac.ornl.gov/VEGETATION/guides/PhenoCam_V2.html)

**Earth System Science Data (ESSD, Copernicus)**
- Reviewers judge the data set itself as well as the paper, scoring criteria 1 (excellent) to 4 (poor); significance is most important, and uniqueness is met by "any data set on a variable supposed or suspected to reflect changes in the Earth system"; excellent/good on all principal criteria normally means acceptance — [ESSD review criteria](https://www.earth-system-science-data.net/peer_review/review_criteria.html)
- Repository must issue persistent identifiers; ESSD recommends repositories with temporary data-in-review links — [ESSD repository criteria](https://www.earth-system-science-data.net/policies/repository_criteria.html)
- A "living data" process exists for datasets that grow regularly, allowing periodic update papers; a new manuscript is likely not eligible unless the data grow and evolve on a regular basis — [ESSD living data](https://www.earth-system-science-data.net/living_data_process.html); [ESSD FAQ](https://www.earth-system-science-data.net/about/faqs.html)

**Environmental Data Science (Cambridge)**
- Has a "Data papers" type: structured documents with a short narrative and metadata describing "important and reusable environmental data sets that are publicly accessible" — [EDS Data papers](https://www.cambridge.org/core/journals/environmental-data-science/data-papers); [EDS author instructions](https://www.cambridge.org/core/journals/environmental-data-science/information/instructions-for-authors)
- All EDS articles need a 120-word impact statement; open access, with many APCs covered by Cambridge transformative agreements — [EDS preparing materials](https://cambridge.org/core/journals/environmental-data-science/information/author-instructions/preparing-your-materials)

**Climate Change AI (CCAI) workshops**
- NeurIPS 2026 "Tackling Climate Change with ML" workshop runs 11 Dec 2026 (Sydney); submissions closed 29 Aug 2026 — [CCAI NeurIPS 2026](https://www.climatechange.ai/events/neurips2026); [NeurIPS 2026 workshop page](https://neurips.cc/virtual/2026/workshop/137516)

**Example environmental camera / ice datasets**
- RIce-Net (Ayyad et al. 2025, DOI 10.1016/j.envsoft.2025.106454): binary ice classifier + segmentation on USGS NIMS camera images to produce a near-real-time ice flag; trained on Milwaukee River near Cedarburg (2023), tested on 2024 and one other station; data and weights on HydroShare under CC BY (~1.6 GB) — [USGS pubs record](https://pubs.usgs.gov/publication/70265885); [HydroShare resource](https://www.hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/)
- Photi-LakeIce: webcam images from 3 cameras, 2 lakes (St. Moritz, Sihl), 2 winters, pixel labels (water/ice/snow/clutter), released "to the research community" as a benchmark; bad-weather images discarded; cross-camera and cross-winter generalisation reported — [Prabha et al., arXiv 2002.07875](https://arxiv.org/abs/2002.07875); [ISPRS Annals 2020](https://isprs-annals.copernicus.org/articles/V-2-2020/549/2020/)
- PhenoCam snow: 184,453 daily images from 133 cameras with crowdsourced snow presence/absence labels used to train deep models — [Kosmala et al. 2018, PMC6307743](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6307743/)
- iWildCam in WILDS: camera-trap photos, domain = camera trap, train and test from disjoint camera traps (WILDS 1.0: ~130K train photos from 243 traps; OOD val/test from 32/48 traps — counts vary by version) — [WILDS, arXiv 2012.07421](https://arxiv.org/pdf/2012.07421)

### Inferences
- Best-fit venues, in order: (1) Environmental Data Science "Data paper" or Scientific Data descriptor (quality + documentation, no novelty bar); (2) ESSD if framed as a river-ice observation record (the "Earth-system variable" uniqueness clause helps), though ESSD readers will expect hydrological validation more than ML baselines; (3) CCAI workshop as a short, low-cost venue for the benchmark framing; (4) NeurIPS E&D only if the benchmark is made distinctive (site shift + noisy labels + temporal sequences), because 1,815 labelled images is small by ML standards.
- Scientific Data's "no new hypotheses" rule means the ML results paper (DINOv2 vs month baseline, Holm tests) and a data descriptor should be separate pieces, or the descriptor should keep models to "technical validation" baselines.
- The paper should cite RIce-Net and state the difference plainly: RIce-Net = one/two stations, segmentation masks; this project = ~250 gages, field-crew notes as labels, site-grouped and locked splits, four winters.

### Gaps
- Did not verify current Scientific Data / ESSD APCs or word limits (Nature submission-guidelines page redirected to a login).
- Did not confirm whether CCAI workshops have a dedicated datasets track or how they treat dataset-only submissions.
- Did not find the Photi-LakeIce download location or licence; did not find a dedicated snow-cover webcam benchmark beyond PhenoCam.
- No source found on whether reviewers explicitly favour or penalise small datasets at NeurIPS E&D; inference above is judgment.

## 2. Required documentation, licensing, URL-only release, DOI, splits

### Takeaway
Expect to write a Gebru-style datasheet, a Croissant file including the Responsible-AI (RAI) fields (required at NeurIPS 2026 and missing RAI "may constitute grounds for rejection"), a clear SPDX licence, and a persistent DOI (Zenodo gives a version DOI plus a concept DOI). USGS's own data and images are generally public domain, which permits redistribution, but no source confirmed a blanket licence for the `usgs-nims-images` bucket, so releasing keys/URLs plus a checksum manifest (and optionally a mirrored copy) is the safer, lighter option. The AI-made photo verdicts must be labelled as such in the metadata.

### Cited Findings
**Datasheets**
- Gebru et al. propose that "every dataset be accompanied with a datasheet that documents its motivation, composition, collection process, recommended uses, and so on" (CACM 64(12):86–92, 2021, DOI 10.1145/3458723); full question list in the arXiv version — [Microsoft Research page](https://www.microsoft.com/en-us/research/publication/datasheets-for-datasets/); [arXiv 1803.09010](https://arxiv.org/pdf/1803.09010)

**Croissant**
- NeurIPS 2026: core Croissant fields required (auto-generated by Dataverse/Kaggle/Hugging Face/OpenML); RAI fields also required and must be added by authors — topics include data limitations, biases, personal/sensitive info, use cases, social impact, synthetic data, source datasets and provenance; run the online validator — [NeurIPS 2026 hosting guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsHosting)
- Processed versions of existing datasets are allowed if the source licence and intended use permit; the Croissant file must describe the processing — [NeurIPS 2026 hosting guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsHosting)
- Self-hosting (Zenodo, GitHub, public cloud buckets named as storage examples) is allowed but the Croissant file must be made by hand — [NeurIPS 2026 hosting guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsHosting); [NeurIPS 2025 hosting guidelines](https://neurips.cc/Conferences/2025/DataHostingGuidelines)
- In 2025 much non-preferred hosting went to Zenodo and OSF — [NeurIPS blog, Dec 2025](https://blog.neurips.cc/2025/12/05/neurips-datasets-benchmarks-track-from-art-to-science-in-ai-evaluations/)

**Licensing**
- NeurIPS: datasets need a clear licence enabling the intended use, stated in the Croissant file, ideally an SPDX URL; open licences recommended — [NeurIPS 2026 hosting guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsHosting)
- USGS: most USGS information is public domain and may be used without restriction; exceptions are third-party images used with permission; suggested credit line "(Product/Image/Dataset) courtesy of the U.S. Geological Survey" — [USGS Crediting USGS](https://www.usgs.gov/information-policies-and-instructions/crediting-usgs); [USGS FAQ on copyright](https://www.usgs.gov/faqs/are-usgs-reportspublications-copyrighted)
- Individual USGS HIVIS camera images published on usgs.gov are marked "Public Domain" — [HIVIS Colorado River near Cameo](https://www.usgs.gov/media/images/hivis-camera-view-colorado-river-near-cameo)
- NIMS serves imagery from USGS gages "for public consumption"; API docs give example URLs under `usgs-nims-images.s3.amazonaws.com` — [NIMS overview](https://api.waterdata.usgs.gov/docs/nims/overview); [NIMS API docs](https://api.waterdata.usgs.gov/docs/nims)
- Reported scale: 1,000+ cameras (994 publicly accessible), 110+ million archived images — [USGS "1000 cameras and counting"](https://www.usgs.gov/mission-areas/water-resources/news/1000-cameras-and-counting)
- Precedent: RIce-Net released NIMS-derived images on HydroShare under CC BY — [HydroShare resource](https://www.hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/)

**DOI / versioning**
- Zenodo issues a version DOI per release and a concept DOI for all versions; cite the version DOI in methods/data-availability and the concept DOI for "the dataset" generally; concept DOI currently resolves to the newest version; Zenodo's default citation is the specific version — [Zenodo DOI versioning](https://zenodo.org/help/versioning); [The Turing Way, citable versioning](https://book.the-turing-way.org/communication/citable/citable-versioning)
- ESSD requires a repository with persistent identifiers — [ESSD repository criteria](https://www.earth-system-science-data.net/policies/repository_criteria.html)

### Inferences
- Licence choice: CC0-1.0 for the label tables and split files matches the public-domain status of the USGS sources and maximises reuse; MIT/BSD for code. If images are mirrored, label them "public domain, courtesy of the U.S. Geological Survey" rather than applying CC BY, which would add conditions USGS does not.
- URL-only release: ship a manifest (`image_key`, S3 URL, camera ID, site number, UTC timestamp, SHA-256, width/height) plus a download script that verifies hashes. Risk: NIMS keys could move or be pruned, breaking the benchmark. Mitigation: also deposit a frozen copy of the ~1,815 labelled images (small: likely well under a few GB) on Zenodo/Hugging Face; keep the ~21k unlabelled frames as URL-only if size is a concern. NeurIPS needs data "accessible to reviewers" and persistent after the conference, which a URL list alone may not satisfy if links rot.
- The Croissant RAI "synthetic data / provenance / annotation" fields are where to state that photo verdicts are Claude's (with model/version and prompt), which subset a human checked, and that USGS labels come from field-visit notes, not photo review. The 4.8–13.5% "Ice - Cover but photo shows open water" finding belongs under "limitations" and "label noise".
- Include a "do not use for" note: not a flood/ice-jam warning system; labels are visit-day snapshots.

### Gaps
- No source confirmed an explicit licence for the `usgs-nims-images` bucket as a whole; worth emailing NIMS support (contact on the NIMS docs) or citing the USGS general policy.
- Did not verify the public availability/terms of the USGS field-visit ice notes used as labels (e.g. whether they are in the public Water Data APIs or obtained another way). This matters for redistribution and must be stated in the datasheet.
- Did not fetch the Croissant 1.x spec or RAI vocabulary directly; field names should be checked against MLCommons docs before writing the file.

## 3. Benchmark design: site splits, hidden/future test, metrics, baselines

### Takeaway
The project already has the core of a credible benchmark: site-grouped folds, a locked 39-gage test held ≥10 km away, a separate unseen winter, and evidence that random splits inflate scores (0.917 vs 0.903; a photo-blind model 0.73 vs 0.50). Publishing fixed split files, a metric script (balanced accuracy with site-cluster bootstrap CIs), and baselines from "month only" to DINOv2 mirrors the iWildCam/WILDS design (disjoint camera locations). A future-winter test (2026-27) can serve as a genuinely hidden test.

### Cited Findings
- iWildCam/WILDS defines domain = camera trap and builds train and test from disjoint camera traps because models generalise poorly to new deployments (illumination, background, vegetation) — [WILDS, arXiv 2012.07421](https://arxiv.org/pdf/2012.07421)
- Photi-LakeIce reports cross-camera (~71% mIoU) and cross-winter (~69%) generalisation as distinct from in-domain (~87%), i.e. camera and winter are treated as separate shift axes — [arXiv 2002.07875](https://arxiv.org/abs/2002.07875); [Tom et al., arXiv 2010.14300](https://doi.org/10.48550/arxiv.2010.14300)
- RIce-Net tests transfer to a station not in training and evaluates against USGS-reported ice flags — [USGS pubs record](https://pubs.usgs.gov/publication/70265885)
- Project facts: random vs grouped split gap and photo-blind control; locked test 209 photos on 39 gages; ceiling vs USGS label 0.966 on the locked test, smallest detectable difference 0.042 — `docs/results_summary.md` (project file)

### Inferences
- Splits to publish: `dev_fold_{1..5}` (site-grouped, 10 km merging), `test_sites` (39 gages), `test_winter_2022_23`, `fresh_2025_26`, and a reserved `future_2026_27` held by the authors. State the rule "never tune on test" and give the number of times the locked test has already been scored.
- Metrics: primary = balanced accuracy with 95% CI by site-cluster bootstrap; secondary = ice recall, open recall, AUROC, Brier/ECE (calibration), and a "clear-photo" score against photo verdicts. Report against both the USGS label and the photo verdict, since the ceiling analysis shows label noise caps the label-based score.
- Baselines to ship: month-only, FDD, ResNet-18 probe, DINOv2-S probe (v1), DINOv2-B (v2); include seeds and exact feature-extraction code. Weak baselines that already reach 0.77 show the task is not trivial but has a seasonal prior — important to report.
- Leaderboard: a static table in the repo (or Papers with Code-style) is enough at this size; a hidden future-winter test evaluated by the authors on request avoids test overfitting. Note that with 209 test photos, differences below ~0.04 BA are not detectable — the datasheet should say so to discourage leaderboard chasing.
- Possibly frame as two tasks: (a) single-photo ice/open across new sites; (b) noisy-label evaluation (USGS label vs photo verdict).

### Gaps
- Did not find published river-ice benchmark metrics conventions beyond RIce-Net's agreement-with-USGS-flag framing.
- No source found on how dataset tracks treat author-held hidden tests (e.g. requirements for an evaluation server).

## 4. Extra value of the ~21,000 unlabelled daily frames and USGS daily discharge qualifiers

### Takeaway
Unlabelled frames from many cameras are what turned iWildCam into a semi-supervised / domain-adaptation benchmark in WILDS 2.0, so releasing them adds a second task type (semi-supervised or temporal season-state) at little cost. The daily USGS discharge qualifiers (ice-affected "e"/"Ice" codes) give a weak, independent daily label stream, which supports a temporal benchmark (ice-on/ice-off dates, daily state) and the project's existing HMM season layer.

### Cited Findings
- WILDS 2.0 added unlabelled data, including images from 3,215 extra camera traps (WCS), expanding traps 11x and examples 5x; domain-invariant, self-training and self-supervised methods showed limited success — [Extending WILDS, arXiv 2112.05090](https://arxiv.org/pdf/2112.05090)
- RIce-Net's output is a near-real-time ice flag compared against USGS-reported ice flags, i.e. USGS ice records are already used as a temporal validation target — [USGS pubs record](https://pubs.usgs.gov/publication/70265885)
- PhenoCam's value as a dataset rests on long daily image time series across many sites (1,783 site-years) — [Seyednasrollah et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6805894)
- ESSD's living-data process suits datasets that grow each year — [ESSD living data](https://www.earth-system-science-data.net/living_data_process.html)
- Project facts: season layer on 74 camera-winters / 13,882 noon frames; HMM daily BA 0.828; ice-on/off dates ~11 days from the USGS proxy; neighbouring-day frames did not improve single-photo calls — `docs/results_summary.md` (project file)

### Inferences
- Benchmark tasks the extra data enables: (1) semi-supervised / self-supervised pretraining on unlabelled frames, evaluated on the same locked site test; (2) daily ice-state sequence labelling scored against USGS qualifiers; (3) ice-on/ice-off date estimation (error in days); (4) "flag for review" / selective prediction.
- Qualifiers are a proxy, not ground truth (ice-affected discharge can lag or lead visible ice); the datasheet must say so and report the ~11-day disagreement.
- Annual additions (each new winter) make a living-data or versioned Zenodo release natural: v1.0 = winters 2022-26; v1.1 = add 2026-27 as the hidden test once scored.
- Releasing frames as URL keys keeps size small; noon-frame selection rules and timezone handling must be documented.

### Gaps
- Did not retrieve USGS documentation on the exact meaning and assignment of daily-value ice qualifiers (e.g. "Ice", "e" estimated) to cite; should be added from USGS Water Data docs.
- No source found on a published temporal river-ice camera benchmark to compare against.
