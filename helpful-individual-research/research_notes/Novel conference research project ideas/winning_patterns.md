# Patterns Behind Winning High-School ML Research Projects (2022–2026)

Research date: 2026-11-16. About 20 tool calls. Society for Science pages were the main primary sources. Several facts come from search-result summaries rather than full page reads, and they are marked that way.

## 1. What did recent top winners (ISEF, STS, NeurIPS HS track, Davidson) do with ML?

### Takeaway
Recent ML winners rarely win on model accuracy alone. They pair ML with one or more of these: (a) a large, real, under-mined scientific dataset that yields a new scientific product, such as a catalog of discoveries; (b) a custom low-cost device or data-collection pipeline; (c) a clinically or socially specific problem with an identified user; (d) a novel architecture or framework that is justified by the problem. At the very top of ISEF (2025, 2026), most grand-prize winners were not ML projects at all. ML wins most visibly in category firsts and at STS.

### Cited Findings

**Regeneron STS 2025**
- **Matteo Paz** (Pasadena HS, CA), 1st place, $250,000. He built ML algorithms (VARnet, using waveform-based methods) over about 200 billion entries of raw NEOWISE infrared data and cataloged about 1.9M potential variable objects, about 1.5M of them new. The novelty was a new scientific product (a catalog) from a public NASA dataset that was too big for prior methods. — [Society for Science STS AI blog](https://www.societyforscience.org/blog/regeneron-sts-ai-innovations/); [STS 2025 top awards](https://www.societyforscience.org/blog/regeneron-sts-top-awards-2025/). One secondary source cautions that these are *candidates*, not individually confirmed discoveries — [letsdatascience](https://letsdatascience.com/news/matteo-paz-builds-infrared-variable-object-catalog-f76ea402)
- **Allison Lee** (East Brunswick HS, NJ), STS 2025 finalist. MergeFinder, an AI model that finds galaxy mergers and identified 2,208 new potential merger sites. — [Society for Science](https://www.societyforscience.org/blog/regeneron-sts-ai-innovations/)
- **Laasya Acharya** (William Mason HS, OH), STS 2025 finalist. A drone with an onboard multimodal neural network detects crop disease in real time (87% accuracy). The novelty is hardware plus edge deployment. — [Society for Science](https://www.societyforscience.org/blog/regeneron-sts-ai-innovations/). A search summary also lists her STS project as "Reinforcement-Learning... Closed-Loop Blood Glucose Control Using Deep-Q Learning", which may be a different project or a summary error. — [STS 2025 winners](https://www.societyforscience.org/regeneron-sts/2025-sts-winners/) (not verified)
- **Prisha Bhat** (Plano East, TX), STS 2025 finalist. A custom AI model detects drought stress in rice from images non-invasively (97.3%), followed by research into resilience genes. — [Society for Science](https://www.societyforscience.org/blog/regeneron-sts-ai-innovations/)
- **Benjamin Li** (Millburn, NJ), STS 2025 finalist. An AI brain-tumor diagnosis tool that is robust to *lower-quality scans*. The novelty is robustness and accessibility, not raw accuracy. — [Society for Science](https://www.societyforscience.org/blog/regeneron-sts-ai-innovations/)
- **Elisa Zhang** (Dougherty Valley, CA), STS 2025 finalist. A multi-agent LLM framework for repairing recurring multi-location bugs, reported to beat existing tools on most metrics. — [Society for Science](https://www.societyforscience.org/blog/regeneron-sts-ai-innovations/)
- **Atreya Manaswi** (Orlando, FL), STS 2025 finalist. A solar-powered "AI-driven" trap that forecasts honeybee pest infestations with multiple linear regression. This shows that a simple model plus a real deployed sensor can reach the finals. — [Society for Science](https://www.societyforscience.org/blog/regeneron-sts-ai-innovations/)
- **Amy Xiao** (Garden City, NY), STS 2025 finalist. AlphaFold structure modeling, then drug screening, then CRISPR validation in colon cancer cells. AI is used as a tool and then validated in a wet lab. — [Society for Science](https://www.societyforscience.org/blog/regeneron-sts-ai-innovations/)

**Regeneron ISEF 2025 (category First Awards)** — [ISEF 2025 full awards](https://www.societyforscience.org/press-release/regeneron-isef-2025-full-awards/)
- **Vrishank Chandrasekhar** (Lynbrook HS, CA). OncoNote: a digital biomarker that predicts cancer survival and recurrence from *clinical notes*. 1st in Translational Medical Science, plus the Dudley R. Herschbach SIYSS top award — [TXSEF/summary](https://txsef.tamu.edu/awards/2025-isef-winners/). The novelty is an underused modality (free-text notes) applied across cancers. The page does not state the exact method.
- **Ram Sivaraman** (Acton-Boxborough, MA). HM-Detect: heart murmur detection and classification with a novel C²-LSTM architecture. 1st in Systems Software.
- **Qianheng Xu** (Millburn, NJ). StutterZero: end-to-end speech conversion that transcribes and corrects stuttered speech. 1st in Computational Biology and Bioinformatics.
- **Chinmayi Goyal** (Yorktown HS, NY). MyoAssist: an AI-based, user-driven exoskeleton control system. 1st in Robotics and Intelligent Machines.
- **Ethan Yan** (Groton School, MA). RetinAI: an AI system with a wearable headset for eye-tumor screening. 1st in Biomedical Engineering. In 2024 he also won a NeurIPS HS track award for ALLocate (below), which shows a multi-year arc of low-cost AI diagnostic hardware.
- **Kim, Prashanth, Skotnikov** (Marcus HS, TX). NeuroFlex: a low-cost, non-invasive EEG-controlled bionic leg. Gordon E. Moore Award and 1st in Biomedical Engineering. The page does not state whether ML was used.
- A Texas 4th Award in Systems Software went to Alan Chen's "AssemblyComplete: 3D Combinatorial Construction with Deep RL". — [TXSEF](https://txsef.tamu.edu/awards/2025-isef-winners/)
- The 2025 ISEF top awards (Yancopoulos, Young Scientist ×2, Barrett, Coleman) all went to non-ML chemistry, materials, and biology projects. — [ISEF 2025 full awards](https://www.societyforscience.org/press-release/regeneron-isef-2025-full-awards/)

**Regeneron ISEF 2026 (Phoenix, May 2026)** — [ISEF 2026 full awards](https://www.societyforscience.org/press-release/regeneron-isef-2026-full-awards/)
- **Eshan Vipuil** (West Shore Jr/Sr HS, FL). A multi-modal deep learning pipeline for cerebral aneurysm rupture prediction and surgical planning, explicitly labeled "Year 3". 1st in Computational Biology and Bioinformatics. Multi-year continuation is a visible pattern.
- **Michael Hua** (Cranbrook Kingswood, MI). "Decoding Light: Physics-Aware Self-Supervised AI for Low-Cost High-Fidelity Hyperspectral Imaging". 1st in Robotics and Intelligent Machines. The novelty is physics-informed self-supervision combined with cheap hardware. (A Michelle Hua from the same school received a 2023 ISEF honorable mention for multimodal Parkinson's detection; see Section 2.)
- **Suksri, Thaworn, Pongsriwat** (Prince Royal's College, Thailand). MalariaX: an AI-optomechatronic malaria detection system. 1st in Biomedical Engineering.
- The 2026 top awards went to origami/folding prediction (Kuribayashi, Yancopoulos), a math theorem, a pollutant-removing sponge, a music-therapy device, the Moore Award to Evan Budz (an underwater robot, which an older Regeneron PDF describes as an AI imaging robot for microplastics), and plastic sorting. — [Science News Explores](https://www.snexplores.org/article/2026-regeneron-isef-winners-origami); [Youth Science Canada](https://youthscience.ca/team-canada-isef-2026-awards/); [Regeneron release](https://investor.regeneron.com/news-releases/news-release-details/next-generation-scientific-leaders-awarded-more-7-million-2026)
- 1,725 finalists from 65 countries/territories competed in 2026. — [search summary of Regeneron/Society releases](https://www.societyforscience.org/regeneron-isef-2026-media-kit/)

**NeurIPS 2024 High School Projects track (the first such track)** — [NeurIPS blog results](https://blog.neurips.cc/2024/11/18/announcing-the-neurips-high-school-projects-results/); [Call](https://neurips.cc/Conferences/2024/CallforHighSchoolProjects)
- The theme was ML for social impact. Work had to be done wholly by the HS student authors. There were 330 submissions, 21 spotlights, and 4 award winners. No archival proceedings were published.
- Award winners:
  - Ethan Yan, *ALLocate*: a CNN region filter plus YOLOv8 for leukemia localization in bone-marrow smears, with a 3D-printed Arduino microscope scanner.
  - Roshan and Yuvraj Taneja: satellite-image classification over 10,000 hand-selected samples to place rainwater harvesting units for Maasai communities.
  - Weichen Huang (Ireland), *AutoBIND*: contrastive multimodal learning with adaptive graph construction, evaluated on Alzheimer's detection. This is a methods novelty.
  - Los Alamos HS team, *PumaGuard*: an Xception classifier on trail-camera images (91% validation) used to protect livestock locally.
- Health spotlights included TB diagnosis from recorded coughs (Sherry Dong), ViT models for diabetic retinopathy (Rhea Shah, IMSA), graph-in-graph GNNs on rs-fMRI (China), multimodal ASD behavior analysis, and Doppler-to-B-mode ultrasound generation.

**Davidson Fellows**
- **Ashley Malkin**, 2024 Davidson Fellow (Greenwich, CT). Built GlymDS (a new glymphatic-specific database) and GlymRx (ML with three customized models) to predict drug–gene interactions. It flagged drugs never before linked to the glymphatic system as candidates for Alzheimer's and Parkinson's. The novelty is a curated new dataset plus a repurposing framing. — [Davidson profile](https://www.davidsongifted.org/gifted-programs/fellows-scholarship/fellows/current-and-past-fellows/2024-fellows/2024-davidson-fellow-ashley-malkin/)

**Other conference acceptances (self-reported or school-reported, not verified against proceedings)**
- An HS student had a paper at the NeurIPS 2025 Regulatable ML workshop, co-authored with and mentored by a Stanford researcher. Another HS student had a NeurIPS 2025 SpaVLE workshop paper. A Purdue-mentored HS student (Eddie Zhang, Harker) had a paper accepted at ACIVS with Springer LNCS. A CVPR 2026 first author was a 17-year-old from China. — [Sammamish Independent](https://sammamishindependent.com/2026/01/skyline-student-presents-research-at-international-ai-conference/); [Army and Navy Academy](https://www.armyandnavyacademy.org/?p=82530); [Purdue IE](https://engineering.purdue.edu/IE/news/2025/ai-acivs-zhang-wachs); [besthub](https://www.besthub.dev/articles/a-17-year-old-high-schooler-becomes-first-author-on-a-cvpr-paper-33ebdea5d48b)

### Inferences
- Recurring winning moves:
  1. **Scale or under-mining**: apply ML to a huge public scientific archive that no one has fully exploited (Paz, Lee) and produce a *new artifact* (a catalog, database, or candidate list), not just an accuracy number.
  2. **Cheap device plus ML**: 3D-printed scanners, drones, headsets, EEG, and wearables (Yan, Acharya, MalariaX, Hua, NeuroFlex). This lands best in Biomedical Engineering and Robotics.
  3. **An underused modality for a known disease**: clinical notes (OncoNote), coughs (TB), stuttered speech, heart sounds.
  4. **Robustness and accessibility framing**: low-quality scans, low-resource settings.
  5. **Multi-year depth**: "Year 3" projects, and the same student winning across venues.
- Pure "trained a CNN on a Kaggle set and got 97%" projects are absent from the top lists. Where simple models win (Manaswi, PumaGuard), the differentiator is real deployment and self-collected data.
- At ISEF's very top tier, ML alone rarely wins. Category firsts in SOFT, CBIO, ROBO, BMED, and TMED are the realistic ceiling for a strong ML project, and STS (a research paper competition) seems friendlier to computational work.

### Gaps
- I did not retrieve the 2024 ISEF category-first list in detail, Systems Software or Translational Medical Science for 2026 (the page was truncated), JSHS results, or 2025/2026 Davidson Fellows.
- The exact methods for OncoNote, StutterZero, and RetinAI are not stated on the awards pages. The abstracts at abstracts.societyforscience.org would give them.
- Older (pre-2022) eras, Siemens and Google Science Fair, were not researched in this pass.

## 2. High-school Parkinson's disease ML projects

### Takeaway
Student Parkinson's ML projects are common, which makes the topic crowded. Voice and spiral drawings from standard public datasets are the most saturated. Projects that stood out added a new modality (face video, phone calls), a self-built device (a 3D-printed IMU wristband), multimodal fusion with severity estimation, or a link to a real clinical lab. Even those tended to win mid-tier ISEF awards (4th, honorable mention) rather than top prizes.

### Cited Findings
- **Michelle Hua** (Cranbrook Kingswood, MI). Regeneron ISEF 2023 honorable mention for a multimodal ML method to detect PD *and assess severity*. — [Society for Science 2023 special awards](https://www.societyforscience.org/press-release/regeneron-isef-2023-special-awards-winners/) (from a search summary)
- **Shreyas Kar** (duPont Manual HS, KY). *NextCare*: an ISEF project (year not shown on the abstract; likely pre-2022) that combined a 30-second sustained-vowel voice classifier (claimed 97.29%, "5 years before existing methods"), a 3D-printed wrist IMU that quantifies rest, postural, and kinetic tremor against UPDRS, and a mobile app for neurologists. It won an ISEF Fourth Award ($500) and an FIT full-tuition scholarship. — [ISEF abstract PDF](https://abstracts.societyforscience.org/Home/PrintPdf/20667). Caution: the "5 years earlier" and "17.4% better than clinical" claims are the kind of unvalidated overclaims that judges and reviewers probe.
- **Koushik Sridhar** (Ardrey Kell HS, NC). *AzureVoice*: an Android app that analyzes voice with neural networks. ISEF special award (Oracle Academy, $5,000). Year not confirmed. — [ISEF abstract](https://abstracts.societyforscience.org/Home/PrintPdf/16174) (from a search snippet)
- **Anu Iyer** (Little Rock Central HS, AR, roughly 2021–22). A voice-based ML tool that reportedly raised accuracy from below 90% to about 96%, detecting PD from a short phone call. Published in the *Journal of Student Research* (Nov 2021). Qualified for ISEF and joined a UAMS biomedical informatics research team. As a Georgia Tech undergrad (2024) she led a PD research study. — [UAMS](https://medicine.uams.edu/dbmi/dept-news/high-school-student-earns-spot-on-uams-research-team/); [Georgia Tech (redirected; full page not retrieved)](https://research.gatech.edu/undergraduate-anu-iyer-leads-parkinsons-research-study). The pathway is a science-fair project, then a university lab affiliation, then continued research.
- **Erin Smith** (Shawnee Mission West, KS; **pre-2022, ~2017**). *FacePrint*: facial-expression markers for early PD. She partnered with the Michael J. Fox Foundation, won a $10K #BuiltByGirls prize, and attended RSI. Her novelty was a new modality (facial micro-expressions in video). — [KCUR 2017](https://www.kcur.org/show/up-to-date/2017-06-14/lenexa-teens-tech-tool-could-identify-early-symptoms-of-parkinsons); [Science of Parkinson's](https://scienceofparkinsons.com/2018/07/05/bighero6/)
- Emerald HS (CA) juniors won 1st in a Congressional App Challenge district for an AI app that flags early PD symptoms. This is an app-competition tier, not research. — [Danville San Ramon](https://www.danvillesanramon.com/?p=432197) (from a search summary)
- In 2026, a Parkinson's-related *protein design* project (in silico replacement α-synuclein variants; Telikepalli and Nelluri, College Park HS, TX) won 4th in Computational Biology at ISEF. — [ISEF 2026 full awards](https://www.societyforscience.org/press-release/regeneron-isef-2026-full-awards/)
- PPMI (Parkinson's Progression Markers Initiative) data is being used by academic groups to predict fast motor and cognitive decline. They note the models need further validation before clinical use. PPMI is an access-controlled but obtainable dataset, more serious than UCI voice sets. — [U Miami 2026](https://news.miami.edu/as/stories/2026/09/can-ai-models-identify-parkinsons-patients-at-risk-for-faster-decline.html)

### Inferences
- Voice-only PD detection on the classic small public voice datasets is saturated, and those datasets have many recordings per subject. Without subject-level splits, reported 95–97% accuracies are likely inflated by leakage. (This is my inference from general ML practice, not from a source retrieved here.)
- More defensible PD angles for a laptop-only student: *progression or severity prediction* (UPDRS regression) rather than binary diagnosis, longitudinal data (PPMI), cross-dataset external validation, calibration and uncertainty, fairness across sex and language, and a novel cheap sensor such as a phone IMU or keyboard timing.

### Gaps
- I could not confirm ISEF years for NextCare and AzureVoice, or details of Michelle Hua's 2023 method.
- I found no HS PD project with a peer-reviewed conference (non-student-journal) acceptance in this pass.
- Retinal-imaging and typing-dynamics HS PD projects were not found.

## 3. What ISEF/STS judges reward and common pitfalls

### Takeaway
ISEF scoring is 100 points. 35 of them are presentation, and 25 of those are the interview, where judges probe understanding, limitations, independence, and impact. Creativity and impact are worth 20 points but are judged on outcomes and analysis, not polish. Rigor (controls, sufficient data, reproducibility, appropriate statistics) is worth 35 combined.

### Cited Findings
- Official ISEF Grand Award science rubric:
  - Research Question, 10 points: clear purpose, contribution to the field, testable.
  - Design and Methodology, 15 points: variables and controls.
  - Execution, 20 points: systematic data collection, reproducibility, appropriate math and statistics, *sufficient data to support conclusions*.
  - Creativity and Potential Impact, 20 points.
  - Presentation, 35 points: poster 10, interview 25 (understanding, *limitations*, *degree of independence*, impact, future research).
  - The engineering rubric replaces the first two items with a practical need, criteria and constraints, and alternatives explored with a prototype, and Execution becomes testing under multiple conditions or trials.
  - Source: [Society for Science Grand Award criteria](https://www.societyforscience.org/isef/grand-award/criteria/)
- Judges must determine "the degree of independence of the finalist" for work at a research facility (documented on Form 1C). For home or school projects they determine whether mentoring was received. Judges are told to "place emphasis on research outcomes and analysis" when scoring creativity and impact. — [Society for Science criteria](https://www.societyforscience.org/isef/grand-award/criteria/)
- The NeurIPS HS track required work "wholly performed" by student authors, with a school enrollment letter. — [NeurIPS call](https://neurips.cc/Conferences/2024/CallforHighSchoolProjects)
- Critics of the NeurIPS HS track on r/MachineLearning saw it as feeding an admissions arms race. — [Reddit thread (informal)](https://reddit.rtrace.io/r/MachineLearning/comments/1c1zesl/news_neurips_2024_adds_a_new_paper_track_for_high/)

### Inferences
- Pitfalls the rubric directly penalizes in ML projects:
  - Accuracy claims with no baseline or control (Design).
  - Tiny datasets with leakage, such as random rather than subject- or site-level splits (Execution: "sufficient data", "reproducible").
  - No external validation set.
  - Inability to explain limitations in the interview.
  - Overclaiming clinical impact.
- A student with careful grouped cross-validation, baselines, and ablations directly maps to the 35 points for Design and Execution. Explicitly discussing leakage and calibration is a differentiator in the interview.

### Gaps
- I found no published STS judge statements in this pass. STS is judged on a written research report plus interviews. I also found no official Society for Science list of "common pitfalls".

## 4. How admissions officers view HS research and what signals legitimacy

### Takeaway
Admissions offices know about a paid research-and-publication industry and discount unverified publications. The strongest legitimacy signals are a credible mentor's recommendation, competitive merit-based recognition (ISEF, STS, a selective program like RSI), and peer-reviewed or juried venues, not pay-to-publish student journals.

### Cited Findings
- ProPublica / Chronicle (May 18, 2023) reported at least 20 paid programs serving at least 12,000 students a year at $2,500–$10,000+ (Scholar Launch, Lumiere, Polygence, Athena, Pioneer). Problems included preprints passed off as publications, journals tied to the services, weak peer review, paid fast-track review, and inflated mentor credentials. Journals named include the Journal of Student Research, the International Journal of High School Research, and Scholarly Review. — [ProPublica](https://www.propublica.org/article/college-high-school-research-peer-review-publications)
- MIT Dean Stuart Schmill acknowledged that research is "not offered equitably". MIT pays more attention to the *mentor's recommendation* than to the paper. — [ProPublica](https://www.propublica.org/article/college-high-school-research-peer-review-publications)
- Former Stanford officer Jon Reider said first readers "can't tell if a paper in the sciences means anything". First reads often take 10 minutes or less. An anonymous Ivy officer called the trend a "fast-growing epidemic". — [ProPublica](https://www.propublica.org/article/college-high-school-research-peer-review-publications)
- Pioneer Academics was described as relatively rigorous: a 37% acceptance rate, and it never promises publication. — [ProPublica](https://www.propublica.org/article/college-high-school-research-peer-review-publications)
- RSI admits roughly 80–100 of about 3,000 applicants. — [search summary of consultancy sources, e.g. Lumiere](https://www.lumiere-education.com/post/the-ultimate-guide-to-getting-into-research-science-institute-rsi) (a secondary, interested source)
- Consultancies themselves say STEM mentorship now "makes committees squint". — [Admissionado](https://admissionado.com/blog/college/the-research-arms-race-why-stem-mentorship-now-makes-committees-squint/) (an interested source)

### Inferences
- Legitimacy signals, ranked:
  1. Juried, competitive results such as ISEF or STS placement, or a NeurIPS HS award or spotlight.
  2. A recommendation from a real mentor who can attest to independence.
  3. Public code and data with reproducible results.
  4. A peer-reviewed workshop or conference paper.
  5. A student-journal publication, which is weakest and sometimes negative.
- The Anu Iyer arc (fair project, then a university lab, then an undergraduate lead) shows how legitimacy compounds.

### Gaps
- I did not retrieve a direct MIT admissions blog post. The MIT stance above comes via ProPublica. I also did not get NYT, WSJ, or Inside Higher Ed coverage in this pass.

## 5. Role of mentors, labs, open datasets, and laptop-only feasibility

### Takeaway
Many winners have lab or mentor ties. ISEF requires disclosing them, and judges score independence. But several winning ML projects ran on public data and commodity compute: NEOWISE for Paz, satellite imagery, trail cameras, public medical images. A laptop or Colab project can be competitive if it produces a new artifact or a rigorous validation, or if it pairs with cheap self-collected data.

### Cited Findings
- Paz used public NASA WISE/NEOWISE data (about 10 years, 190B+ entries). — [Society for Science](https://www.societyforscience.org/blog/regeneron-sts-ai-innovations/)
- Award winners in the NeurIPS HS track used hand-curated satellite samples, self-collected trail-camera images, and a self-built $-cheap microscope, all under a "wholly student" rule. — [NeurIPS blog](https://blog.neurips.cc/2024/11/18/announcing-the-neurips-high-school-projects-results/)
- Malkin built her own curated database (GlymDS) from existing sources. — [Davidson](https://www.davidsongifted.org/gifted-programs/fellows-scholarship/fellows/current-and-past-fellows/2024-fellows/2024-davidson-fellow-ashley-malkin/)
- One STS finalist (Lipkovitz) openly described using perplexity.ai for literature search and AI tools for debugging. Tool use is disclosed, not hidden. — [Society for Science](https://www.societyforscience.org/blog/regeneron-sts-ai-innovations/)
- Conference-accepted HS papers often have grad-student or faculty co-authors and mentors (the NeurIPS 2025 workshop student, the Purdue ACIVS student). — [Sammamish Independent](https://sammamishindependent.com/2026/01/skyline-student-presents-research-at-international-ai-conference/); [Purdue](https://engineering.purdue.edu/IE/news/2025/ai-acivs-zhang-wachs)

### Inferences
- A laptop-friendly recipe:
  1. Pick a large public, credentialed, or under-used dataset (PPMI, PhysioNet, NASA archives, mPower).
  2. Define a question beyond binary accuracy: progression, robustness, external validity, new candidates.
  3. Use subject- or site-grouped CV plus an untouched external test set, with baselines and ablations.
  4. Release code.
  5. Optionally add a cheap self-collected component (phone sensors).
  6. Get one domain expert, such as a neurologist or professor, to review or advise, and disclose it honestly.
- Credentialed datasets (PPMI, MIMIC) require data-use agreements and sometimes CITI training. Minors may need a sponsor. Collecting human data yourself triggers ISEF IRB rules. (This is an inference. I did not verify specific ISEF human-subjects rules in this pass.)

### Gaps
- I did not verify ISEF human-subjects and IRB rules for self-collected voice or wearable data, PPMI access rules for minors, or Colab compute norms among winners.
