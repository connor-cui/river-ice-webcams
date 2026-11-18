# ISEF compliance check (2026-11-18)

<!-- AI-assisted (Claude), 2026-11-18, see ai_log.md -->

**Written by Claude for Connor and his adult sponsor.** This is not legal or SRC advice. Only the affiliated fair's
Scientific Review Committee (SRC) can rule on it. Sources are at the end; page numbers refer to the 2026-27
International Rules book.

## Bottom line
As the project stands, it has two problems that the rules treat as serious:
1. **The forms came after the experimentation.** Forms 1, 1A and 1B and the Research Plan must all be completed
   **before experimentation**. `forms/` is empty, and the data pipeline first ran on 2026-11-16 (git commit 3054f6c).
2. **An AI did the experimentation, not Connor.** Claude wrote and ran the data collection, the experiments and the
   scoring, made photo labels, wrote the analysis plans and made several research decisions (see `ai_log.md`). The
   Society for Science's Generative AI table lists several of these as "never acceptable". The rules say inappropriate
   AI use is grounds for the project to fail to qualify.

Neither problem can be fixed by editing files. Forms dated before 2026-11-16 would be false, so **never backdate a
form**. The honest options are below.

## What the rules say
| Rule | Where |
|---|---|
| Form 1 (adult sponsor) and Form 1A (student) are completed "BEFORE experimentation"; the Research Plan "must be written BEFORE experimentation"; Form 1B student and parent signatures "Must be prior to experimentation" | Rules book, forms pages (pp. 30-33) |
| AI "may be used as a project resource but must be cited"; all materials must be in the student's own words; no generative AI for the research plan, abstract, poster or citations | Rules p. 3, Eligibility 8 |
| "inappropriate use of Artificial Intelligence (AI)" is grounds for the project to fail to qualify | Rules p. 3, Ethics Statement |
| Form 2A (required for every project, any time): list every adult and the help they gave, declare AI use, say which parts of the project it touched, and attach the **AI Prompt Log with prompts and responses** | Rules p. 33-34, Form 2A |
| The research must fall within 12 continuous months, starting no earlier than January 2026 and ending by May 2027 | Rules p. 3, Eligibility 4 |
| The affiliated-fair SRC reviews every project after experimentation and before the fair, including research dates and approval dates | Rules p. 5 and p. 22 |

The Generative AI Use Table (Society for Science, Oct 2025):

| Use | Ruling |
|---|---|
| AI writes initial code | Acceptable with explicit citation of which code was AI-written, plus a prompt log |
| AI helps pick statistical tests or software tools | Acceptable with a prompt log; "interpretation of data must be done by the student researcher" |
| AI collects data | **Never acceptable** |
| AI writes the research plan, abstract, paper or poster | **Never acceptable** |
| AI produces conclusions or future steps | **Never acceptable** |
| AI provides citations or a starter bibliography | **Never acceptable** |
| AI fixes grammar and syntax in text the student wrote | Acceptable |

Affiliated fairs may set stricter rules.

## What the project record shows
| Item | Status | Risk |
|---|---|---|
| Forms 1, 1A, 1B, Research Plan | not done; data collection started 2026-11-16 | **high**: dates cannot be before experimentation |
| Code (`src/`, `notebooks/`) | written by Claude, marked in every file, logged in `ai_log.md` | acceptable if cited, with a prompt log |
| Data download, pairing, QC, cropping | run by Claude | **high**: "AI collects data" |
| Photo verdicts (`results/photo_verdicts.csv`, 764 photos) and every "photo truth" score | made by Claude | **high**: AI-made data |
| Experiments, test scoring, improvement round, error review | run by Claude, some under delegation ("do what's best") | **high**: this is the research itself |
| Analysis plans (`docs/*_protocol.md`) | written by Claude | **medium-high**: close to "AI writes the research plan" |
| Interpretation (for example "Pattern: v2 mostly makes fewer false ice calls" in `notebook.md`) | recorded by Claude | **high** if reused: interpretation must be Connor's |
| Citations in `reports/` and `research_notes/` | found by AI deep research | **high** if used as the bibliography |
| Prompt log | `ai_log.md` summarises requests; the full transcripts (prompts and responses) are in Claude Code's local session files | Form 2A needs these; remove personal information first |
| 2026-27 confirmation (after 2027-05-31) | set up | outside the ISEF 2027 window; usable only later, for example in a continuation project |

## Options (Connor and his adult sponsor decide)
**A. Ask the SRC first. This applies whatever else is chosen.** Email the affiliated fair's SRC chair and tell them the
facts plainly: an AI ran a full feasibility study before any forms existed; the student now wants to do the project
properly. Ask how to proceed and file the reply in the notebook.

**B. Restart the experimentation properly (likely what the SRC will want).** Treat everything so far as an AI-run
feasibility study and disclose it on Form 2A.
1. Read the rules, then complete Form 1, Form 1A, the Research Plan (in Connor's own words, including Data Analysis)
   and Form 1B, all dated with their real dates, before any new experimentation.
2. Connor then does the research himself. He may reuse the AI-written code with citation, but he should read and
   understand it first and run it himself. He re-collects the data, does his own photo checks (replacing Claude's
   verdicts), makes the choices, runs and scores the experiments, and interprets the results.
3. Claude's results are never presented as Connor's data. They may appear only as disclosed AI feasibility work, if
   the SRC allows that at all.
4. He finds and reads his own sources for the bibliography.

The timeline still works: regional deadlines in the plan's examples are 2027-01-10 to 2027-02-28.

**C. Don't do.** Backdate forms. Present AI-made photo labels, AI-run results or AI-written interpretation as Connor's
work. Copy AI-found citations into the bibliography.

## What Claude should do from now on (until Connor and his sponsor decide)
- **Stop** running experiments, scoring or analyses on project data, and stop making research decisions.
- **Still fine** (all logged): explaining code and methods; helping Connor debug code *he* runs; suggesting statistical
  tests or tools; grammar and syntax fixes on text Connor wrote; helping him put together the Form 2A prompt log.

## Sources
- Society for Science, International Rules 2026-2027 (book):
  https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2027/Rules/Book.pdf
- Society for Science, Rules for All Projects: https://www.societyforscience.org/isef/international-rules/rules-for-all-projects/
- Society for Science, Use of generative AI to support a research project (Oct 2025):
  https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2026/Rules/Generative-AI-Use-Table.pdf
- Project record: `docs/plan.md` (it already said forms come before the first download and the AI pilot is not
  Connor's data), `ai_log.md`, git history.
