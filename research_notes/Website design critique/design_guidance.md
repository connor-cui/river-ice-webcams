# Design guidance for a one-page, scroll-driven science-project site

Reference checklist for critiquing **River Ice** (https://river-ice-site.vercel.app, source `D:/os/30-code/river-ice-site`).
Compiled 2026-12-10. Each rule says what to check and how; sources are at the end and cited as [S#].
Most of this is guidance, not verdicts. Section 0 records facts read from the source so the critic doesn't have to
re-derive them, and section 9 has measured contrast numbers. The critic should confirm everything in a real browser.

---

## 0. What the site actually does (read from source, not yet seen live)

Page order (`src/pages/index.astro`, `src/layouts/Base.astro`):

| # | Section | Mechanics worth checking |
|---|---|---|
| 1 | **Hero** "River Ice" + one-line subtitle, over a fixed full-screen WebGL canvas (`river.ts`: 42k points desktop / 16k phone, DPR capped 1.5, starts after `load` + idle callback). "Scroll down" cue fades out after 5 s. Nav bar hidden until 50% of a screen scrolled. | Is the WebGL decorative and late enough not to hurt LCP? Is the cue enough? |
| 2 | **Journey "The problem"**: 4 chapters, one on screen at a time, pinned in a `500svh` section (`journey.ts`). Chapter 3 shows a camera "viewfinder" photo. The river freezes, then "lets go" (fades to the empty page colour) between 70% and 90% of the run. | **Snap-to-chapter**: 160 ms after scrolling stops, the page auto-scrolls (0.75 s) to the nearest chapter. That is scroll-jacking by NN/g's definition. |
| 2b | **Likely "entirely black" section**: after chapter 4 fades out (p = 0.9), about 40% of a screen of the pinned stage stays with nothing in it (`#0a0a0a` in dark mode) before the stats. Possibly also the moment the river has drained but chapter 4 is still fading. | Use section 3 below. Confirm by scrolling slowly in dark mode, desktop and phone. |
| 3 | **At a glance**: 4 stat tiles (1,815 photos; N cameras; 0.941 BA; +0.17 over month-only), with count-up animations. | Does "0.941" appear before "balanced accuracy" is explained (explained only in Results)? |
| 4 | **Live from the rivers**: 6 camera tabs, an autoplaying time-lapse of real USGS frames, pause button, scrub slider; side panel with past model scores for that camera. Says plainly that the model has *not* scored the live frames. | Autoplay pause control (WCAG 2.2.2), tab keyboard pattern, honesty of "Live". |
| 5 | **Ice map**: canvas US map, glow per camera, month radio group, "Play the winter", Model vs USGS crews toggle, zoom. Rainbow-like ramp `#1b2a6b → #2f5bff → #18d0ff → #62f06f → #ffe14d → #ff5a3c`. Screen-reader text gives monthly percentages. | Colour ramp (section 5), touch behaviour, text alternative. |
| 6 | **How well it works**: bar chart of 5 models, axis starting at 0.5 ("coin flip"), 95% intervals, the project model highlighted; 4 "checks" tiles (random-split leakage, another year, water-only crops, label audit). | Honest-results rules (section 4). |
| 7 | **How it works**: 6 method steps. Desktop: pinned and tiles slide **sideways** as you scroll down (CSS scroll-timeline). Under 1024 px: horizontal swipe row with snap. | Horizontal motion driven by vertical scroll (NN/g "don't"); method appears *after* results. |
| 8 | **What it can't tell you yet**: 4 limitation tiles. | Good: limitations exist. Check prominence. |
| 9 | **Footer**: credits (USGS photos public domain, labels), link back to the personal site. | **No link to code, data, write-up/paper, or citation anywhere in `src/*.astro`** (grep for github/paper/pdf/code: no matches). |

Other global mechanics: **Lenis** smooth scrolling on wheel (lerp 0.09, off for touch and reduced motion, `smooth.ts`);
light/dark toggle with view-transition cross-fade; scroll-driven CSS reveals (transform/clip only, so text is never
faded out); `?still` URL flag and `prefers-reduced-motion` both turn off the journey pinning, the WebGL loop and Lenis,
leaving the chapters as plain stacked text. Skip link targets `#problem`.

---

## 1. Scrollytelling: pacing, text, progress, scroll-jacking

**What good practice looks like.** The Pudding's rule is that scrollytelling *monitors* scroll and never changes it
[S5]; scroll-jacking is "generally considered bad practice" there. NN/g's usability testing found most participants
at least mildly disoriented by scrolljacking. Longer and mobile scrolljacks were worse, and some users took it for
a bug [S1]. Good references: The Pudding (e.g. *Film Dialogue* [S30]), NYT *Snow Fall* [S31], R2D3's *Visual
Introduction to Machine Learning* [S32] (a scrollytelling ML classifier explainer, the closest genre match), Google
PAIR's *Measuring Fairness* explorable [S27] (explains model errors in short steps with plain-language metric
definitions), Distill [S9].

Checkable rules:

- **SC-1 Scroll is never taken away.** No auto-scroll, snap, or "settle" after the user stops; no change to scroll
  speed or direction. *Check:* scroll to halfway between two chapters and stop. If the page moves on its own, that's
  scroll-jacking [S1][S5]. (Source: `journey.ts settle()` does this.) CSS `scroll-snap-type: y proximity` is the
  milder native alternative if snapping is kept.
- **SC-2 Smooth-scroll libraries are a cost, not a feature.** Lenis smooths the wheel only, so keyboard and
  scrollbar input behave differently from wheel input. It also adds lag on trackpads that already have momentum, and
  Thoughtworks' Radar flags accessibility risk [S11][S12][S13]. *Check:* compare wheel, trackpad, Space/PageDown and
  scrollbar drag. Do they all feel the same and land where expected? Does in-page anchor navigation still land
  correctly? Is there any way to turn it off besides OS reduced motion?
- **SC-3 One idea per screen, short steps.** A step should carry one claim: a heading and about 1–3 sentences
  (roughly 20–60 words). No numeric standard exists; this is the common practice in Pudding/NYT/PAIR pieces. *Check:*
  count the words per chapter; any chapter carrying two separate claims fails.
- **SC-4 Readers can read at their own pace.** Text tied to scroll must not move off screen before it can be read
  [S2]. *Check:* scroll at normal speed with a mouse wheel. Is each chapter fully opaque and still for at least about
  half a screen of scroll? (Here each chapter owns 22.5% of a 400svh run, so about 0.9 screens, of which 0.22 screens
  is fading. Confirm it reads comfortably.)
- **SC-5 Keep the pinned stretch short and below the fold.** NN/g: keep scrolljacked/pinned sections short, below
  the fold, and mixed with normal scrolling; length amplifies disorientation [S1]. *Check:* how many screen-heights of
  scroll does the reader spend pinned before reaching free-scrolling content? (Here 5 screens of journey, then a
  second pinned area in "How it works".) Pudding: "a few steps to make the point, then move on" [S6].
- **SC-6 No horizontal motion driven by vertical scroll.** NN/g's don't-list includes changing scroll direction,
  especially to horizontal [S1]. *Check:* "How it works" on desktop. Does a reader understand that scrolling down
  slides the cards sideways? Can all 6 steps be read without precise scrolling?
- **SC-7 Progress and escape.** Long pinned sections need a visible sense of "where am I / how much is left" and
  persistent navigation. NN/g found sticky navigation was how users escaped confusing scroll effects [S1][S2]. *Check:*
  during the journey, is there a chapter indicator (e.g. "2 / 4" or dots) and is the nav reachable? (Here the nav
  only appears after half a screen; there is no chapter counter.)
- **SC-8 No illusion of completeness.** An empty or "final-looking" screen makes users think the page ended [S1].
  *Check:* at every scroll position, is something telling the reader there is more below (content peeking in, a
  cue)? Applies directly to the black stretch (section 3).
- **SC-9 Scrolling back works.** Scrolling up returns to earlier states; entrance animations don't replay as a
  delay [S2][S5]. *Check:* scroll down through the journey then back up.
- **SC-10 Mobile: prefer native scroll, test the URL-bar resize.** Pudding: avoid `vh` for step heights because
  mobile browser bars resize the viewport [S6]. (`svh` is the modern fix; the site uses `svh`.) NN/g: scrolljacking
  is worse on mobile [S1]. *Check:* on a real phone (iOS Safari + Android Chrome), scroll the journey with the URL
  bar collapsing and expanding: no jumps, no chapter skipped, the viewfinder doesn't overlap text.
- **SC-11 Hover-only info is replaced on touch** [S6]. *Check:* map tooltips and any hover lift. Is the same info
  reachable by tap?

## 2. Motion accessibility, keyboard and focus

- **MO-1 Reduced motion removes non-essential motion, not content.** WCAG 2.3.3 (AAA) says interaction-triggered
  motion (scroll-linked parallax counts) can be disabled; techniques C39/SCR40 use `prefers-reduced-motion` [S14].
  NRK: all content must stay available under reduced motion, and motion should be applied only under
  `no-preference` [S16]. *Check:* turn on OS reduced motion (Windows: Settings > Accessibility > Visual effects >
  Animation effects off), or load `?still`. Every chapter must be readable as normal text, with no pinning, no
  Lenis, a still hero, and counters showing final numbers.
- **MO-2 Auto-playing motion over 5 s needs pause/stop/hide** (WCAG 2.2.2, Level A). This has no exemption for
  decorative content, and starting on scroll-into-view counts as automatic [S15]. *Check:* the WebGL river (runs
  until the story ends; no pause control), the live time-lapse (has pause: good), the pulsing "live" dot, and the
  "Play the winter" map animation (user-started: fine).
- **MO-3 Keyboard can reach and see everything.** Tab through the whole page. Focus is always visible (2 px outline
  is fine) and never fully hidden behind the floating bar (WCAG 2.4.11, AA) [S17]. Space/PageDown through the
  journey shows each chapter. NRK: keep crucial info visible when users move in steps by keyboard or screen
  reader [S16].
- **MO-4 Composite widgets follow ARIA patterns.** Camera tabs use arrow keys between tabs; month/metric "radio"
  buttons use arrow keys; the scrub slider announces a useful value (not just "Frame 3"). *Check* with keyboard
  and a screen reader (NVDA on Windows is free).
- **MO-5 Targets are at least 24×24 CSS px (WCAG 2.5.8, AA), ideally 44 px on touch** [S17]. *Check:* month
  buttons, play button, tabs on a phone.
- **MO-6 Motion timing norms.** UI feedback is about 100 ms; screen changes 200–300 ms; large moves up to about
  400 ms; 500 ms already "feels like a drag"; ease-out for entering, ease-in for leaving, never linear for UI motion
  [S3]. Material 3 tokens range from 50 ms to 1000 ms (extra-long reserved for large, rare transitions) [S20].
  Cinematic hero intros (1.2–1.6 s here) are acceptable once per visit but should not block reading. *Check:* list
  every duration over 500 ms and ask whether the reader waits on it.
- **MO-7 Animate only transform/opacity; avoid big luminance swings.** Chrome/NRK guidance [S16][S18]. *Check:* the
  theme cross-fade and the river "letting go" shouldn't look like a flash.

## 3. Full-bleed black / dark sections

**When pure black works.** As a deliberate pause or "cut to black" between acts, it works when it is short (well
under a screen of scroll), clearly intentional, and carries one strong element: a single large statement, one stat,
one image, a quote, or a scroll cue. It reads as cinematic. **When it fails:** when it is empty, long, or appears
while the reader expects content. Users then read it as a loading failure or the end of the page (NN/g's "illusion of
completeness") [S1][S2]. Slow-loading scroll effects that leave blank screens are a specific NN/g complaint [S2].

- **DK-1 A black screen is never empty for more than a beat.** *Check:* is there any scroll position with nothing
  but background on screen? If so, how many pixels of scroll does it last? More than about 30–40% of a viewport with
  nothing visible reads as broken; zero is ideal unless it's an intentional pause with a cue.
- **DK-2 If the pause stays, give it one thing.** Candidates, best first for this project: (a) the headline result
  as a single large stat ("0.941 on rivers it never saw"); (b) one real camera frame; (c) a one-line transition
  ("Here's what it found."); (d) a minimal scroll cue. Only one, centred, large.
- **DK-3 It must work in both themes.** In light mode the "black" section becomes `#f3f5f6`. *Check:* it shouldn't
  turn into an unexplained blank white gap either.
- **DK-4 No pure #000 behind pure #fff text.** Material recommends `#121212` surfaces, not pure black, and warns
  that pure white "vibrates" on dark; it puts high-emphasis text at 87% white and medium at 60% [S19]. Halation
  (blurry glow around light-on-dark letters) affects many people with astigmatism; use dark grey backgrounds and
  slightly dimmed text [S21][S22]. (The site uses `#0a0a0a` page and `#f2f2f2` headings, 17.7:1. That is near the
  pure-black/pure-white extreme for large display serif, though body text is a softer `#b2b2b2`, 9.3:1.)
- **DK-5 Contrast floors still apply on dark.** Text needs at least 4.5:1 (large text, 24 px or 18.66 px bold: 3:1)
  (WCAG 1.4.3, AA), and UI parts and chart marks needed to understand them need 3:1 (1.4.11) [S23]. Material asks
  for 4.5:1 at every elevation [S19]. Text over the WebGL canvas or photos must meet this against the *brightest*
  pixels behind it, not the page colour. *Check* with the browser eyedropper over the river's bright points.
- **DK-6 Dark mode is a choice, not a verdict.** NN/g: light mode reads better for most people with normal vision;
  offer dark, respect the OS setting, apply it consistently [S24]. *Check:* first visit follows the OS; the toggle
  persists; canvases (map, river) redraw correctly in both themes.

## 4. Presenting ML results honestly to non-experts

Sources: Distill's review criteria require the high-level description to match the results and weaknesses to be
disclosed [S10]. Google PAIR: aim for *calibrated* trust, not maximum trust, and say what data the model uses
[S26]. Model Cards: report the intended use, evaluation data, metrics and limitations [S28]. Franconeri et al.: lay
readers often misread error bars [S25]. Hullman: authors leave out uncertainty for fear of losing trust, which is the
wrong trade [S29].

- **ML-1 Every headline number has its qualifier next to it.** "0.941" must appear with what was tested (209
  photos, 39 unseen gages), the metric name, and the interval (0.901–0.975) *wherever it appears*, including the
  stat tiles. *Check:* can a reader who sees only the stat tile misread it as "94% accurate everywhere"?
- **ML-2 Define the metric in plain words before or at first use.** Balanced accuracy = the average of "share of
  ice photos called ice" and "share of open-water photos called open"; 0.5 is a coin flip [S33]. PAIR defines
  recall as a plain sentence before using the word [S27]. *Check:* is the definition visible where 0.941 first
  appears, or only later in Results?
- **ML-3 Show the baseline and chance level on the same chart.** Axis starting at 0.5 is defensible *only if*
  labelled as chance (it is: "a coin flip"). Truncated axes exaggerate gaps, so the label must be visible, not just
  in prose. Include the dumb baselines (month-only, weather-only), which the site does.
- **ML-4 Uncertainty is drawn, not just stated.** Intervals are on the bars; the caption says how they were made
  (resampling whole gages). For lay readers, add one plain sentence, e.g. "the true score on new rivers is probably
  between 0.90 and 0.98" [S25]. *Check:* are CI whiskers visible at 3:1 contrast in both themes?
- **ML-5 Show concrete errors, not just a score.** Unit/example views help non-experts (PAIR uses individual
  figures; Distill recommends showing individuals) [S9][S27]. *Check:* does the page show at least one photo the
  model got wrong and why? The live side panel's per-photo bars are a start.
- **ML-6 No claim beyond the test.** Wording like "tells ice from open water" needs its scope (northern USGS
  cameras, daylight, Nov–Apr, full cover vs clear). *Check:* compare hero/subtitle/stat wording against the Limits
  section; any gap is overclaiming.
- **ML-7 Label noise and AI-assisted checks are disclosed honestly.** The label audit was done by an AI (Claude) and
  is "not yet confirmed by a person". That disclosure is good; keep it next to the number.
- **ML-8 "Live" must not imply live inference.** The site says the model hasn't scored the live frames. *Check:* is
  that sentence visible without reading the side panel closely (e.g., on phones the side panel is below the video)?
- **ML-9 Limitations are a first-class section, reachable from nav.** (They are: "Limits".) Check that the
  pre-registered 2026–27 test is described clearly and dated.

## 5. Visual hierarchy, type, spacing, colour for data

- **VH-1 One focal point per screen.** In each viewport, squint (or blur the screenshot): exactly one element should
  dominate. *Check* the hero, each chapter, the stats row (4 equal tiles = no focal point; is that intended?), Results.
- **VH-2 Type scale is consistent and limited.** Use about 5–7 sizes from a ratio (e.g. 1.25 or 1.333), body
  16–20 px, line length 45–75 characters, body line-height 1.4–1.6. *Check:* list the computed font sizes in
  DevTools. Any near-duplicates (e.g. 13, 14 and 15 px all used for small text) are scale drift. Body measure here is
  capped at 62ch in tiles and about 32rem in chapters: fine.
- **VH-3 Spacing rhythm.** Use one base unit (4 or 8 px) and section padding that's the same everywhere. *Check:*
  section paddings (72/48 px here) and gaps (12/16/28 px) come from one scale; the gap between the journey and the
  stats isn't the odd one out (here it's overridden to 8 px).
- **VH-4 Order follows the reader's questions:** question, then why it matters, then data/method, then results,
  then checks, then limits, then credits and links. ISEF scores research question, then method, then
  execution/analysis, then presentation, and judges probe limitations [S34]. *Check:* here "How it works" comes
  *after* Results. Is that order defensible (results-first, as journalism does), and does the reader have enough
  method to trust the results when they arrive? The journey's chapter 4 partly covers this.
- **CO-1 Colour scales for data are perceptually ordered.** Rainbow/jet ramps distort data: hue boundaries create
  false edges and the brightness isn't ordered [S35]. Use a sequential single-hue or perceptually uniform ramp (e.g.
  viridis/cividis/"ice" blues), or diverging only if there's a meaningful midpoint (0.5 is one here). *Check:* the map
  ramp goes navy, blue, cyan, green, yellow, red. It is not ordered by lightness (yellow is brightest, red darker), and
  red reads as "danger/heat" for *ice*. Desaturate a screenshot to greyscale: can you still rank low vs high?
- **CO-2 Colour-blind safe and never colour alone.** Use Okabe–Ito or similar for categories; add labels, patterns
  or position [S36]. *Check:* view the map and the "ice vs open" history bars in a deuteranopia/protanopia simulator
  (Chrome DevTools > Rendering > Emulate vision deficiencies).
- **CO-3 Chart marks meet 3:1 against their neighbours** (WCAG 1.4.11) [S23]. See measurements in section 9: the
  light-theme ice bar vs open bar is only about 2.2:1.
- **CO-4 One accent, used for one meaning.** The style notes say the ice-blue dot marks only "live". *Check* that the
  same blue isn't also "ice", "the project's model" and "progress". (It is used for all of those, so the meaning is
  diluted.)

## 6. Performance budget for a WebGL hero

Core Web Vitals "good" at the 75th percentile: **LCP ≤ 2.5 s, INP ≤ 200 ms, CLS ≤ 0.1** (poor: > 4 s, > 500 ms,
> 0.25) [S7][S8].

- **PF-1 The LCP element is text or a light image, not waiting on the canvas.** `<canvas>` isn't an LCP candidate;
  text blocks and images are, and elements at opacity 0 are excluded [S37]. *Check:* Lighthouse mobile run and
  DevTools Performance panel. What is the LCP element? The hero title animates from opacity 0 over 1.6 s, which can
  delay LCP. Confirm the measured LCP.
- **PF-2 The WebGL initialises after first paint, off the critical path.** (It does: after `load` and
  `requestIdleCallback`.) *Check:* Total Blocking Time; shader compile shows no long task over 50 ms.
- **PF-3 GPU cost is capped and stops when not needed.** The DPR cap (1.5) and reduced points on phones are present;
  the loop stops when the story ends or the tab is hidden. *Check:* DevTools > Performance monitor on a mid-range
  phone or with 4× CPU throttling; frame rate during the journey stays near 60 fps; the GPU loop is idle after the
  story ends; battery/thermal on a phone over 2 minutes.
- **PF-4 Scroll handlers are cheap.** Use passive listeners and rAF-throttled updates; prefer CSS scroll-driven
  animations (NRK measured about 0.16 ms per task vs about 1 ms for JS) [S16]. *Check:* INP when tapping tabs and
  map controls while the river is animating.
- **PF-5 No layout shift from fonts, images, or live data.** Fonts have fallback metrics (`size-adjust`); images have
  width/height; the feed and map reserve space. *Check:* CLS in Lighthouse and while the live feed loads.
- **PF-6 Page weight.** Rough budget for a student project page: under about 1 MB of JS+CSS+fonts before the user
  scrolls, with images lazy-loaded. *Check:* DevTools Network, "Disable cache", Fast 4G.

## 7. What science-project reviewers look for on a project site

ISEF Grand Award criteria (reused by most state fairs): Research Question (focused, testable, contribution),
Design & Methodology (variables, controls), Execution (systematic data collection, **reproducibility**), Creativity,
Presentation (judges probe "interpretation and limitations") [S34]. Academic project pages (the Nerfies template
lineage) standardise: title, authors/affiliation, **links row (Paper, Code, Data)**, teaser, abstract, method
figure, results, **BibTeX** [S38]. Distill: accurate description, weaknesses disclosed [S10]. CCAI tutorials are
judged for impact and usability and published openly on GitHub [S39].

- **RV-1 The research question is stated in one sentence within the first screen or two.** *Check:* can a judge
  repeat the question after 15 seconds? (Here the hero line states what the model does; the question "can webcams
  replace/assist crew ice notes on unseen rivers?" is implied across 4 chapters.)
- **RV-2 Why it matters, with a real stake** (ice-jam floods, safety, crew effort). Present in chapter 1.
- **RV-3 Data provenance.** Source, date range, counts, how labels were made, what was excluded. *Check:* counts
  match everywhere (1,815 visits; 209 test photos; 39 gages).
- **RV-4 Method is reproducible at a glance**, with a path to full detail (write-up, notebook).
- **RV-5 Results with baselines, uncertainty and robustness checks.** (Present.)
- **RV-6 Limitations and future test.** (Present.)
- **RV-7 Links to code, data, and the full write-up; a citation; a date; the author's name and role; and credits**
  (USGS, model authors such as Meta DINOv2, libraries, AI assistance). *Check:* the source has **no** code/data/paper
  links. This is the most likely gap a judge or CCAI-style reviewer will flag. Also check the DINOv2 and AI-assistance
  credits appear in the footer/credits.
- **RV-8 It works without the effects.** A judge on a school Chromebook, a phone, or with motion off should get the
  whole argument. (Test `?still` and reduced motion.)

## 8. Section-by-section quick map for the critic

| Section | Apply rules |
|---|---|
| Hero | VH-1, PF-1/2/3, MO-2 (river), DK-4/5 (text over light), SC-7 (nav hidden), RV-1 |
| Journey (4 chapters) | SC-1 (settle snap), SC-2 (Lenis), SC-3/4/5/7/9/10, MO-1/3, DK-5 over the canvas |
| Black stretch after journey | DK-1/2/3, SC-8 |
| At a glance stats | ML-1/2, VH-1, MO-6 (count-up) |
| Live feed | MO-2/4/5, ML-8, CO-3 (history bars), SC-11 |
| Ice map | CO-1/2/3, SC-11, MO-4/5, PF-4, text alternative present |
| Results | ML-1–5, CO-3/4, DK-5 (CI whiskers at 55% opacity) |
| How it works | SC-6, VH-4, RV-4 |
| Limits | ML-6/9, RV-6 |
| Footer | RV-7 |
| Global | DK-6 theme, MO-3 focus, PF-5/6, RV-8 |

## 9. Measured contrast (computed from CSS variables in `site.css`, WCAG formula)

| Pair | Ratio | Note |
|---|---|---|
| Dark: heading `#f2f2f2` on `#0a0a0a` | 17.7:1 | very high; halation risk for large serif (DK-4) |
| Dark: body `#b2b2b2` on `#0a0a0a` | 9.3:1 | good |
| Dark: muted `#8c8c8c` on raised `#141414` | 5.5:1 | passes AA |
| Dark: open-water bar `#262626` vs panel `#141414` | 1.2:1 | the "open" bars nearly vanish; fails 1.4.11 if the bars carry meaning |
| Dark: map ramp low `#1b2a6b` vs panel `#0f0f0f` | 1.5:1 | low-score cameras near-invisible (may be intended) |
| Light: muted `#646d74` on `#f3f5f6` | 4.8:1 | passes AA, just |
| Light: ice bar `#6ea3c2` vs open bar `#dfe5e8` | 2.2:1 | **below 3:1** (CO-3) |
| Light: ice bar `#6ea3c2` vs white panel | 2.7:1 | **below 3:1** |
| Light: map ramp yellow `#ffe14d` vs `#fafbfb` | 1.3:1 | high-ish scores wash out in light mode |
| Light: map ramp red `#ff5a3c` vs `#fafbfb` | 3.0:1 | borderline |

---

## Sources

- [S1] NN/g, "Scrolljacking 101": https://www.nngroup.com/articles/scrolljacking-101/
- [S2] NN/g, "Parallax Scrolling: Attention-Getter or Headache?": https://www.nngroup.com/articles/parallax-usability/
- [S3] NN/g, "Executing UX Animations: Duration and Motion Characteristics": https://www.nngroup.com/articles/animation-duration/
- [S5] The Pudding, "How to implement scrollytelling with six different libraries": https://pudding.cool/process/how-to-implement-scrollytelling/
- [S6] The Pudding, "Responsive scrollytelling best practices": https://pudding.cool/process/responsive-scrollytelling/
- [S7] web.dev, "Web Vitals": https://web.dev/articles/vitals
- [S8] web.dev, "How the Core Web Vitals metrics thresholds were defined": https://web.dev/articles/defining-core-web-vitals-thresholds
- [S9] Hohman et al., "Communicating with Interactive Articles", Distill 2020: https://distill.pub/2020/communicating-with-interactive-articles/
- [S10] Distill, journal/review criteria: https://distill.pub/journal/
- [S11] Lenis issue #107 (keyboard/scrollbar ignored during animation): https://github.com/darkroomengineering/lenis/issues/107
- [S12] Lenis issue #237 (trackpad feels loose): https://polar.sh/darkroomengineering/lenis/issues/237
- [S13] Thoughtworks Technology Radar, Lenis: https://thoughtworks.com/radar/languages-and-frameworks/lenis
- [S14] W3C, Understanding SC 2.3.3 Animation from Interactions: https://www.w3.org/WAI/WCAG22/Understanding/animation-from-interactions.html
- [S15] W3C, Understanding SC 2.2.2 Pause, Stop, Hide: https://www.w3.org/WAI/WCAG22/Understanding/pause-stop-hide.html
- [S16] Chrome for Developers, "How NRK uses scroll-driven animations": https://developer.chrome.com/blog/nrk-casestudy
- [S17] W3C, What's new in WCAG 2.2 (2.4.11, 2.5.8): https://www.w3.org/WAI/standards-guidelines/wcag/new-in-22/
- [S18] Chrome for Developers, scrollytelling guide: https://developer.chrome.com/docs/modern-web-guidance/guides/ui-behaviors/scrollytelling
- [S19] Material Design dark theme (M2): https://m2.material.io/design/color/dark-theme.html ; codelab with the #121212 and 87/60/38% figures: https://codelabs.developers.google.com/codelabs/design-material-darktheme
- [S20] Material motion durations/easing (M1 reference, M3 token range 50–1000 ms): https://m1.material.io/motion/duration-easing.html ; https://github.com/material-components/material-components-android/blob/master/docs/theming/Motion.md
- [S21] Level Access, accessibility for people with astigmatism: https://www.levelaccess.com/blog/accessibility-for-people-with-astigmatism/
- [S22] Smashing Magazine, "Inclusive Dark Mode" (2025): https://smashingmagazine.com/2025/04/inclusive-dark-mode-designing-accessible-dark-themes/
- [S23] W3C, Understanding SC 1.4.3 Contrast (Minimum): https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html ; SC 1.4.11 Non-text Contrast: https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast.html
- [S24] NN/g, "Dark Mode vs. Light Mode": https://www.nngroup.com/articles/dark-mode/
- [S25] Franconeri et al. 2021, "The Science of Visual Data Communication", PSPI: https://data.europa.eu/sites/default/files/course/1.1_ScienceOfVisualDataCommunication.FranconeriEtAl2021.pdf
- [S26] Google PAIR Guidebook, "Explainability + Trust": https://pair.withgoogle.com/chapter/explainability-trust/
- [S27] Google PAIR Explorables, "Measuring Fairness": https://pair.withgoogle.com/explorables/measuring-fairness/
- [S28] Mitchell et al. 2019, "Model Cards for Model Reporting": https://arxiv.org/abs/1810.03993
- [S29] Hullman 2019, "Why Authors Don't Visualize Uncertainty": https://arxiv.org/abs/1908.01697
- [S30] The Pudding, "Film Dialogue" (example): https://pudding.cool/2017/03/film-dialogue/
- [S31] NYT, "Snow Fall" (example): https://www.nytimes.com/projects/2012/snow-fall/
- [S32] R2D3, "A visual introduction to machine learning" (example; site timed out when fetched 2026-12-10): http://www.r2d3.us/visual-intro-to-machine-learning-part-1/
- [S33] scikit-learn, balanced accuracy score: https://scikit-learn.org/stable/modules/model_evaluation.html#balanced-accuracy-score
- [S34] Society for Science, ISEF Grand Award judging criteria: https://www.societyforscience.org/isef/grand-award/criteria/
- [S35] Borland & Taylor 2007, "Rainbow Color Map (Still) Considered Harmful", IEEE CG&A 27(2): https://sci.utah.edu/~kpotter/Library/Papers/borland:2007:RCCH/index.html
- [S36] Okabe–Ito palette / colour-blind guidance: https://data.europa.eu/apps/data-visualisation-guide/accessible-colour-palettes ; https://www.datawrapper.de/blog/colorblindness-part2
- [S37] web.dev, "Largest Contentful Paint": https://web.dev/articles/lcp
- [S38] Academic project page template (Nerfies lineage): https://github.com/eliahuhorwitz/Academic-project-page-template
- [S39] Climate Change AI tutorials: https://www.climatechange.ai/tutorials

Not verified: the "15.8:1" contrast figure that circulates for Material dark mode (not found on the official page),
and any official Reuters/NYT graphics-desk write-up on step length (none found; the 20–60 words per step in SC-3 is
practice, not a published standard).
