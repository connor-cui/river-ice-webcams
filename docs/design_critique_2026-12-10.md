# Design critique, 2026-12-10

<!-- AI-assisted (Claude). Live site https://river-ice-site.vercel.app captured at 1440×900 and 375×812, light and dark.
Rules: docs/design_guidance.md (about 50 sourced rules; "R#" below = rule number in its top-15 list). -->

## The flow today
Hero ("River Ice") → 4 pinned chapters (problem, crews, cameras, model) → stat tiles → live feed → ice map →
results → how it works → limits → footer. The story order is good: problem, why it is hard, the opportunity, the
idea. The weak points are the hand-off from story to evidence, honesty details on numbers, and a few motion choices.

## Priority 1: broken or close to it
1. **Dark mode switched mid-page shows no river.** Toggling light → dark leaves the canvas blank until a reload, so
   the hero and all four chapters sit on plain black. On a fresh dark load the river renders well. Fix: redraw the
   river on `themechange` even when the animation has finished (in `river.ts` the handler only clears when
   `!running`).
2. **The black stretch after chapter 4 (dark mode, about 1.5 screens).** "So I taught a model to read them" has text
   on the left and nothing on the right, then the river disperses into faint dots and about 40% of a screen stays
   empty before the stat tiles. On black this reads as "the page broke" or "the page is over" (R6). Light mode has the
   same gap, softened by the paper colour. **What to put there** (pick one, keep it to one strong element):
   - **The payoff of the particle river:** let the dots regroup into the results, e.g. two columns of dots (ice /
     open) that sort themselves as the reader scrolls, ending as the 0.941 number. It reuses the hero's visual
     language and turns the black pause into the transition from story to evidence.
   - **The model, shown not told:** a strip of 6–8 real camera crops sliding in, each getting a score bar and an
     ice / open label, with one wrong call marked honestly. This also adds the missing "show a photo the model got
     wrong" (R12).
   - **One line in large type** at the centre of the dark pause ("Tested on 39 rivers it never saw") with a small
     scroll cue, if the animation is too much work.
   In every case shorten the empty band, so the stat tiles start within half a screen of chapter 4.
3. **Auto-scroll after you stop** (`journey.ts` `settle()`): the page moves itself 160 ms after the reader stops.
   This is scroll-jacking (R1). Remove it, or keep it only for keyboard chapter jumps.

## Priority 2: honesty and clarity of the numbers
4. **0.941 appears before it is explained** (stat tiles come before Results). Add the interval and the test right in
   the tile: "0.941 (0.90–0.98) on 39 rivers it never saw", and define balanced accuracy in one plain sentence at
   first use (R11).
5. **"+0.17 better than guessing from the month alone"** is jargon on a first screen. Say "a month-only guess
   scores 0.77; the model scores 0.94".
6. **The map's rainbow colours** (navy → cyan → green → yellow → red) are not ordered by brightness, are hard for
   colour-blind readers, and make red mean "ice". Use one sequential ramp in the site's ice blue, dark water to
   bright ice (R13). The "53% of 252 photos in January" callout is good; keep it.
7. **Faint chart bars:** ice bars measure 2.2:1 against open bars in light mode and open bars 1.2:1 in dark mode;
   chart marks need 3:1 (R10).
8. **Method comes after Results.** Either move "How it works" before Results or add one line above Results:
   "Each photo → DINOv2 features → a simple classifier → a score from 0 to 1."

## Priority 3: motion, layout and polish
9. **"How it works" slides sideways while you scroll down** (R5), clips the first card ("into numbers"), and leaves
   about 300 px of empty space under the cards. Show all six steps as a 3 × 2 grid (one row on phones per card).
10. **Hero title fades from 0 over 1.6 s.** On a phone in dark mode the title is still dim grey after 3 s (seen at
    375 px). Start the title at full opacity and animate only the river (R14: LCP).
11. **Pause control** for the river and the live time-lapse: anything moving for more than 5 s needs one (R8, WCAG
    2.2.2).
12. **Pure black background** (`#0a0a0a`) with near-white text: fine for headings, harsh for body text over long
    reads. Consider `#111` to `#121212` and 87% white body text (R10).
13. **Navigation pill:** the black "Connor's site" button is the strongest element on every screen and competes with
    the content; make it a quiet text link.

## Priority 4: what a research page is missing (R15)
14. **Links:** code, data, the write-up, and how to cite. Right now there are none.
15. **Credits:** USGS cameras and field data, DINOv2 (Meta), the RIce-Net comparison, and an AI-assistance note.
16. **One wrong prediction** shown openly, with why (partial ice, label from a crew note).
17. **The comparison with RIce-Net** and the external test on its labelled camera (BA 0.89, AUROC 0.98) are now
    real results and belong in Results.
18. **The live feed panel** says the model has not scored live frames. A shadow monitor now scores six cameras every
    3 hours on Connor's laptop (`ml-final project/docs/live_monitor.md`). Showing its provisional calls would need a
    deploy and a "provisional, for review" label; it is a decision for Connor, and the 2026-27 test rules
    (winter protocol amendment 6) must be signed first.

## Already good (keep)
Serif headings with Inter body; the chapter copy (short, concrete, one idea each); the live-camera frame in chapter 3;
the map's month buttons and "play the winter"; results bars with intervals and baselines; the honest "What it can't
tell you yet" section; reduced-motion support in `river.ts`.
