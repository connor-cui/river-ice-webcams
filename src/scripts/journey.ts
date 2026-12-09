// The problem, told in four chapters over the river scene. This reads where the section is and sets each
// chapter's opacity and lift, Teddy Tennant style (a slow smoothstep in, hold, out), one chapter at a time.
// The same progress moves the background from open water to ice.
// AI-assisted (Claude), 2026-11-29

import {lenis, scrollToY} from './smooth';

const root = document.documentElement;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches || root.classList.contains('still');
const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

const section = document.querySelector<HTMLElement>('.journey');
const chapters = [...document.querySelectorAll<HTMLElement>('.chapter')];
const finder = document.querySelector<HTMLElement>('.viewfinder');
const river = document.querySelector<HTMLElement>('.river-scene');
const heroCopy = document.querySelector<HTMLElement>('.hero-copy');
const statsShell = document.getElementById('intro')?.parentElement;
// The chapters occupy the first part of the sticky section. The stats rise in underneath it.
// Each chapter owns one slot of it: it fades in at the start of its slot and is gone by the end, so only one
// chapter is ever on screen. When you stop scrolling inside the story, the page settles on the nearest chapter.
const END = 0.9, SLOT = END / 4, FADE = 0.055;
const holds = [0, 1, 2, 3].map((i) => i === 0 ? 0.09 : i * SLOT + SLOT / 2);

if (!still && section) {
  root.classList.add('motion');
  let queued = false, run = 1, top = 0;
  const update = () => {
    queued = false;
    const r = section.getBoundingClientRect();
    // Use the shell's layout position so the stats' own entrance animation does not affect the river.
    const statsTop = statsShell?.getBoundingClientRect().top ?? r.bottom;
    run = Math.max(1, r.height - innerHeight);
    top = r.top + scrollY;
    const fadeEnd = (statsTop - r.top - innerHeight * 0.42) / run;
    section.dataset.firstY = String(Math.round(top + run * holds[0]));
    const p = -r.top / run;   // 0 when the story pins, 1 when it lets go
    let camera = 0;
    chapters.forEach((c, i) => {
      const s = i * SLOT, e = s + SLOT;
      const inn = i === 0 ? smooth(-0.1, 0.02, p) : smooth(s, s + FADE, p);
      const out = smooth(e - FADE, e, p);
      const o = inn * (1 - out);
      c.style.setProperty('--o', o.toFixed(3));
      c.style.setProperty('--y', `${((1 - inn) * 28 - out * 28).toFixed(1)}px`);
      c.style.visibility = o < 0.005 ? 'hidden' : 'visible';
      if (i === 2) camera = o;
    });
    if (finder) {
      finder.style.setProperty('--vf', camera.toFixed(3));
      finder.style.visibility = camera < 0.005 ? 'hidden' : 'visible';
    }
    if (river) {
      // Overlap the two dissolves so the last open water closes without a cut between stages.
      const shoreIce = smooth(-0.2, 0.33, p);
      const frozen = smooth(0.07, 0.55, p);
      const away = smooth(3 * SLOT + FADE, fadeEnd, p);
      const entering = smooth(-0.22, 0.08, p);
      river.style.setProperty('--river-shore-ice', String(shoreIce));
      river.style.setProperty('--river-frozen', String(frozen));
      river.style.setProperty('--river-opacity', String((1 - entering * 0.14 - camera * 0.08) * (1 - away)));
      river.style.setProperty('--river-scale', (1 + 0.07 * smooth(-0.25, END, p)).toFixed(3));
    }
    if (heroCopy) {
      const h = smooth(0.02, 0.45, scrollY / innerHeight);
      heroCopy.style.opacity = String(1 - h);
      heroCopy.style.transform = `translateY(${(-h * 18).toFixed(2)}svh)`;
    }
  };
  const queue = () => { if (!queued) { queued = true; requestAnimationFrame(update); } };
  addEventListener('scroll', queue, {passive: true});
  addEventListener('resize', queue);
  update();

  // Settle on a chapter or the hero, then release before the final chapter gives way to the stats.
  let rest = 0, touching = false;
  addEventListener('touchstart', () => { touching = true; }, {passive: true});
  addEventListener('touchend', () => { touching = false; arm(); }, {passive: true});
  function settle() {
    if (touching) return;
    const p = (scrollY - top) / run;
    if (p < -0.6 || p > END - FADE) return;
    const stops = [0, ...holds.map((h) => top + run * h)];
    const y = stops.reduce((a, b) => Math.abs(b - scrollY) < Math.abs(a - scrollY) ? b : a);
    if (Math.abs(y - scrollY) > 3) scrollToY(y, 0.75);
  }
  function arm() { clearTimeout(rest); rest = window.setTimeout(settle, 160); }
  if (lenis) lenis.on('scroll', arm); else addEventListener('scroll', arm, {passive: true});
}

// Counters that run up once when they come into view (from Connor's site). The real number is already in the HTML.
const counters = document.querySelectorAll<HTMLElement>('[data-count]');
const io = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (!e.isIntersecting) continue;
    io.unobserve(e.target);
    const el = e.target as HTMLElement, to = Number(el.dataset.count), final = el.textContent!;
    if (still) continue;
    const t0 = performance.now(), dur = 1100;
    const step = (now: number) => {
      const k = Math.min(1, (now - t0) / dur), eased = 1 - Math.pow(1 - k, 3);
      el.textContent = k < 1 ? Math.round(to * eased).toLocaleString('en-US') : final;
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
}, {threshold: 0.6});
counters.forEach((c) => io.observe(c));
