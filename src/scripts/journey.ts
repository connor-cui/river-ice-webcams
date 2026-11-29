// The problem, told in four chapters over the hero's light. Scrolling stays native: this only reads where the
// section is and sets each chapter's opacity and lift, Teddy Tennant style (a slow smoothstep in, hold, out).
// It also publishes how far along the story is, which the river reads to freeze and then let go.
// AI-assisted (Claude), 2026-11-29

export const story = {progress: 0, freeze: 0, finder: 0, away: 0, hero: 0};

const root = document.documentElement;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches || root.classList.contains('still');
const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

const section = document.querySelector<HTMLElement>('.journey');
const chapters = [...document.querySelectorAll<HTMLElement>('.chapter')];
const finder = document.querySelector<HTMLElement>('.viewfinder');
const heroCopy = document.querySelector<HTMLElement>('.hero-copy');
const centers = [0.07, 0.34, 0.6, 0.85];

if (!still && section) {
  root.classList.add('motion');
  let queued = false;
  const update = () => {
    queued = false;
    const r = section.getBoundingClientRect();
    const run = Math.max(1, r.height - innerHeight);
    const p = -r.top / run;   // 0 when the story pins, 1 when it lets go
    story.progress = p;
    story.hero = Math.min(1, scrollY / (innerHeight * .7));
    // the ice grows from the banks across the first half of the story; fully frozen by the camera chapter
    story.freeze = smooth(-0.12, 0.5, p);
    story.finder = smooth(0.46, 0.54, p) * (1 - smooth(0.68, 0.76, p));
    story.away = smooth(0.76, 1.0, p);
    chapters.forEach((c, i) => {
      const k = centers[i];
      const inn = smooth(k - 0.17, k - 0.05, p);
      const out = i === chapters.length - 1 ? smooth(0.97, 1.06, p) : smooth(k + 0.07, k + 0.17, p);
      c.style.setProperty('--o', (inn * (1 - out)).toFixed(3));
      c.style.setProperty('--y', `${((1 - inn) * 28 - out * 28).toFixed(1)}px`);
    });
    finder?.style.setProperty('--vf', story.finder.toFixed(3));
    if (heroCopy) {
      const h = smooth(0.02, 0.5, scrollY / innerHeight);
      heroCopy.style.opacity = String(1 - h);
      heroCopy.style.transform = `translateY(${(-h * 18).toFixed(2)}svh)`;
    }
  };
  const queue = () => { if (!queued) { queued = true; requestAnimationFrame(update); } };
  addEventListener('scroll', queue, {passive: true});
  addEventListener('resize', queue);
  update();
} else {
  story.freeze = 0.55;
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
