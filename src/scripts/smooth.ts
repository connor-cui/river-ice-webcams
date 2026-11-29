// Smooth, inertial scrolling (Lenis). The page still scrolls natively underneath, so sticky sections, the
// scroll-driven CSS animations and every scroll listener keep working. Off under reduced motion or ?still.
// AI-assisted (Claude), 2026-11-29
import Lenis from 'lenis';

const still = matchMedia('(prefers-reduced-motion: reduce)').matches || document.documentElement.classList.contains('still');

export const lenis: Lenis | null = still ? null : new Lenis({
  autoRaf: true,
  lerp: 0.09,            // how quickly the page catches up with the wheel: lower is silkier
  wheelMultiplier: 0.9,
  smoothWheel: true,
  syncTouch: false,      // phones keep their own native momentum
});

const ease = (t: number) => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

// One way to move the page for everything that scrolls on purpose (nav links, snapping, tabs).
export function scrollToY(y: number, seconds?: number) {
  const to = Math.max(0, y);
  if (!lenis) { scrollTo(0, to); return; }
  const dist = Math.abs(to - scrollY);
  lenis.scrollTo(to, {duration: seconds ?? Math.min(1.4, Math.max(.6, dist / 2600)), easing: ease, lock: false});
}
