/** All movement on the page. Everything here finishes at once for a reader who asked for reduced motion. */
const still = () => typeof matchMedia === 'undefined' || document.hidden || matchMedia('(prefers-reduced-motion: reduce)').matches;
const EASE = 'cubic-bezier(.2,.7,.2,1)';

export function play(el, frames, { ms = 200, ...more } = {}) {
  return el && !still() ? el.animate(frames, { duration: ms, easing: EASE, fill: 'backwards', ...more }) : null;
}
/** Call `step` with 0 to 1 over `ms`. Returns a function that stops it. */
export function tween(ms, step, done = () => {}) {
  if (still() || !ms) { step(1); done(); return () => {}; }
  let from = 0, id = requestAnimationFrame(function next(now) {
    from ||= now;
    const t = Math.min(1, (now - from) / ms);
    step(1 - (1 - t) ** 3);
    if (t < 1) id = requestAnimationFrame(next); else done();
  });
  return () => cancelAnimationFrame(id);
}
export const enter = (el, by = 6) => play(el, [{ opacity: 0, transform: `translateY(${by}px)` }, { opacity: 1, transform: 'none' }], { ms: 220 });

const seen = new WeakMap();
/** Fade an element in when `key` says it now shows something else, but not when its data refreshes. */
export function swap(el, key) { const old = seen.get(el); seen.set(el, key); if (old !== undefined && old !== key) enter(el, 4); }

/** Slide the marker of the current item from the old one to the new one while `change` redraws them. */
export function glide(box, change) {
  const at = () => box.querySelector('[aria-current]')?.getBoundingClientRect(), a = at();
  change();
  const to = box.querySelector('[aria-current]'), b = at();
  if (a?.width && b?.width && (Math.abs(a.x - b.x) > 1 || Math.abs(a.y - b.y) > 1)) play(to, [{ transform: `translate(${a.x - b.x}px, ${a.y - b.y}px) scaleX(${a.width / b.width})` }, { transform: 'none' }], { ms: 260, pseudoElement: '::after' });
}
/** Redraw a list so rows that stay move to their new place, and the few that are new stand out. */
export function reflow(box, change) {
  if (!box || still()) return change();
  const rows = () => [...box.querySelectorAll('[data-flip]')], old = new Map(rows().map(r => [r.dataset.flip, r.getBoundingClientRect().top]));
  if (!change() || !old.size) return;
  const now = rows(), fresh = now.filter(r => !old.has(r.dataset.flip));
  if (fresh.length === now.length) return;
  for (const r of now) { const by = old.get(r.dataset.flip) - r.getBoundingClientRect().top; if (by) play(r, [{ transform: `translateY(${by}px)` }, { transform: 'none' }], { ms: 260 }); }
  if (fresh.length < 6) for (const r of fresh) play(r, [{ backgroundColor: 'var(--sel)', opacity: 0 }, { backgroundColor: 'var(--sel)', opacity: 1, offset: .25 }, {}], { ms: 1400 });
}
