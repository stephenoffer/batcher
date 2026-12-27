/** Tooltips: any element with `data-tip` shows it on hover and on keyboard focus. The first line is the heading. */
import { play } from './motion.js';

let box, on = null;
function show(el) {
  if (el === on) return;
  on = el;
  if (!el) { box.hidden = true; return; }
  const [head, ...rest] = el.dataset.tip.split('\n'), b = document.createElement('b');
  b.textContent = head;
  box.replaceChildren(b, ...rest.map(line => {
    const row = document.createElement('div');
    row.append(...line.split('\t').map(t => Object.assign(document.createElement('span'), { textContent: t })));
    return row;
  }));
  box.hidden = false;
  const r = el.getBoundingClientRect(), w = box.offsetWidth, h = box.offsetHeight, above = r.top > h + 14;
  box.style.left = `${Math.min(Math.max(8, r.left + r.width / 2 - w / 2), innerWidth - w - 8)}px`;
  box.style.top = `${above ? r.top - h - 8 : Math.min(r.bottom + 8, innerHeight - h - 8)}px`;
  play(box, [{ opacity: 0, transform: `translateY(${above ? 4 : -4}px)` }, { opacity: 1, transform: 'none' }], { ms: 120 });
}
export function bindTips(el) {
  box = el;
  document.addEventListener('pointerover', e => { if (e.pointerType !== 'touch') show(e.target.closest?.('[data-tip]') || null); });
  document.addEventListener('focusin', e => { if (e.target.matches(':focus-visible')) show(e.target.closest('[data-tip]')); });
  for (const what of ['focusout', 'pointerdown', 'batcher:page']) document.addEventListener(what, () => show(null));
  addEventListener('scroll', () => show(null), { passive: true, capture: true });
}
/** A redraw can remove the element a tooltip belongs to. */
export const tidy = () => { if (on && !on.isConnected) show(null); };
