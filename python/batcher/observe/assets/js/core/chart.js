/** Runs over time: a mark per run while they fit, bars of counts once they don't. Drag to choose a time span. */
import { esc, ms, plural, when } from './format.js';
import { play } from '../look/motion.js';
import { go, here, href, put } from './ui.js';

const H = 92, PAD = { l: 56, r: 14, t: 8, b: 18 };
let span = null, drag = null;
export const dragging = () => !!drag;

export function draw(el, chart, width) {
  const points = chart?.points, bars = chart?.bars;
  if (!(points?.length > 1) && !bars) { span = null; return put(el, ''); }
  const w = Math.max(300, width), inner = w - PAD.l - PAD.r;
  const t0 = bars ? bars[0][0] : Math.min(...points.map(p => p[1])), t1 = Math.max(bars ? bars.at(-1)[0] + chart.width : Math.max(...points.map(p => p[1])), t0 + 1);
  const x = t => PAD.l + (t - t0) / (t1 - t0) * inner;
  span = { t0, t1, w };
  const ends = `<text x="${PAD.l}" y="${H - 3}">${when(t0)}</text><text x="${w - PAD.r}" y="${H - 3}" text-anchor="end">${when(t1)}</text>`;
  let body, label;
  if (bars) {
    const top = Math.max(...bars.map(b => b[1]), 1), h = H - PAD.t - PAD.b, bw = inner / bars.length, y = v => PAD.t + h - v / top * h;
    label = `Runs over time from ${when(t0)} to ${when(t1)}, at most ${plural(top, 'run')} in one bar`;
    body = `<line x1="${PAD.l}" x2="${w - PAD.r}" y1="${y(top)}" y2="${y(top)}" class="grid"/><text x="${PAD.l - 8}" y="${y(top) + 4}" text-anchor="end">${plural(top, 'run')}</text>${bars.map(([t, n, bad]) => n ? `<g data-tip="${barTip([t, n, bad])}"><rect class="done" x="${(x(t) + .5).toFixed(1)}" y="${y(n).toFixed(1)}" width="${(bw - 1).toFixed(1)}" height="${(n / top * h).toFixed(1)}"/>${bad ? `<rect class="failed" x="${(x(t) + .5).toFixed(1)}" y="${y(bad).toFixed(1)}" width="${(bw - 1).toFixed(1)}" height="${Math.max(2, bad / top * h).toFixed(1)}"/>` : ''}</g>` : '').join('')}`;
  } else {
    const d = points.map(p => Math.max(p[2], 1)), lo = Math.log10(Math.min(...d)) - .1, hi = Math.log10(Math.max(...d)) + .1, y = v => PAD.t + (1 - (Math.log10(Math.max(v, 1)) - lo) / (hi - lo)) * (H - PAD.t - PAD.b);
    let ticks = [[1, '1ms'], [10, '10ms'], [100, '100ms'], [1e3, '1s'], [1e4, '10s'], [6e4, '1 min'], [6e5, '10 min'], [36e5, '1 hour']].filter(([v]) => Math.log10(v) > lo && Math.log10(v) < hi);
    if (ticks.length > 3) ticks = ticks.filter((_, i) => i % 2 === 0);
    label = `Duration of ${plural(points.length, 'run')} by start time, from ${when(t0)} to ${when(t1)}`;
    body = `${ticks.map(([v, t]) => `<line x1="${PAD.l}" x2="${w - PAD.r}" y1="${y(v)}" y2="${y(v)}" class="grid"/><text x="${PAD.l - 8}" y="${y(v) + 4}" text-anchor="end">${t}</text>`).join('')}${points.map(([id, t, v, status, title]) => { const a = x(t), b = y(v); return `<a href="${esc(href('run', id))}" tabindex="-1" data-tip="${esc(`${title}\nTook\t${ms(v)}\nStarted\t${when(t)}${status === 'failed' ? '\nResult\tfailed' : ''}`)}">${status === 'failed' ? `<rect class="failed" x="${(a - 4).toFixed(1)}" y="${(b - 4).toFixed(1)}" width="8" height="8"/>` : `<circle class="${esc(status)}" cx="${a.toFixed(1)}" cy="${b.toFixed(1)}" r="4"/>`}</a>`; }).join('')}`;
  }
  const first = !el.firstChild;
  put(el, `<svg width="${w}" height="${H}" role="img" aria-label="${esc(label)}">${body}${ends}<rect id="sel" y="0" height="${H - PAD.b}" width="0"/></svg>`);
  if (first) play(el, [{ opacity: 0 }, { opacity: 1 }], { ms: 260 });
}
const barTip = ([t, n, bad]) => `${plural(n, 'run')}\nFrom\t${when(t)}${bad ? `\nFailed\t${bad}` : ''}`;
/** Runs over the last day, as a strip of bars that each open the runs they count. */
export function activity(el, { bars, width }) {
  const top = Math.max(...bars.map(b => b[1]), 1), first = !el.firstChild, last = bars.length - 1;
  put(el, `<div class="strip">${bars.map(b => b[1] ? `<a href="${esc(href('runs', '', { from: b[0].toFixed(2), to: (b[0] + width).toFixed(2) }))}" data-tip="${barTip(b)}" aria-label="${esc(barTip(b).replace(/[\n\t]/g, ' '))}"><i style="height:${Math.max(4, b[1] / top * 100).toFixed(1)}%">${b[2] ? `<b style="height:${Math.max(12, b[2] / b[1] * 100).toFixed(1)}%"></b>` : ''}</i></a>` : '<span></span>').join('')}</div><div class="ends"><span>${when(bars[0][0])}</span><span>${plural(top, 'run')} at the busiest</span><span>${when(bars[last][0] + width)}</span></div>`);
  if (first) el.querySelectorAll('.strip i').forEach((bar, i) => play(bar, [{ transform: 'scaleY(0)' }, { transform: 'none' }], { ms: 420, delay: i * 9 }));
}
export function brush(el) {
  const pos = e => Math.min(Math.max(e.clientX - el.getBoundingClientRect().left, PAD.l), span.w - PAD.r), time = x => span.t0 + (x - PAD.l) / (span.w - PAD.l - PAD.r) * (span.t1 - span.t0);
  el.addEventListener('pointerdown', e => { if (span && e.button === 0) { drag = { x: pos(e), moved: false }; el.setPointerCapture(e.pointerId); e.preventDefault(); } });
  el.addEventListener('pointermove', e => {
    if (!drag || !span) return;
    const x = pos(e), s = el.querySelector('#sel'); drag.moved ||= Math.abs(x - drag.x) > 5;
    if (drag.moved && s) { s.setAttribute('x', Math.min(x, drag.x)); s.setAttribute('width', Math.abs(x - drag.x)); }
  });
  el.addEventListener('pointercancel', () => { drag = null; });
  el.addEventListener('pointerup', e => {
    const d = drag; drag = null;
    if (!d || !span) return;
    // Capturing the pointer keeps the click from reaching the mark under it, so follow it here.
    if (!d.moved) { const mark = document.elementsFromPoint(e.clientX, e.clientY).map(n => n.closest?.('a')).find(Boolean); if (mark) go(mark.getAttribute('href')); return; }
    const [a, b] = [d.x, pos(e)].sort((p, q) => p - q);
    go(here({ from: time(a).toFixed(2), to: time(b).toFixed(2), last: '', page: '' }));
  });
}
/** One measure over time as a filled line. `limit` is drawn as the top of the scale when the values come near it. */
export function series(rows, { key, text, limit = null, height = 96 }) {
  const v = rows.map(r => +r[key] || 0), high = Math.max(...v, 1e-9), top = limit && high > limit / 4 ? Math.max(limit, high) : high * 1.15, t0 = rows[0].wall, t1 = Math.max(rows.at(-1).wall, t0 + 1e-3);
  const x = r => ((r.wall - t0) / (t1 - t0) * 1000).toFixed(1), y = n => (100 - n / top * 100).toFixed(2), line = rows.map((r, i) => `${x(r)} ${y(v[i])}`).join('L'), every = Math.ceil(rows.length / 80);
  return `<div class="series"><div class="scale"><span>${text(top)}</span><span>0</span></div><div class="plot" style="height:${height}px"><svg viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label="From ${text(Math.min(...v))} to ${text(high)}, now ${text(v.at(-1))}"><path d="M0 100L${line}L1000 100z" class="fill"/><path d="M${line}" class="line"/></svg>${rows.map((r, i) => i % every ? '' : `<i style="left:${x(r) / 10}%;width:${100 * every / rows.length}%" data-tip="${text(v[i])}\nAt\t${when(r.wall)}"></i>`).join('')}</div></div><div class="ends"><span>${when(t0)}</span><span>Now ${text(v.at(-1))}, highest ${text(high)}</span><span>${when(t1)}</span></div>`;
}
/** A pipeline's newest runs as bars. `me` marks one of them. */
export function bars(runs, { me = '', height = 72 } = {}) {
  const top = Math.max(...runs.map(r => r.ms), 1);
  return `<div class="hist" style="height:${height}px;max-width:${runs.length * 26}px">${runs.map(r => `<a href="${esc(href('run', r.id))}" class="${r.id === me ? 'me ' : ''}${esc(r.status)}" style="height:${Math.max(3, r.ms / top * 100).toFixed(1)}%" data-tip="${ms(r.ms)}\nStarted\t${when(r.start)}${r.status === 'failed' ? '\nResult\tfailed' : ''}" aria-label="Run at ${when(r.start)}, ${ms(r.ms)}${r.status === 'failed' ? ', failed' : ''}"></a>`).join('')}</div>`;
}
export const spark = trend => { const top = Math.max(...trend.map(t => t[2]), 1); return trend.length < 2 ? '' : `<span class="spark" role="img" aria-label="Durations of the last ${trend.length} runs">${trend.map(([, status, v]) => `<i class="${esc(status)}" style="height:${Math.max(8, v / top * 100).toFixed(0)}%"></i>`).join('')}</span>`; };
