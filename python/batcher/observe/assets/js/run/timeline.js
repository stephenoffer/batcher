/** When each part of a run happened, and which steps cost the most. Pure. */
import { esc, ms, pct, plural } from '../core/format.js';
import { href } from '../core/ui.js';
import { detail, kind } from '../core/words.js';
import { share } from '../plan/steps.js';

/** What a phase is called on the page, where the terminal's 14-letter label is too terse. */
const PLAIN = { 'subplan reuse': 'Reusing shared parts', 'reading stats': 'Reading statistics', admission: 'Checking memory', spilling: 'Executing on disk', 'sizing fan-out': 'Choosing workers', 'on cluster': 'Running on the cluster', 'learning stats': 'Recording statistics' };
export const phase = label => PLAIN[label] || label.replace(/^./, c => c.toUpperCase());
/** Spans grouped by label, in the order each label first appears. */
export function lanes(spans) {
  const out = new Map();
  for (const s of spans) { if (!out.has(s.label)) out.set(s.label, []); out.get(s.label).push(s); }
  return [...out].map(([label, list]) => ({ label, spans: list, total: list.reduce((a, s) => a + (s.ms || 0), 0) }));
}
/** How a stage's partitions finished: the median, the last, and whether the last ones held it up. */
export function finishes(times) {
  const t = [...times].sort((a, b) => a - b), at = f => t[Math.min(t.length - 1, Math.floor(f * t.length))];
  return { median: at(.5), most: at(.9), last: t[t.length - 1], late: t.length >= 10 && t[t.length - 1] - t[0] > 2 * (at(.9) - t[0]) };
}
export function timeline(d, now) {
  const spans = d.timeline || [], stages = Object.entries(d.live?.partitions?.stages || {}).filter(([, s]) => s.finished?.length);
  if (!spans.length) return '';
  const end = Math.max(d.status === 'running' ? now : d.total_ms, 1e-6), at = v => `${Math.min(100, Math.max(0, v / end * 100)).toFixed(3)}%`;
  const row = (label, body, side) => `<div class="lane"><span>${esc(label)}</span><div class="rail">${body}</div><span class="n">${side}</span></div>`;
  const bar = s => { const long = s.ms ?? Math.max(end - s.at, 0); return `<i class="${s.ms == null ? 'open' : /execut|cluster|spill/.test(s.label) ? 'work' : ''}" style="left:${at(s.at)};width:${at(long)}" data-tip="${esc(`${phase(s.label)}\nTook\t${s.ms == null ? `${ms(long)} so far` : ms(s.ms)}\nStarted after\t${ms(s.at)}`)}"></i>`; };
  const parts = stages.map(([name, s]) => { const f = finishes(s.finished); return row(name, s.finished.map(t => `<b style="left:${at(t)}"></b>`).join(''), s.total ? `${s.done} of ${s.total}` : `${s.done}`) + `<p class="d">Half the partitions had finished after ${ms(f.median)}, and the last after ${ms(f.last)}.${f.late ? ' <span class="warn">The last few held this stage up, which usually means their data or their machine was uneven.</span>' : ''}</p>`; });
  return `<section><h2>Timeline</h2><div class="time">${lanes(spans).map(l => row(phase(l.label), l.spans.map(bar).join(''), l.spans.some(s => s.ms == null) ? 'now' : ms(l.total))).join('')}${parts.join('')}<div class="lane ends"><span></span><div><span>0</span><span>${ms(end)}</span></div><span></span></div></div></section>`;
}
/** The steps that used the most CPU, each a link to the step. */
export function costliest(d, cpu, n = 5) {
  const ops = (d.profile?.ops || []).filter(o => o.measured && o.elapsed_ms > 0).sort((a, b) => b.elapsed_ms - a.elapsed_ms).slice(0, n);
  if (ops.length < 2 || !cpu) return '';
  return `<section><div class="sh"><h2>Steps that cost the most</h2><span class="d">${plural(d.profile.ops.length, 'step')} in all</span></div><ul class="lines">${ops.map(o => `<li><a href="${esc(href('run', d.query_id, { tab: 'plan', step: o.op_id }))}"><span class="q">${esc(kind(o.kind))}</span><span class="d">${esc(detail(o, d.sources))}</span></a>${share(o.elapsed_ms / cpu, `${ms(o.elapsed_ms)}, ${pct(o.elapsed_ms / cpu)}`)}</li>`).join('')}</ul></section>`;
}
