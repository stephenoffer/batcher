/** The plan's steps as a table, and the details of one step. */
import { bytes, count, esc, full, ms, pct } from '../core/format.js';
import { put } from '../core/ui.js';
import { step } from '../core/steps.js';
import { detail, kind, miss, snake } from '../core/words.js';
import { icon, look } from '../look/icons.js';
import { found } from './graph.js';

const W = 230, at = (v, max) => 6 + Math.log10(Math.max(v, 1)) / Math.log10(Math.max(max, 10)) * (W - 12);
const BY = { cpu: o => o.elapsed_ms, rows: o => o.rows_out, estimate: miss };
function mark(o, max) {
  if (!o.measured) return '';
  const a = at(o.rows_out, max), c = miss(o) >= 10 ? 'var(--mark)' : 'var(--blue)', e = o.est_rows == null ? null : at(o.est_rows, max);
  return `<svg width="${W}" height="18" role="img" aria-label="${full(o.rows_out)} rows${e == null ? '' : `, ${full(o.est_rows)} expected`}"><line x1="6" x2="${W - 6}" y1="9" y2="9" style="stroke:var(--track)"/>${e == null ? '' : `<line x1="${e}" x2="${a}" y1="9" y2="9" style="stroke:${c};stroke-width:2"/><line x1="${e}" x2="${e}" y1="3" y2="15" style="stroke:var(--ink2);stroke-width:2"/>`}<circle cx="${a}" cy="9" r="4.5" style="fill:${c}"/></svg>`;
}
export const share = (f, text) => `<div class="cpu"><i><b style="width:${Math.min(100, Math.max(0, f || 0) * 100).toFixed(1)}%"></b></i><span>${text}</span></div>`;

/** `s`: {ops, cpu, sort, search, selected, sources} */
export function drawSteps(el, { ops, cpu, sort, search, selected, sources }) {
  const max = Math.max(...ops.flatMap(o => [o.rows_out || 0, o.est_rows || 0]), 10), flat = sort in BY, value = o => o.measured ? BY[sort](o) : -1;
  const rows = (flat ? [...ops].sort((a, b) => value(b) - value(a)) : ops).filter(o => !search || found(o, search, sources));
  const th = (id, label, cls = '') => `<th scope="col" class="${cls}" aria-sort="${sort === id ? 'descending' : 'none'}"><button type="button" data-psort="${id}" data-key="ps-${id}">${label}${sort === id ? '<span aria-hidden="true"> ↓</span>' : ''}</button>`;
  const ticks = []; for (let p = 0; p <= Math.log10(max); p += 3) ticks.push(`<text x="${at(10 ** p, max)}" y="11" style="fill:var(--ink2);font-size:11px;text-anchor:${p ? 'middle' : 'start'}">${count(10 ** p)}</text>`);
  put(el, `<div class="scroll"><table class="plan"><thead><tr><th scope="col">Step</th>${th('cpu', 'CPU time')}</th>${th('rows', 'Rows out', 'n')}</th>${th('estimate', 'Expected (bar) and actual (dot) rows')}<svg width="${W}" height="14" aria-hidden="true">${ticks.join('')}</svg></th></tr></thead><tbody>${rows.map(o => `<tr data-step="${+o.op_id}" data-key="t-${+o.op_id}" tabindex="0" class="${o.op_id === selected ? 'sel' : ''}"><td><div style="padding-left:${flat ? 0 : (o.depth || 0) * 18}px">${badge(o)}${esc(kind(o.kind))} <span class="c">${esc(detail(o, sources))}</span></div></td><td>${share(cpu ? o.elapsed_ms / cpu : 0, o.measured ? ms(o.elapsed_ms) : '<span class="d">not timed</span>')}</td><td class="n">${o.measured ? count(o.rows_out) : ''}</td><td>${mark(o, max)}</td></tr>`).join('') || '<tr><td colspan="4" class="d">No step matches.</td></tr>'}</tbody></table></div>`);
}

const badge = o => { const { name, hue } = look(snake(o.kind)); return `<span class="badge" style="color:${hue}">${icon(name, 14)}</span>`; };
const CHANGE = { added: 'The optimizer added this step.', moved: 'The optimizer moved this step.' };
export function stepPanel(o, { cpu, sources, problems = [], change, written }) {
  const m = o.metrics || {};
  const rows = written ? [] : [['Rows in', o.rows_in == null ? '' : full(o.rows_in)], ['Rows out', full(o.rows_out)], ['Rows expected', o.est_rows == null ? 'no estimate' : full(o.est_rows)], ['CPU time', ms(o.elapsed_ms)], ['Share of CPU time', cpu ? pct(o.elapsed_ms / cpu) : ''], ['Threads', o.threads], ['Output size', o.result_bytes ? bytes(o.result_bytes) : ''], ['Spilled', o.spilled ? bytes(o.spill_bytes) === '—' ? 'yes' : bytes(o.spill_bytes) : 'no'], ['Algorithm', o.algorithm], ['Ran on', o.backend], ['Pushed down', o.pushed], ['Expectation from', o.provenance === 'default' ? 'a default guess' : o.provenance], ...Object.entries(m).map(([k, v]) => [k.replace(/_/g, ' ').replace(/^./, c => c.toUpperCase()), typeof v === 'number' ? full(v) : String(v)])].filter(([, v]) => v !== '' && v != null);
  const about = step(snake(o.kind));
  return `<div class="top">${badge(o)}<div><h2>${esc(kind(o.kind))}</h2><p class="c">${esc(detail(o, sources))}</p></div><button type="button" data-do="unpick" aria-label="Close step details">Close</button></div>${CHANGE[change?.change] ? `<p>${CHANGE[change.change]}</p>` : ''}${problems.map(w => `<p class="warn">${esc(w.text)}</p>`).join('')}${written ? '<p class="d">This is the plan before optimizing, so it has no measurements.</p>' : o.measured ? `<dl>${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')}</dl>` : '<p class="d">Batcher did not measure this step.</p>'}${about ? `<p class="d about">${esc(about[1])} <b>If it is slow:</b> ${esc(about[2])}</p>` : ''}`;
}
