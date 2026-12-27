/** Two runs side by side. Steps are paired by what they do, because one query can be planned differently each time. */
import { bytes, count, esc, ms, plural, when } from '../core/format.js';
import { $, go, here, href, put, route } from '../core/ui.js';
import { detail, kind } from '../core/words.js';

export function pairSteps(a, b) {
  const key = (o, seen) => { const k = `${o.kind}|${o.detail}`, n = (seen.get(k) || 0) + 1; seen.set(k, n); return `${k}|${n}`; };
  const sa = new Map(), sb = new Map(), right = new Map(b.map(o => [key(o, sb), o])), out = [];
  for (const o of a) { const k = key(o, sa); out.push([o, right.get(k) || null]); right.delete(k); }
  return [...out, ...[...right.values()].map(o => [null, o])];
}
const change = (a, b) => a == null || b == null ? '' : Math.abs(b - a) < 1 || (a && Math.abs(b / a - 1) < .05) ? '<span class="d">about the same</span>' : `<span class="${b > a ? 'warn' : ''}">${b > a ? '+' : '-'}${ms(Math.abs(b - a))}${a >= 1 ? `, ${(b / a).toFixed(b / a < 10 ? 1 : 0)}x` : ''}</span>`;

export const wants = () => { const { a, b } = route().params; return a && b ? { a: `/api/query/${encodeURIComponent(a)}`, b: `/api/query/${encodeURIComponent(b)}` } : {}; };
export function mount(el) {
  el.innerHTML = '<div class="page" id="cp"></div>';
  el.addEventListener('change', e => { if (e.target.dataset.side) go(here({ [e.target.dataset.side]: e.target.value })); });
}
export function draw({ a: first, b: second }) {
  const a = first?.data, b = second?.data;
  if (!a?.summary || !b?.summary) return put($('#cp'), `<h1>Compare runs</h1><p class="empty">${first?.loading || second?.loading ? 'Loading.' : 'Batcher does not have both of these runs. <a href="#/runs">Choose two runs</a>'}</p>`);
  const x = a.summary, y = b.summary, same = x.pipeline === y.pipeline, cost = p => Math.abs((p[1]?.elapsed_ms || 0) - (p[0]?.elapsed_ms || 0));
  const pairs = pairSteps(a.profile?.ops || [], b.profile?.ops || []).sort((p, q) => cost(q) - cost(p)), odd = pairs.filter(([p, q]) => !p || !q).length;
  const choose = (side, r) => `<select data-side="${side}" data-key="${side}" aria-label="${side === 'a' ? 'First' : 'Second'} run">${[...r.siblings].reverse().map(s => `<option value="${esc(s.query_id)}"${s.query_id === r.query_id ? ' selected' : ''}>${when(s.started_wall)}, ${ms(s.total_ms)}</option>`).join('')}</select>`;
  const cell = (o, f) => o ? o.measured ? f(o) : '<span class="d">not timed</span>' : '<span class="d">no such step</span>';
  const facts = [['Duration', r => ms(r.duration), change(x.duration, y.duration)], ['CPU time', r => r.cpu == null ? '' : ms(r.cpu), change(x.cpu, y.cpu)], ['Rows read', r => r.read == null ? '' : count(r.read)], ['Rows returned', r => r.returned == null ? '' : count(r.returned)], ['Peak memory', r => r.memory ? bytes(r.memory) : ''], ['Used disk', r => r.spill ? bytes(r.spill) : r.spilled ? 'yes' : 'no'], ['Warnings', r => r.problems.map(w => esc(w.short)).join('<br>') || 'none']].filter(([, f]) => f(x) || f(y));
  put($('#cp'), `<h1>${same ? `Two runs of ${esc(x.title)}` : 'Compare runs'}</h1><p class="d">${same ? esc(x.about) : `${esc(x.title)}, and ${esc(y.title)}`}</p>
  ${same ? '' : '<p class="say">These are different pipelines, so only steps that do exactly the same thing are paired.</p>'}
  <section class="scroll"><table class="cmp"><thead><tr><th scope="col"></th><th scope="col">${choose('a', a)}</th><th scope="col">${choose('b', b)}</th><th scope="col">Change</th></tr></thead><tbody>${facts.map(([l, f, c]) => `<tr><th scope="row">${l}</th><td>${f(x)}</td><td>${f(y)}</td><td>${c || ''}</td></tr>`).join('')}<tr><th scope="row"></th><td><a href="${esc(href('run', x.id))}">Open run</a></td><td><a href="${esc(href('run', y.id))}">Open run</a></td><td></td></tr></tbody></table></section>
  <section><div class="sh"><h2>Steps</h2><span class="d">${odd ? `Planned differently: ${plural(odd, 'step')} in only one run` : 'Largest change in CPU time first'}</span></div><div class="scroll"><table class="cmp"><thead><tr><th scope="col">Step</th><th scope="col" class="n">CPU, first</th><th scope="col" class="n">CPU, second</th><th scope="col">Change</th><th scope="col" class="n">Rows, first</th><th scope="col" class="n">Rows, second</th></tr></thead><tbody>${pairs.map(([p, q]) => { const o = p || q; return `<tr><td>${esc(kind(o.kind))} <span class="c">${esc(detail(o, (p ? a : b).sources))}</span></td><td class="n">${cell(p, s => ms(s.elapsed_ms))}</td><td class="n">${cell(q, s => ms(s.elapsed_ms))}</td><td>${p?.measured && q?.measured ? change(p.elapsed_ms, q.elapsed_ms) : ''}</td><td class="n">${p?.measured ? count(p.rows_out) : ''}</td><td class="n">${q?.measured ? count(q.rows_out) : ''}</td></tr>`; }).join('') || '<tr><td colspan="6" class="d">Neither run recorded its steps.</td></tr>'}</tbody></table></div></section>`);
}
