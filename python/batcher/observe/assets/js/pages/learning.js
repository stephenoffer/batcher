/** What the optimizer has learned from past runs, and uses to plan the next ones. */
import { base, bytes, count, esc, full, ms, pct, plural } from '../core/format.js';
import { $, go, here, href, put, route } from '../core/ui.js';
import { kind, snake } from '../core/words.js';
import { glide, swap } from '../look/motion.js';

const TABS = [['', 'Overview'], ['estimates', 'Row estimates'], ['tables', 'Tables and columns'], ['choices', 'Strategies'], ['costs', 'Costs'], ['stored', 'Everything stored']];
const tab = () => { const t = route().params.tab || ''; return TABS.some(([id]) => id === t) ? t : ''; };
export const ARMS = { one_shot: 'Plan once', staged: 'Plan in stages', hash: 'Hash join', broadcast: 'Broadcast join', sort_merge: 'Sort-merge join' };
const PRICE = { scan_row: 'Read a row', filter_row: 'Filter a row', project_row: 'Compute a column', hash_build_row: 'Add a row to a hash table', hash_probe_row: 'Look a row up in a hash table', output_row: 'Return a row', sort_row: 'Sort a row', distinct_row: 'Check a row is distinct', union_row: 'Combine a row', map_row: 'Pass a row to a Python function', bytes_per_row: 'Assumed bytes per row' };
const table = (head, rows, none) => `<div class="scroll"><table class="data wide"><thead><tr>${head.map(([t, n]) => `<th scope="col" class="${n ? 'n' : ''}">${t}</th>`).join('')}</tr></thead><tbody>${rows.join('') || `<tr><td colspan="${head.length}" class="d">${none}</td></tr>`}</tbody></table></div>`;
/** What a measurement is about: a pipeline, a step of one, or a shape no kept run explains. */
const about = s => {
  const what = s.kind ? kind(s.kind) : '', to = s.run ? href('run', s.run, s.op == null ? {} : { tab: 'plan', step: s.op }) : s.pipeline ? href('pipeline', s.pipeline) : '';
  const name = s.pipeline ? s.title : s.title ? `${what || 'Part'} in ${s.title}` : `${what || 'Query'} no longer kept`;
  return `${to ? `<a href="${esc(to)}">${esc(name)}</a>` : esc(name)}<span class="c block">${esc(s.signature)}</span>`;
};
export const factor = m => m < 1.1 ? 'on target' : `${m < 10 ? m.toFixed(1) : count(m)}x off`;

export const wants = () => { const { family } = route().params, out = { report: '/api/learning' }; if (tab() === 'stored' && family) out.entries = `/api/learning/entries?family=${encodeURIComponent(family)}`; return out; };
export function mount(el) {
  el.innerHTML = '<div class="page"><h1>Learning</h1><p class="say">Batcher measures every run and plans the next one with what it saw. This is what it knows.</p><div class="tabs" id="le-tabs"></div><div class="tools flat" id="le-tools" hidden><input id="lq" type="search" placeholder="Find a table or a column" aria-label="Find a table or a column"></div><div id="le"></div></div>';
  $('#lq').value = route().params.q || '';
  $('#lq').addEventListener('input', e => go(here({ q: e.target.value }), { replace: true }));
}
export function draw({ report, entries }) {
  const on = tab(), d = report.data;
  glide($('#le-tabs'), () => put($('#le-tabs'), TABS.map(([id, t]) => `<a href="${esc(href('learning', '', { tab: id }))}"${id === on ? ' aria-current="page"' : ''}>${t}</a>`).join('')));
  $('#le-tools').hidden = on !== 'tables'; swap($('#le'), on);
  put($('#le'), !d ? `<p class="empty">${report.failed ? 'Batcher is not answering. The page keeps trying.' : 'Loading.'}</p>` : d.empty ? '<p class="empty">This process has not run a query yet. Run one, and what Batcher learned from it appears here.</p>' : { '': overview, estimates, tables, choices, costs, stored }[on](d, entries?.data));
}
function accuracy(e) {
  if (!e.judged) return '<p class="d">No estimate has been checked against a run yet. Steps whose size is known exactly are not counted.</p>';
  return `<p>${pct(e.close / e.judged)} of the last ${plural(e.judged, 'estimate')} were within a factor of two of the truth${e.far ? `, and <span class="warn">${full(e.far)} missed by ten or more</span>` : ''}. This is before any learned correction, so it shows how good the statistics alone are.</p>${e.trend.length > 1 ? `<div class="hist" style="height:88px;max-width:${e.trend.length * 56}px" role="img" aria-label="Share of estimates within a factor of two, oldest first">${e.trend.map(t => `<i style="height:${Math.max(3, t.close * 100).toFixed(1)}%" data-tip="${pct(t.close)} within a factor of two\nOut of\t${plural(t.seen, 'estimate')}"></i>`).join('')}</div><p class="d">Share within a factor of two, oldest first.</p>` : ''}`;
}
function overview(d) {
  const s = d.store, fact = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`, n = d.totals, wins = [...d.joins, ...d.routes].filter(x => x.arms.length > 1).length;
  return `<dl class="facts">${fact('Recent steps measured', full(n.measured))}${fact('Query shapes known', full(n.shapes))}${fact('Tables known', full(n.tables))}${fact('Columns known', full(n.columns))}${fact('Strategies compared', full(wins))}${fact('Entries stored', full(n.entries))}</dl>
  <section><h2>How good the row estimates are</h2>${accuracy(d.estimates)}<p><a href="#/learning?tab=estimates">See each estimate</a></p></section>
  <section><h2>Where this is kept</h2>${s.durable ? `<p>In ${esc(s.backend)}${s.location ? ` at <span class="c">${esc(s.location)}</span>` : ''}, so later processes start with it.</p>` : s.failed ? `<p class="warn">In this process only, and lost when it ends. The ${esc(s.backend)} store${s.location ? ` at <span class="c">${esc(s.location)}</span>` : ''} could not be opened.</p>` : '<p>In this process only. It is lost when the process ends, and the next one starts from nothing. To keep it between runs:</p><pre class="code">from batcher.config import set_option\nset_option("metadata.backend", "sqlite")</pre>'}</section>`;
}
function estimates({ estimates: e }) {
  const rows = e.shapes.map(s => `<tr><td>${about(s)}</td><td class="n">${full(s.expected)}</td><td class="n">${full(s.actual)}</td><td class="n ${s.miss >= 10 ? 'warn' : ''}">${factor(s.miss)}</td><td class="n d">${s.seen > 1 ? factor(s.first_miss) : ''}</td><td class="n">${s.correction == null ? '' : Math.abs(s.correction - 1) < .05 ? 'none needed' : `x ${s.correction.toFixed(2)}`}</td><td class="n">${full(s.seen)}</td></tr>`);
  return `<section><h2>Accuracy</h2>${accuracy(e)}</section><section><div class="sh"><h2>Each step</h2><span class="d">Worst first${e.total > e.shapes.length ? `, the first ${full(e.shapes.length)} of ${full(e.total)}` : ''}</span></div>${table([['Step'], ['Estimated rows', 1], ['Actual rows', 1], ['Last time', 1], ['First time', 1], ['Correction', 1], ['Measured', 1]], rows, 'Nothing has been compared yet.')}<p class="d">The estimate is the one made from statistics. The correction is what the optimizer multiplies the next one by.</p></section>`;
}
function tables(d) {
  const q = (route().params.q || '').toLowerCase(), found = d.tables.map(t => ({ ...t, hit: t.name.toLowerCase().includes(q) })).filter(t => t.hit || t.columns.some(c => c.name.toLowerCase().includes(q)));
  const known = c => [c.range && 'range', c.spread && 'distribution', c.common && plural(c.common, 'common value'), c.index && 'lookup filter'].filter(Boolean).join(', ');
  return `${d.totals.tables > d.tables.length ? `<p class="d">The largest ${full(d.tables.length)} of ${full(d.totals.tables)} tables.</p>` : ''}${d.values_shown ? '' : '<p class="d">Values from your data, such as a column\'s smallest and most common ones, are known but not shown. Setting observability.ui_result_rows shows them.</p>'}${found.map(t => `<section><div class="sh"><h2 class="wrap" data-tip="${esc(t.name)}">${esc(base(t.name))}</h2><span class="d">${esc(t.format)}${t.rows == null ? '' : `, ${plural(t.rows, 'row')}`}${t.bytes ? `, ${bytes(t.bytes)}` : ''}</span></div>${table([['Column'], ['Distinct values', 1], ['Nulls', 1], ['Bytes per value', 1], ['Also known']], t.columns.filter(c => t.hit || c.name.toLowerCase().includes(q)).map(c => `<tr><td class="c">${esc(c.name)}</td><td class="n">${c.distinct == null ? '' : `about ${count(c.distinct)}`}</td><td class="n">${c.nulls == null ? '' : full(c.nulls)}</td><td class="n">${c.bytes == null ? '' : (+c.bytes).toFixed(1)}</td><td>${known(c)}${Object.entries(c.values || {}).map(([k, v]) => `<span class="c block">${esc(k)} ${esc(v)}</span>`).join('')}</td></tr>`), 'No column is known yet.')}</section>`).join('') || `<p class="empty">${d.totals.tables ? 'No table or column matches.' : 'No table has been measured yet. Data already in memory has no name to list it by.'}</p>`}`;
}
/** Strategies side by side. Older runs count for less, so the count is a weight and is not shown as one. */
function arms(list) {
  const top = Math.max(...list.map(a => a.mean), 1e-9);
  return `<div class="arms">${list.map(a => `<div><span>${esc(ARMS[a.name] || a.name)}${list.length > 1 && a === list[0] ? ' <b>fastest</b>' : ''}</span><i><b style="width:${(a.mean / top * 100).toFixed(1)}%"></b></i><span>${ms(a.mean)}</span></div>`).join('')}</div>`;
}
function choices(d) {
  const where = x => x.cluster ? '<span class="tag">on the cluster</span>' : '', kept = d.shapes.filter(s => s.kept != null);
  return `<section><h2>Joins</h2><p class="d">Time each strategy took, per million rows read by the join. Every strategy gives the same answer. The optimizer may still pick another for a join of a different size, or to try it.</p>${table([['Join'], ['Strategies tried']], d.joins.map(j => `<tr><td>${j.run ? `<a href="${esc(href('run', j.run, { tab: 'plan' }))}">Join in ${esc(j.title || 'a run')}</a>` : 'Join no longer kept'} ${where(j)}<span class="c block">${esc(j.signature)}</span></td><td>${arms(j.arms)}</td></tr>`), 'No join has been timed. Batcher times a query with exactly one join, from its second run.')}</section>
  <section><h2>Planning once or in stages</h2><p class="d">Planning in stages stops to measure and plan again. It pays off when the first estimates are poor.</p>${table([['Query'], ['Ways tried']], d.routes.map(s => `<tr><td>${about(s)} ${where(s)}</td><td>${arms(s.arms)}</td></tr>`), 'No query has been timed yet.')}</section>
  <section><h2>How far each group-by shrinks its input</h2>${table([['Query'], ['Groups', 1], ['Rows kept', 1]], kept.map(s => `<tr><td>${about(s)}</td><td class="n">${full(s.rows)}</td><td class="n">${pct(s.kept, 1)}</td></tr>`), 'No group-by has been measured yet.')}</section>`;
}
function costs(d) {
  const moved = c => c.learned && c.shipped && Math.abs(c.learned / c.shipped - 1) > .02;
  return `<section><h2>How fast each step runs here</h2><p class="d">Rows per second of CPU time, from the middle run.</p>${table([['Step'], ['Rows per second', 1], ['Measured', 1]], d.speeds.map(s => `<tr><td>${esc(kind(snake(s.kind)))}</td><td class="n">${count(s.rate)}</td><td class="n">${full(s.seen)}</td></tr>`), 'Nothing has been measured on this machine yet.')}</section>
  <section><h2>What the optimizer charges for work</h2><p class="d">Relative prices it compares plans with. They are fitted to this machine once each kind of step has run enough.</p>${table([['Work'], ['Price now', 1], ['Price as shipped', 1]], d.costs.map(c => `<tr><td>${esc(PRICE[c.name] || c.name)}</td><td class="n">${moved(c) ? `<b>${c.learned.toFixed(2)}</b>` : c.learned.toFixed(2)}</td><td class="n d">${c.shipped.toFixed(2)}</td></tr>`), 'The prices are the ones Batcher ships with.')}</section>`;
}
function stored(d, found) {
  const { family } = route().params;
  return `<section><h2>Everything stored</h2><p class="d">Select a kind of entry to see exactly what is kept.</p>${table([['Kind'], ['What it is for'], ['Entries', 1]], d.families.map(f => `<tr class="${f.name === family ? 'sel' : ''}"><td><a class="c" href="${esc(href('learning', '', { tab: 'stored', family: f.name === family ? '' : f.name }))}">${esc(f.name)}</a></td><td>${esc(f.about)}</td><td class="n">${full(f.entries)}</td></tr>`), 'Nothing is stored yet.')}</section>${!family ? '' : `<section><div class="sh"><h2 class="c">${esc(family)}</h2><span class="d">${found?.total > found?.entries.length ? `First ${full(found.entries.length)} of ${full(found.total)}` : ''}</span></div>${!found || found.family !== family ? '<p class="d">Loading.</p>' : table([['Key'], ['Value']], found.entries.map(e => `<tr><td class="c">${esc(e.key)}</td><td class="c">${e.value == null ? '<span class="d">Holds values from your data, so it is not shown</span>' : esc(e.value)}</td></tr>`), 'It has no entries.')}</section>`}`;
}
