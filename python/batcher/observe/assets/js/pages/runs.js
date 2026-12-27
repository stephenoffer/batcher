/** Every run: search, filter, time range, sort, chart, compare, export. */
import { brush, dragging, draw as drawChart } from '../core/chart.js';
import { against, ago, base, bytes, count, esc, full, ms, plural, stamp, when } from '../core/format.js';
import * as search from '../core/search.js';
import { listQuery, pager, table } from '../core/table.js';
import { $, go, here, href, put, route } from '../core/ui.js';
import * as views from '../core/views.js';
import { status } from '../core/words.js';
import { bindPicker, picker } from '../run/share.js';
import { reflow } from '../look/motion.js';
import { bindList, worst } from './pipelines.js';

export const COLUMNS = [
  { id: 'title', label: 'Query', fixed: true, cls: 'qc', cell: r => `<a class="q" href="${esc(href('run', r.id))}">${esc(r.title)}</a><span class="d${r.error ? ' bad' : ''}">${esc(r.error ? r.error.split('\n')[0] : r.about)}</span>` },
  { id: 'status', label: 'Status', cell: r => status(r.status), csv: r => r.status },
  { id: 'started', label: 'Started', down: true, cell: r => `<span title="${esc(stamp(r.started))}, ${ago(r.started)}">${when(r.started)}</span>`, csv: r => new Date(r.started * 1000).toISOString() },
  { id: 'duration', label: 'Duration', n: true, unit: 'ms', cell: r => ms(r.duration) },
  { id: 'ratio', label: 'Against usual', down: true, hint: 'Compared with the median of earlier runs of the same pipeline', cell: r => r.ratio == null ? '' : `<span class="${r.ratio >= 1.5 ? 'warn' : 'd'}">${against(r.ratio)}</span>` },
  { id: 'read', label: 'Rows read', n: true, cell: r => r.read == null ? '' : count(r.read) },
  { id: 'returned', label: 'Returned', n: true, hint: 'Rows returned', cell: r => r.returned == null ? '' : count(r.returned) },
  { id: 'cpu', label: 'CPU time', n: true, unit: 'ms', cell: r => r.cpu == null ? '' : ms(r.cpu) },
  { id: 'memory', label: 'Peak memory', n: true, unit: 'bytes', off: true, cell: r => r.memory ? bytes(r.memory) : '' },
  { id: 'spill', label: 'Spilled', n: true, unit: 'bytes', off: true, cell: r => r.spill ? bytes(r.spill) : '' },
  { id: 'warnings', label: 'Warnings', sort: false, cls: 'wc', cell: worst, csv: r => r.problems.map(p => p.short).join('; ') },
  { id: 'sources', label: 'Reads from', sort: false, off: true, cell: r => `<span class="d">${esc(r.sources.map(base).join(', '))}</span>`, csv: r => r.sources.join('; ') },
  { id: 'label', label: 'Label', off: true, cell: r => esc(r.label) },
  { id: 'id', label: 'Run ID', off: true, cell: r => `<span class="c">${esc(r.id)}</span>` },
];
const RANGES = [['', 'Any time'], ['3600', 'Last hour'], ['86400', 'Last 24 hours'], ['604800', 'Last 7 days'], ['2592000', 'Last 30 days']];
/** Runs ticked for comparing, with enough to name them. */
const picked = new Map();

export const wants = () => ({ list: `/api/runs?${listQuery(route().params, { pipeline: route().params.pipeline })}`, fields: '/api/fields' });
export function mount(el) {
  picked.clear();
  el.innerHTML = `<h1 class="sr">Runs</h1><div class="tools">${search.markup('Search by query, table, column or error')}<select id="last" aria-label="Time range">${RANGES.map(([v, t]) => `<option value="${v}">${t}</option>`).join('')}<option value="span" hidden>Chosen on the chart</option></select><span class="grow"></span>${views.markup}<details class="menu right" id="cols"><summary>Columns</summary><div class="pop" id="clist"></div></details><button type="button" id="csv">Export CSV</button>${picker}</div><div class="chips" id="chips"></div><div id="chart"></div><div id="list"></div><div id="cmpbar" role="status" hidden></div>`;
  search.bind(el, 'runs'); views.bind(el, 'runs'); brush($('#chart'));
  bindList(el, 'runs', COLUMNS, '/api/runs', () => ({ pipeline: route().params.pipeline }));
  $('#last').addEventListener('change', e => go(here({ last: e.target.value, from: '', to: '', page: '' })));
  bindPick(el); bindPicker(el);
}
export function bindPick(el) {
  el.addEventListener('change', e => {
    const id = e.target.dataset.pick;
    if (!id) return;
    if (e.target.checked) { picked.set(id, 1); if (picked.size > 2) picked.delete([...picked.keys()][0]); } else picked.delete(id);
    dispatchEvent(new Event('batcher:draw'));
  });
  el.addEventListener('click', e => { if (e.target.closest('[data-do=unpick-all]')) { picked.clear(); dispatchEvent(new Event('batcher:draw')); } if (e.target.closest('[data-do=span]')) go(here({ from: '', to: '', page: '' })); });
}
export const pick = () => ({ on: picked, label: r => `Compare ${r.title} from ${when(r.started)}` });
export function drawPick() {
  const ids = [...picked.keys()], bar = $('#cmpbar');
  bar.hidden = !ids.length;
  put(bar, ids.length === 2 ? `<span>2 runs chosen</span><a class="btn go" href="${esc(href('compare', '', { a: ids[0], b: ids[1] }))}">Compare them</a><button type="button" data-do="unpick-all">Clear</button>` : `<span>Choose one more run to compare</span><button type="button" data-do="unpick-all">Clear</button>`);
}
export function draw({ list, fields }) {
  search.setFields(fields.data); search.sync();
  const p = route().params, d = list.data;
  $('#last').value = p.from ? 'span' : p.last || '';
  if (!d) return put($('#list'), `<p class="empty">${list.failed ? 'Batcher is not answering. The page keeps trying.' : 'Loading runs.'}</p>`);
  put($('#chips'), `${search.chips(d)}${p.from ? `<button type="button" data-do="span" aria-label="Remove time range">${when(+p.from)} to ${when(+p.to)} <span aria-hidden="true">×</span></button>` : ''}${d.terms.length + !!p.from > 1 ? '<button type="button" class="plain" data-do="clear">Clear all</button>' : ''}<span class="count">${d.matched === d.total ? plural(d.total, 'run') : `${full(d.matched)} of ${plural(d.total, 'run')}`}${d.counts.failed ? `, ${full(d.counts.failed)} failed` : ''}</span>`);
  if (!dragging()) drawChart($('#chart'), d.chart, $('#chart').parentElement.clientWidth - 40);
  reflow($('#list'), () => put($('#list'), d.rows.length ? table({ name: 'runs', columns: COLUMNS, rows: d.rows, sort: p.sort || '-started', link: r => href('run', r.id), pick: pick() }) + pager(d, 'run') : `<p class="empty">${d.total ? `No run matches. <button type="button" data-do="clear">Clear the search</button>` : 'No runs yet. <a href="#/">See how to run a query</a>'}</p>`));
  drawPick();
}
