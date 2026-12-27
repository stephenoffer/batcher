/** Every pipeline: search, filter, sort, saved views, export. */
import { get } from '../core/api.js';
import { spark } from '../core/chart.js';
import { ago, base, esc, full, ms, plural, stamp } from '../core/format.js';
import * as search from '../core/search.js';
import { columnMenu, listQuery, nextSort, pager, setColumn, table, toCSV } from '../core/table.js';
import { $, download, go, here, href, put, route, say } from '../core/ui.js';
import * as views from '../core/views.js';
import { nameOf, status } from '../core/words.js';
import { reflow } from '../look/motion.js';

export const star = p => `<button type="button" class="star" data-star="${esc(p.id)}" data-key="star-${esc(p.id)}" aria-pressed="${!!p.starred}" aria-label="${p.starred ? 'Remove star from' : 'Star'} ${esc(nameOf(p))}">${p.starred ? '★' : '☆'}</button>`;
export const tags = p => p.tags.map(t => `<a class="tag" href="${esc(href('pipelines', '', { q: search.token('tag', t) }))}">${esc(t)}</a>`).join('');
export const worst = r => { const w = r.problems.filter(p => p.severity !== 'info' && !(r.error && p.rule === 'failed')); return w.length ? `<span class="${w[0].severity === 'critical' ? 'bad' : 'warn'}">${esc(w[0].short)}</span>${w.length > 1 ? `<span class="d"> and ${w.length - 1} more</span>` : ''}` : ''; };

const COLUMNS = [
  { id: 'star', label: '', fixed: true, sort: false, cls: 'sc', cell: star, csv: p => p.starred ? 'yes' : '' },
  { id: 'name', label: 'Pipeline', fixed: true, cls: 'qc', cell: p => `<a class="q" href="${esc(href('pipeline', p.id))}">${esc(nameOf(p))}</a><span class="d">${esc(p.name ? p.title : p.about)}</span>${p.tags.length ? `<span class="tags">${tags(p)}</span>` : ''}`, csv: nameOf },
  { id: 'status', label: 'Status', cell: p => status(p.status), csv: p => p.status },
  { id: 'last', label: 'Last run', down: true, cell: p => p.last ? `<span title="${esc(stamp(p.last))}">${ago(p.last)}</span>` : '', csv: p => p.last ? new Date(p.last * 1000).toISOString() : '' },
  { id: 'trend', label: 'Recent runs', sort: false, cell: p => spark(p.trend), csv: p => p.trend.map(t => Math.round(t[2])).join(' '), unit: 'ms' },
  { id: 'runs', label: 'Runs', n: true, cell: p => p.runs ? full(p.runs) : '' },
  { id: 'failed', label: 'Failed', n: true, cell: p => p.failed ? `<span class="bad">${full(p.failed)}</span>` : '' },
  { id: 'median', label: 'Median', n: true, unit: 'ms', cell: p => p.median == null ? '' : ms(p.median) },
  { id: 'p95', label: '95th percentile', n: true, off: true, unit: 'ms', hint: 'Needs at least 20 finished runs', cell: p => p.p95 == null ? '' : ms(p.p95) },
  { id: 'total', label: 'Total time', n: true, unit: 'ms', cell: p => p.total ? ms(p.total) : '' },
  { id: 'warnings', label: 'Warnings', sort: false, cls: 'wc', cell: worst, csv: p => p.problems.map(x => x.short).join('; ') },
  { id: 'sources', label: 'Reads from', sort: false, off: true, cell: p => `<span class="d">${esc(p.sources.map(base).join(', '))}</span>`, csv: p => p.sources.join('; ') },
  { id: 'label', label: 'Label', off: true, cell: p => esc(p.label) },
  { id: 'first_seen', label: 'First seen', off: true, down: true, cell: p => p.first_seen ? stamp(p.first_seen) : '', csv: p => p.first_seen ? new Date(p.first_seen * 1000).toISOString() : '' },
  { id: 'id', label: 'ID', sort: false, off: true, cell: p => `<span class="c">${esc(p.id)}</span>` },
];
const TABS = [['', 'All'], ['failing', 'Failing'], ['running', 'Running'], ['ok', 'OK'], ['idle', 'No recent run']];
const statusOf = q => /(?:^|\s)status:(\w+)/.exec(q || '')?.[1] || '';

export const wants = () => ({ list: `/api/catalog?${listQuery()}`, fields: '/api/fields' });
export function mount(el) {
  el.innerHTML = `<h1 class="sr">Pipelines</h1><div class="tools">${search.markup('Search by name, table, column or tag')}<div class="seg" role="group" aria-label="Status">${TABS.map(([v, t]) => `<button type="button" data-status="${v}">${t}</button>`).join('')}</div><span class="grow"></span>${views.markup}<details class="menu right" id="cols"><summary>Columns</summary><div class="pop" id="clist"></div></details><button type="button" id="csv">Export CSV</button></div><div class="chips" id="chips"></div><div id="list"></div>`;
  search.bind(el, 'pipelines'); views.bind(el, 'pipelines'); bindList(el, 'pipelines', COLUMNS, '/api/catalog');
  el.addEventListener('click', e => { const b = e.target.closest('[data-status]'); if (b) search.set([(route().params.q || '').replace(/(?:^|\s)-?status:\S+/g, '').trim(), b.dataset.status && `status:${b.dataset.status}`].filter(Boolean).join(' ')); });
}
/** What both lists share: sorting, columns, chips, rows as links, export of every match. */
export function bindList(el, name, columns, url, extra = () => ({})) {
  $('#cols', el).addEventListener('toggle', () => put($('#clist'), columnMenu(name, columns)));
  el.addEventListener('change', e => { if (e.target.dataset.col) { setColumn(name, e.target.dataset.col, e.target.checked); dispatchEvent(new Event('batcher:draw')); } });
  el.addEventListener('click', e => {
    const s = e.target.closest('[data-sort]'), chip = e.target.closest('[data-chip]'), row = e.target.closest('tr[data-href]');
    if (s) go(here({ sort: nextSort(route().params.sort || (name === 'runs' ? '-started' : '-last'), s.dataset.sort, s.dataset.down), page: '' }));
    else if (chip) search.set(search.removeTerm(route().params.q || '', chip.dataset.chip));
    else if (e.target.closest('[data-do=clear]')) go(href(route().page));
    else if (row && !e.target.closest('a,button,input,label') && !String(getSelection())) go(row.dataset.href);
  });
  $('#csv', el).addEventListener('click', async e => {
    e.target.disabled = true;
    try {
      const all = await get(`${url}?${listQuery(route().params, { limit: 10000, offset: '', ...extra() })}`);
      download(`batcher-${name}.csv`, toCSV(all.rows, columns.filter(c => c.id !== 'spark')), 'text/csv');
      say(all.matched > all.rows.length ? `Exported the first ${full(all.rows.length)} of ${full(all.matched)}` : `Exported ${plural(all.rows.length, name.slice(0, -1))}`);
    } catch { say('Could not export: Batcher did not answer'); } finally { e.target.disabled = false; }
  });
}
export function draw({ list, fields }) {
  search.setFields(fields.data); search.sync();
  const p = route().params, d = list.data, on = statusOf(p.q);
  document.querySelectorAll('[data-status]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.status === on)));
  if (!d) return put($('#list'), `<p class="empty">${list.failed ? 'Batcher is not answering. The page keeps trying.' : 'Loading pipelines.'}</p>`);
  put($('#chips'), `${search.chips(d)}${d.terms.length > 1 ? '<button type="button" class="plain" data-do="clear">Clear all</button>' : ''}<span class="count">${d.matched === d.total ? plural(d.total, 'pipeline') : `${full(d.matched)} of ${plural(d.total, 'pipeline')}`}</span>`);
  reflow($('#list'), () => put($('#list'), d.rows.length ? table({ name: 'pipelines', columns: COLUMNS, rows: d.rows, sort: p.sort || '-last', link: r => href('pipeline', r.id) }) + pager(d, 'pipeline') : `<p class="empty">${d.total ? `No pipeline matches. <button type="button" data-do="clear">Clear the search</button>` : 'No pipelines yet. <a href="#/">See how to run a query</a>'}</p>`));
}
