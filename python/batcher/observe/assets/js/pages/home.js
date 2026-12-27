/** The front page: what needs attention, what is running, and the way in for somebody new. */
import { activity, spark } from '../core/chart.js';
import { ago, base, esc, full, ms, plural } from '../core/format.js';
import { $, copy, href, put } from '../core/ui.js';
import { nameOf, status } from '../core/words.js';
import { reflow } from '../look/motion.js';
import { star } from './pipelines.js';

const SNIPPET = `import batcher as bt

bt.start_ui()

orders = bt.from_pydict({
    "region": ["north", "south", "north"],
    "revenue": [120, 80, 45],
})
orders.group_by("region").agg(revenue=bt.col("revenue").sum()).collect()`;

export const wants = () => ({ home: '/api/home' });
export function mount(el) {
  el.innerHTML = '<div class="page" id="hm"></div>';
  el.addEventListener('click', e => { if (e.target.closest('[data-do=snippet]')) copy(SNIPPET, 'the example'); });
}
const line = (to, main, sub, side, mid = '', flip = '') => `<li${flip ? ` data-flip="${esc(flip)}"` : ''}><a href="${esc(to)}"><span class="q">${main}</span><span class="d">${sub}</span></a>${mid}<span class="end">${side}</span></li>`;
const block = (title, items, more = '') => items.length ? `<section><div class="sh"><h2>${title}</h2>${more}</div><ul class="lines">${items.join('')}</ul></section>` : '';
const problem = p => p.problems.find(x => x.severity !== 'info') || p.problems[0];

export function draw({ home }) {
  const d = home.data;
  if (!d) return put($('#hm'), home.failed ? '<p class="empty">Batcher is not answering. The page keeps trying.</p>' : '<p class="empty">Loading.</p>');
  if (!d.runs && !d.pipelines) return put($('#hm'), `<h1>Run a query to see it here</h1><p class="say">Batcher records every query this process runs. Each one appears here within a couple of seconds, with its plan, timings, warnings and log.</p><pre class="code">${esc(SNIPPET)}</pre><p><button type="button" class="go" data-do="snippet">Copy the example</button></p><p class="say d">Runs are also kept on disk, so ones from earlier sessions appear here too. <a href="#/help">What the words on these pages mean</a></p>`);
  const t = d.day, lead = t.runs ? `${plural(t.runs, 'run')} in the last 24 hours${t.failed ? `, <a href="${esc(href('runs', '', { q: 'status:failed', last: 86400 }))}">${full(t.failed)} failed</a>` : ', none failed'}, taking ${ms(t.time)} in all.` : 'No runs in the last 24 hours.';
  if (!$('#h-act')) $('#hm').innerHTML = '<div id="h-head"></div><div id="h-needs"></div><section id="h-panel" hidden><div class="sh"><h2>Recent activity</h2><span class="d">Select a bar to see its runs</span></div><div id="h-act"></div></section><div id="h-rest"></div>';
  put($('#h-head'), `<h1>${d.n_needs ? `${plural(d.n_needs, 'pipeline needs', 'pipelines need')} attention` : 'Nothing needs attention'}</h1><p class="say">${lead} Batcher knows <a href="#/pipelines">${plural(d.pipelines, 'pipeline')}</a>.</p>`);
  $('#h-panel').hidden = !d.activity; if (d.activity) activity($('#h-act'), d.activity);
  put($('#h-needs'), `${block('Needs attention', d.needs.map(p => { const w = problem(p); return line(href('pipeline', p.id), esc(nameOf(p)), `<span class="${w?.severity === 'critical' ? 'bad' : 'warn'}">${esc(w?.short || 'The last run failed')}</span>`, ago(p.last), spark(p.trend)); }), d.n_needs > d.needs.length ? '<a href="#/warnings">See all warnings</a>' : '')}`);
  reflow($('#h-rest'), () => put($('#h-rest'), `${block('Running now', d.running.map(r => line(href('run', r.id), esc(r.title), esc(r.about || r.label), ago(r.started), status('running'))))}
  <div class="two">${block('Starred', d.starred.map(p => line(href('pipeline', p.id), esc(nameOf(p)), esc(p.about), `${p.last_ms == null ? '' : ms(p.last_ms)}`, status(p.status))))}
  ${block('Recent runs', d.recent.map(r => line(href('run', r.id), esc(r.title), esc(r.sources.map(base).join(', ') || r.label), `${ms(r.duration)}<br><span class="d">${ago(r.started)}</span>`, status(r.status), r.id)), '<a href="#/runs">See all runs</a>')}
  ${block('Most time spent', d.costly.map(p => line(href('pipeline', p.id), esc(nameOf(p)), plural(p.runs, 'run'), ms(p.total), star(p))), `<a href="${esc(href('pipelines', '', { sort: '-total' }))}">See all pipelines</a>`)}</div>`));
}
