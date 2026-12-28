/** One run: what happened, its plan, its result, its log, and everything else recorded about it. */
import { bars } from '../core/chart.js';
import { ago, against, at, bytes, count, esc, full, ms, pct, plural, stamp, when } from '../core/format.js';
import { LEVELS, logCount, logNote, logRows } from '../core/logs.js';
import { $, copy, go, here, href, put, route } from '../core/ui.js';
import { detail, kind, status } from '../core/words.js';
import { glide, swap } from '../look/motion.js';
import { show as showProgress, stop } from '../run/progress.js';
import { save } from '../run/share.js';
import { costliest, timeline } from '../run/timeline.js';
import { PlanView } from '../plan/view.js';
import { share } from '../plan/steps.js';

const TABS = [['', 'Summary'], ['plan', 'Plan'], ['result', 'Result'], ['log', 'Log'], ['details', 'Details']];
const tab = () => { const t = route().params.tab || ''; return TABS.some(([id]) => id === t) ? t : ''; };
let view = null, held = null;

export const wants = () => {
  const { id, params: p } = route(), log = new URLSearchParams({ run: id });
  if (p.lq) log.set('q', p.lq); if (p.level) log.set('level', p.level);
  return { run: `/api/query/${encodeURIComponent(id)}`, log: `/api/logs/search?${log}` };
};
export function mount(el) {
  view?.destroy(); view = null; held = null;
  el.innerHTML = `<div class="page"><nav class="crumb" id="r-crumb" aria-label="Breadcrumb"></nav><div id="r-head"></div><div id="r-going" hidden></div><div class="tabs" id="r-tabs"></div><div id="r-body"></div><div id="r-plan" hidden></div><div id="r-log" hidden><div class="sh"><input id="lq" type="search" placeholder="Search this log" aria-label="Search this log"><select id="level" aria-label="Lowest level">${LEVELS.map(l => `<option value="${l}">${l[0] + l.slice(1).toLowerCase()} and above</option>`).join('')}</select><span id="ln" class="d"></span></div><div id="lines"></div><div id="lnote"></div></div></div>`;
  $('#lq').value = route().params.lq || ''; $('#level').value = route().params.level || 'DEBUG';
  el.addEventListener('click', e => { if (e.target.closest('[data-do=link]')) copy(location.href, 'a link to this run'); if (e.target.closest('[data-do=id]')) copy(route().id, 'the run ID'); if (e.target.closest('[data-do=save]')) save(route().id); if (e.target.closest('[data-do=sql]')) copy(held.sql.text, 'the SQL'); const b = e.target.closest('[data-do=stop]'); if (b) stop(b, route().id); });
  el.addEventListener('input', e => { if (e.target.id === 'lq') go(here({ lq: e.target.value }), { replace: true }); });
  el.addEventListener('change', e => { if (e.target.id === 'with' && e.target.value) go(href('compare', '', { a: e.target.value, b: route().id })); if (e.target.id === 'level') go(here({ level: e.target.value === 'DEBUG' ? '' : e.target.value }), { replace: true }); });
}
export function leave() { view?.destroy(); view = null; }
export const togglePlan = () => { if (tab() === 'plan') view?.toggle(); };
/** The runs before and after this one in its pipeline. */
export function neighbour(by) { const s = held?.siblings || [], i = s.findIndex(x => x.query_id === held?.query_id), n = i < 0 ? null : s[i + by]; if (n) go(href('run', n.query_id, { tab: route().params.tab })); }

export function draw({ run, log }) {
  const d = run.data, id = route().id;
  if (!d) {
    ['#r-crumb', '#r-tabs', '#r-body'].forEach(s => put($(s), '')); $('#r-going').hidden = true; $('#r-plan').hidden = $('#r-log').hidden = true;
    return put($('#r-head'), run.loading ? '<p class="empty">Loading this run.</p>' : '<h1>Run not found</h1><p class="say">Its record has been removed from memory and from disk. <a href="#/system">How long runs are kept</a>, or <a href="#/runs">see all runs</a>.</p>');
  }
  if (d.query_id !== id) return;
  held = d;
  const s = d.summary || {}, on = tab(), others = d.siblings.filter(x => x.query_id !== id && x.status !== 'running'), i = d.siblings.findIndex(x => x.query_id === id);
  const near = (n, t) => { const x = d.siblings[i + n]; return i >= 0 && x ? `<a class="btn" href="${esc(href('run', x.query_id, { tab: on }))}">${t}</a>` : ''; };
  put($('#r-crumb'), `<a href="#/pipelines">Pipelines</a> / <a href="${esc(href('pipeline', s.pipeline))}">${esc(s.title || kind(d.label))}</a> / <span>Run at ${esc(when(d.started_wall))}</span>`);
  put($('#r-head'), `<div class="top"><div><h1>${esc(s.title || kind(d.label))}</h1><p>${esc(s.about || '')}</p></div><div class="acts">${near(-1, 'Earlier run')}${near(1, 'Later run')}${others.length ? `<select id="with" aria-label="Compare with another run"><option value="">Compare with</option>${[...others].reverse().map(p => `<option value="${esc(p.query_id)}">${when(p.started_wall)}, ${p.status === 'error' ? 'failed' : ms(p.total_ms)}</option>`).join('')}</select>` : ''}${d.status === 'running' ? '' : '<button type="button" data-do="save" data-tip="Save the full record\nto a file that Runs can open again">Save to file</button>'}${d.from_file ? '' : '<button type="button" data-do="link">Copy link</button>'}</div></div>${d.from_file ? '<p class="d">Opened from a file. It is not kept after this page is closed.</p>' : ''}<p class="say">${lead(d, s)}</p>${d.error && s.status !== 'cancelled' ? `<pre class="err">${esc(d.error)}</pre>` : ''}`);
  showProgress($('#r-going'), d, s);
  glide($('#r-tabs'), () => put($('#r-tabs'), TABS.map(([t, label]) => `<a href="${esc(href('run', id, { tab: t }))}"${t === on ? ' aria-current="page"' : ''}>${label}${t === 'log' && log.data?.total && log.data.matched ? ` <span class="num">${full(log.data.matched)}</span>` : ''}</a>`).join('')));
  swap($('#r-body'), `${id}/${on}`); swap($('#r-log'), `${id}/${on}`);
  $('#r-plan').hidden = on !== 'plan'; $('#r-log').hidden = on !== 'log'; $('#r-body').hidden = on === 'log';
  if (on === 'plan') {
    const has = d.profile?.ops?.length || d.logical_dag?.nodes?.length;
    $('#r-plan').hidden = !has;
    put($('#r-body'), has ? '' : `<p class="empty">${d.status === 'running' ? 'The plan appears when the run finishes.' : d.shortcut ? `No plan ran: ${esc(d.shortcut)}.` : 'No plan was recorded for this run.'}</p>`);
    if (has) { view ||= new PlanView($('#r-plan')); view.draw(d); }
  } else if (on === 'log') {
    const f = log.data; $('#ln').textContent = logCount(f);
    put($('#lines'), !f ? '<p class="empty">Loading the log.</p>' : f.lines.length ? logRows(f.lines) : route().params.lq || route().params.level ? '<p class="empty">No line of this log matches.</p>' : `<p class="empty">${s.saved ? 'Log lines are held by the process that wrote them, and this run was read back from disk.' : 'This run logged nothing at the level being recorded.'}</p>`);
    put($('#lnote'), s.saved ? '' : logNote(f));
  } else put($('#r-body'), on === 'result' ? result(d) : on === 'details' ? details(d, s) : summary(d, s));
}

function lead(d, s) {
  if (d.status === 'running') return `${status('running')} since ${at(d.started_wall)}.${d.n_stages ? ` ${full(d.n_done)} of ${plural(d.n_stages, 'step')} finished.` : ''}`;
  if (d.status === 'error') return `${status(s.status === 'cancelled' ? 'cancelled' : 'failed')} after ${ms(d.total_ms)}, ${ago(d.started_wall)}.`;
  const hot = (d.profile?.ops || []).filter(o => o.measured).sort((a, b) => b.elapsed_ms - a.elapsed_ms)[0], thin = (s.problems || []).some(w => w.rule === 'untimed');
  return `Finished in <b>${ms(d.total_ms)}</b>, ${ago(d.started_wall)}.${s.read == null ? '' : ` Read ${count(s.read)} rows and`}${s.read == null ? ' Returned' : ' returned'} ${plural(d.rows, 'row')}.${d.shortcut ? ` Answered without running the plan: ${esc(d.shortcut)}.` : ''}${hot && s.cpu && !thin ? ` ${esc(`${kind(hot.kind)} ${detail(hot, d.sources).split(', ')[0]}`)} used the most CPU, ${pct(hot.elapsed_ms / s.cpu)} of it.` : ''}`;
}
function summary(d, s) {
  const ws = (s.problems || []).filter(w => w.rule !== 'failed'), past = d.siblings.filter(x => x.status !== 'running'), id = d.query_id;
  const facts = [['Rows read', s.read == null ? '' : full(s.read)], ['Rows returned', d.status === 'ok' ? full(d.rows) : ''], ['CPU time', s.cpu == null ? '' : ms(s.cpu)], ['Peak memory', s.memory ? bytes(s.memory) : ''], ['Used disk', s.spill ? bytes(s.spill) : s.spilled ? 'yes' : d.status === 'ok' && s.cpu != null ? 'no' : ''], ['Read from disk', d.profile?.usage?.io_read_bytes ? bytes(d.profile.usage.io_read_bytes) : ''], ['Wrote to', d.output?.destination || '']].filter(([, v]) => v !== '');
  return `${ws.length ? `<ul class="find">${ws.map(w => `<li class="${esc(w.severity)}"><b>${esc(w.text)}</b> <span>${esc(w.hint)}</span>${w.op != null ? ` <a href="${esc(href('run', id, { tab: 'plan', step: w.op }))}">Show step</a>` : ''}</li>`).join('')}</ul>` : ''}
  ${d.status === 'error' && s.status !== 'cancelled' ? failure(d, past) : ''}${facts.length ? `<dl class="facts">${facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>` : ''}
  ${timeline(d, Date.now() - d.started_wall * 1000) || clock(d)}${costliest(d, s.cpu)}${live(d.live)}${written(d)}
  ${past.some(x => x.status === 'ok' && x.query_id !== id) ? `<section><div class="sh"><h2>Against ${plural(past.filter(x => x.query_id !== id).length, 'other run')}</h2><span class="d">${s.ratio == null ? '' : Math.abs(s.ratio - 1) < .1 ? 'This one took about as long as usual.' : s.ratio >= 2 ? `This one took ${against(s.ratio)}.` : `This one was ${against(s.ratio)} than usual.`}</span></div>${bars(past.map(x => ({ id: x.query_id, status: x.status === 'error' ? 'failed' : 'done', ms: x.total_ms, start: x.started_wall })), { me: id })}</section>` : ''}
  ${d.decisions?.length ? `<section><h2>What Batcher decided</h2><ul class="dec">${[...new Set(d.decisions.map(x => `<li><span>${esc(WHO[x.subsystem] || x.subsystem)}</span><div>${esc(decision(x))}</div></li>`))].join('')}</ul></section>` : ''}`;
}
function written(d) {
  if (!d.sql?.text) return '';
  return `<section><div class="sh"><h2>SQL</h2>${d.sql.whole ? '' : '<span class="d">More steps were added to this statement in Python</span>'}<span class="grow"></span><button type="button" data-do="sql">Copy</button></div><pre class="code full">${esc(d.sql.text)}</pre></section>`;
}
function failure(d, past) {
  const good = past.filter(x => x.status === 'ok').at(-1);
  return `${d.raised_at.length ? `<section><h2>Where it was raised</h2><ol class="names">${d.raised_at.map(f => `<li class="c">${esc(f)}</li>`).join('')}</ol><p class="d">The last line is where the error happened. Calls inside Batcher are left out.</p></section>` : ''}
  <p class="say">${good ? `This pipeline last finished ${ago(good.started_wall)}. <a href="${esc(href('run', good.query_id))}">Open that run</a>` : 'No run of this pipeline has finished.'}</p>`;
}
const WHO = { kyber: 'Optimizer', carbonite: 'Resource manager', core: 'Executor', dist: 'Scheduler' };
function decision(x) {
  const c = /fan-out reduced (\d+) -> (\d+) cores: the machine is ([\d.]+)x/.exec(x.summary), j = x.category === 'selection' && x.detail;
  if (x.summary === 'feasible') return 'The plan fits in memory.';
  if (c) return `Used ${c[2]} of ${c[1]} cores, because the machine already had ${c[3]} times as much work queued as it has cores.`;
  if (j && j.left_rows != null && j.right_rows != null) return `${j.swapped ? 'Swapped the join sides' : 'Kept the join sides as written'}: about ${full(j.left_rows)} rows on the left and ${full(j.right_rows)} on the right.`;
  return x.summary;
}
function clock(d) {
  const p = d.profile;
  if (!p?.phases?.length) return '';
  const sum = f => p.phases.filter(f).reduce((a, x) => a + x.ms, 0), run = x => /execute/.test(x.name);
  const parts = [['p', 'Planning', sum(x => !run(x))], ['', 'Executing', sum(run)], ['u', 'Not accounted for', Math.max(0, p.uncovered_ms || 0)]].filter(x => x[2] > 0);
  return `<section><h2>Where the ${ms(p.total_ms)} went</h2><div class="clock">${parts.map(([c, , v]) => `<i class="${c}" style="flex:${v}"></i>`).join('')}</div><div class="key">${parts.map(([c, t, v]) => `<span class="${c}">${t} ${ms(v)}</span>`).join('')}</div></section>`;
}
function live(l) {
  const st = Object.entries(l?.partitions?.stages || {}), gpu = Object.entries(l?.gpu || {});
  if (!st.length && !gpu.length && !l?.pool?.size) return '';
  return `<section><h2>Cluster</h2>${st.length ? `<table class="plan"><thead><tr><th>Stage</th><th>Partitions</th><th class="n">Rows</th></tr></thead><tbody>${st.map(([n, s]) => `<tr><td>${esc(n)}</td><td>${share(s.total ? s.done / s.total : 0, s.total ? `${s.done} of ${s.total}` : `${s.done} done`)}</td><td class="n">${count(s.rows)}</td></tr>`).join('')}</tbody></table>` : ''}${gpu.length ? `<table class="plan"><thead><tr><th>GPU</th><th>Busy</th><th>Memory</th></tr></thead><tbody>${gpu.map(([n, g]) => `<tr><td>${esc(n)}</td><td>${share(g.util_pct / 100, `${Math.round(g.util_pct)}%`)}</td><td>${bytes(g.mem_used_bytes)} of ${bytes(g.mem_total_bytes)}</td></tr>`).join('')}</tbody></table>` : ''}${l.pool?.size ? `<p class="d">${plural(l.pool.size, 'worker')}, ${l.pool.pending || 0} starting</p>` : ''}</section>`;
}

const NUMBER = /^(u?int|float|double|decimal)/;
function result(d) {
  if (d.status === 'running') return '<p class="empty">The result appears when the run finishes.</p>';
  if (d.status === 'error') return '<p class="empty">This run failed, so it has no result.</p>';
  const cols = d.columns || [], rows = d.preview, o = d.output;
  const cell = v => v == null ? '<span class="d">null</span>' : esc(typeof v === 'object' ? JSON.stringify(v) : v);
  return `<p class="say">${o ? `Wrote ${plural(o.rows ?? d.rows, 'row')} to <span class="c">${esc(o.destination)}</span>${o.files ? ` in ${plural(o.files, 'file')}` : ''}${o.bytes ? `, ${bytes(o.bytes)}` : ''}.` : `Returned ${plural(d.rows, 'row')}${cols.length ? ` with ${plural(cols.length, 'column')}` : ''}.`}</p>
  ${rows ? `<section><div class="sh"><h2>${rows.length < d.rows ? `First ${plural(rows.length, 'row')}` : 'Rows'}</h2><span class="d">Held in memory only, never saved to disk</span></div><div class="scroll"><table class="data"><thead><tr>${cols.map(c => `<th scope="col" class="${NUMBER.test(c.type) ? 'n' : ''}">${esc(c.name)}<span class="d">${esc(c.type)}</span></th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map((v, i) => `<td class="${NUMBER.test(cols[i]?.type) ? 'n' : ''}">${cell(v)}</td>`).join('')}</tr>`).join('') || `<tr><td colspan="${cols.length || 1}" class="d">The result is empty.</td></tr>`}</tbody></table></div></section>`
    : `${cols.length ? `<section><h2>Columns</h2><div class="scroll"><table class="data"><thead><tr><th scope="col">Name</th><th scope="col">Type</th></tr></thead><tbody>${cols.map(c => `<tr><td><a href="${esc(href('pipelines', '', { q: `column:"${c.name}"` }))}">${esc(c.name)}</a></td><td class="c">${esc(c.type)}</td></tr>`).join('')}</tbody></table></div></section>` : '<p class="d">Its columns were not recorded.</p>'}${o ? '' : `<section><h2>To see rows here</h2><p class="say">Batcher does not keep the rows of a result unless you ask it to, because they may be private. This keeps the first 50 rows of later results, in memory only:</p><pre class="code">from batcher.config import set_option
set_option("observability.ui_result_rows", 50)</pre></section>`}`}`;
}
function details(d, s) {
  const p = d.profile || {}, u = p.usage || {}, row = (k, v) => v === '' || v == null ? '' : `<dt>${k}</dt><dd>${v}</dd>`;
  return `<div class="two"><section><h2>Run</h2><dl>${row('Run ID', `<span class="c">${esc(d.query_id)}</span> <button type="button" class="plain" data-do="id">Copy</button>`)}${row('Pipeline', `<a href="${esc(href('pipeline', s.pipeline))}" class="c">${esc(s.pipeline)}</a>`)}${row('Label', esc(d.query_label))}${row('Started', esc(stamp(d.started_wall)))}${row('Usual time', s.usual == null ? '' : `${ms(s.usual)}, from ${plural(s.peers, 'earlier run')}`)}${row('Distributed', p.distributed == null ? '' : p.distributed ? 'yes' : 'no')}${row('Read back from disk', s.saved ? 'yes' : '')}${row('Full record', `<a href="/api/query/${encodeURIComponent(d.query_id)}" target="_blank" rel="noopener">Open as JSON</a>`)}</dl></section>
  <section><h2>Machine</h2><dl>${row('Machine', esc(p.machine))}${row('Cores busy', u.cores_busy == null ? '' : `${(+u.cores_busy).toFixed(1)} on average`)}${row('Peak memory', u.peak_rss_bytes ? bytes(u.peak_rss_bytes) : '')}${row('Memory limit', p.memory_budget_bytes ? bytes(p.memory_budget_bytes) : '')}</dl></section>
  <section><h2>Reads from</h2>${d.sources.filter(Boolean).length ? `<ul class="names">${d.sources.filter(Boolean).map(x => `<li><a class="c" href="${esc(href('pipelines', '', { q: `source:"${x}"` }))}">${esc(x)}</a></li>`).join('')}</ul>` : '<p class="d">Batcher did not record a name for its input, which is usual for data already in memory.</p>'}</section>
  ${p.phases?.length ? `<section><h2>Time by phase</h2><dl>${p.phases.map(x => row(esc(x.label.replace(/^./, c => c.toUpperCase())), ms(x.ms))).join('')}${row('Not accounted for', p.uncovered_ms > 0 ? ms(p.uncovered_ms) : '')}</dl></section>` : ''}</div>`;
}
