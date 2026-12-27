/** One pipeline: how it is doing, all its runs, the steps it usually takes, and what it reads and returns. */
import { describe } from '../core/api.js';
import { bars } from '../core/chart.js';
import { ago, esc, full, ms, pct, plural, stamp } from '../core/format.js';
import { listQuery, nextSort, pager, table } from '../core/table.js';
import { $, copy, go, here, href, put, route, say } from '../core/ui.js';
import { detail, kind, nameOf, status } from '../core/words.js';
import { remember } from '../core/palette.js';
import { glide, swap } from '../look/motion.js';
import { share } from '../plan/steps.js';
import { star, tags } from './pipelines.js';
import { COLUMNS, bindPick, drawPick, pick } from './runs.js';

const TABS = [['', 'Overview'], ['runs', 'Runs'], ['steps', 'Steps'], ['data', 'Tables and columns']];
const tab = () => { const t = route().params.tab || ''; return TABS.some(([id]) => id === t) ? t : ''; };
let current = null;

export const wants = () => ({ report: `/api/pipeline?signature=${encodeURIComponent(route().id)}`, runs: `/api/runs?${listQuery(tab() === 'runs' ? route().params : { sort: '-started' }, { pipeline: route().id })}` });
export function mount(el) {
  current = null;
  el.innerHTML = `<div class="page"><div id="p-head"></div><div class="tabs" id="p-tabs"></div><div id="p-body"></div><div id="cmpbar" role="status" hidden></div></div>`;
  bindPick(el);
  el.addEventListener('click', e => {
    const act = e.target.closest('[data-do]')?.dataset.do, s = e.target.closest('[data-sort]'), rule = e.target.closest('[data-mute]')?.dataset.mute, row = e.target.closest('tr[data-href]');
    if (act === 'edit') edit(current);
    else if (act === 'id') copy(current.id, 'the pipeline ID');
    else if (rule) mute(current, rule);
    else if (s) go(here({ sort: nextSort(route().params.sort || '-started', s.dataset.sort, s.dataset.down), page: '' }));
    else if (row && !e.target.closest('a,button,input,label') && !String(getSelection())) go(row.dataset.href);
  });
}
/** Mute or unmute a kind of warning for one pipeline. */
export async function mute(p, rule) {
  const on = p.muted.includes(rule);
  try { await describe(p.id, { muted: on ? p.muted.filter(r => r !== rule) : [...p.muted, rule] }); say(on ? 'Unmuted for this pipeline' : 'Muted for this pipeline'); } catch { say('Could not save: Batcher did not answer'); }
}
function edit(p) {
  const box = $('#edit');
  $('#e-name').value = p.name; $('#e-name').placeholder = p.title; $('#e-tags').value = p.tags.join(', '); $('#e-note').value = p.note; $('#edit-error').textContent = '';
  $('#e-cancel').onclick = () => box.close();
  $('#edit-form').onsubmit = async e => {
    e.preventDefault();
    try { await describe(p.id, { name: $('#e-name').value, note: $('#e-note').value, tags: $('#e-tags').value.split(',').map(t => t.trim()).filter(Boolean) }); box.close(); say('Saved changes'); } catch { $('#edit-error').textContent = 'Batcher did not answer, so nothing was saved. Try again once it is running.'; }
  };
  box.showModal();
}

export function draw({ report, runs }) {
  const d = report.data, p = d?.pipeline;
  if (!p) return put($('#p-head'), report.loading ? '<p class="empty">Loading this pipeline.</p>' : '<h1>Pipeline not found</h1><p class="say">None of its runs are kept any more, and nobody named it. <a href="#/pipelines">See all pipelines</a></p>');
  if (current?.id !== p.id) remember(nameOf(p), href('pipeline', p.id));
  current = p;
  const on = tab();
  put($('#p-head'), `<div class="top"><div><h1>${star(p)} ${esc(nameOf(p))}</h1><p>${esc(p.name ? [p.title, p.about].filter(Boolean).join('. ') : p.about)}</p>${p.tags.length ? `<p class="tags">${tags(p)}</p>` : ''}</div><div class="acts"><button type="button" data-do="edit">Edit name, tags and note</button><button type="button" data-do="id">Copy ID</button></div></div>${p.note ? `<p class="say note">${esc(p.note)}</p>` : ''}`);
  glide($('#p-tabs'), () => put($('#p-tabs'), TABS.map(([id, t]) => `<a href="${esc(href('pipeline', p.id, { tab: id }))}"${id === on ? ' aria-current="page"' : ''}>${t}${id === 'runs' && p.runs ? ` <span class="num">${full(p.runs)}</span>` : ''}</a>`).join('')));
  swap($('#p-body'), `${p.id}/${on}`);
  put($('#p-body'), on === 'runs' ? runTable(runs.data) : on === 'steps' ? steps(d, p) : on === 'data' ? meta(p) : overview(d, p, runs.data));
  if (on === 'runs') drawPick(); else $('#cmpbar').hidden = true;
}
const fact = (k, v) => v === '' || v == null ? '' : `<dt>${k}</dt><dd>${v}</dd>`;
function overview(d, p, runs) {
  if (!p.runs) return `<p class="say">It last ran ${p.last ? ago(p.last) : 'at an unknown time'}, and the records of its runs have since been removed. Run it again to see its plan and timings. <a href="#/system">How long runs are kept</a></p>`;
  const recent = (runs?.rows || []).slice(0, 60).reverse(), done = p.runs - p.failed;
  const lead = p.status === 'failing' ? `The last run <b class="bad">failed</b>, ${ago(p.last)}.` : p.status === 'running' ? 'Running now.' : `The last run took <b>${ms(p.last_ms)}</b>, ${ago(p.last)}.`;
  const open = p.problems.map(w => { const m = p.muted.includes(w.rule); return `<li class="${esc(w.severity)}${m ? ' muted' : ''}"><b>${esc(w.text)}</b> <span>${esc(w.hint)}</span> <a href="${esc(href('run', p.last_id))}">Open the run</a> <button type="button" class="plain" data-mute="${esc(w.rule)}">${m ? 'Unmute' : 'Mute'}</button></li>`; });
  const often = d.repeated.slice(0, 6);
  return `<p class="say">${lead}${p.median != null && done > 1 ? ` It usually takes ${ms(p.median)}.` : ''}${p.failed ? ` <a href="${esc(href('runs', '', { q: 'status:failed', pipeline: p.id }))}">${full(p.failed)} of ${plural(p.runs, 'run')} failed</a>.` : ''}</p>
  ${open.length ? `<ul class="find">${open.join('')}</ul>` : ''}
  ${recent.length > 1 ? `<section><div class="sh"><h2>Duration of the last ${recent.length} runs</h2><span class="d">Oldest first. Select a bar to open that run.</span></div>${bars(recent.map(r => ({ id: r.id, status: r.status, ms: r.duration, start: r.started })))}</section>` : ''}
  <div class="two"><section><h2>At a glance</h2><dl>${fact('Status', status(p.status))}${fact('Runs kept', full(p.runs))}${fact('Median time', p.median == null ? '' : ms(p.median))}${fact('95th percentile', p.p95 == null ? '' : ms(p.p95))}${fact('Total time', ms(p.total))}${fact('First seen', p.first_seen ? stamp(p.first_seen) : '')}${fact('Label', p.label && `<a href="${esc(href('pipelines', '', { q: `label:"${p.label}"` }))}">${esc(p.label)}</a>`)}${fact('Pipeline ID', `<span class="c">${esc(p.id)}</span>`)}</dl></section>
  ${often.length ? `<section><h2>What keeps happening</h2><ul class="lines">${often.map(r => `<li><div><a class="q" href="${esc(href('runs', '', { q: `warning:${r.rule}`, pipeline: p.id }))}">${esc(r.title)}</a><span class="d">${esc(r.hint || r.text)}</span></div><span class="end">${r.count} of ${plural(r.of, 'run')}</span></li>`).join('')}</ul></section>` : ''}</div>`;
}
function runTable(d) {
  if (!d) return '<p class="empty">Loading runs.</p>';
  if (!d.rows.length) return '<p class="empty">No runs of this pipeline are kept.</p>';
  return `<p class="d"><a href="${esc(href('runs', '', { pipeline: route().id }))}">Search and filter these runs</a></p>${table({ name: 'runs', columns: COLUMNS.filter(c => c.id !== 'title').map(c => c.id === 'started' ? { ...c, fixed: true, cls: '', cell: r => `<a href="${esc(href('run', r.id))}">${c.cell(r)}</a>` } : c), rows: d.rows, sort: route().params.sort || '-started', link: r => href('run', r.id), pick: pick() })}${pager(d, 'run')}`;
}
function steps(d, p) {
  if (!d.steps.length) return '<p class="empty">None of the kept runs measured its steps.</p>';
  const all = d.steps.reduce((a, s) => a + s.mean_ms, 0);
  return `<p class="say">What each step usually costs, over the newest ${plural(d.runs, 'run')}. The steps at the top are the ones worth making faster.</p><section><div class="scroll"><table class="plan"><thead><tr><th scope="col">Step</th><th scope="col">Usual CPU time</th><th scope="col" class="n">Share</th><th scope="col" class="n">Longest</th><th scope="col" class="n">Measured in</th></tr></thead><tbody>${d.steps.map(s => `<tr><td>${esc(kind(s.kind))} <span class="c">${esc(detail(s, p.sources))}</span></td><td>${share(all ? s.mean_ms / all : 0, ms(s.mean_ms))}</td><td class="n">${pct(all ? s.mean_ms / all : 0)}</td><td class="n">${ms(s.max_ms)}</td><td class="n">${plural(s.samples, 'run')}</td></tr>`).join('')}</tbody></table></div></section><p class="say"><a href="${esc(href('run', p.last_id, { tab: 'plan' }))}">See the plan of the last run</a></p>`;
}
function meta(p) {
  const names = (list, field, none) => list.length ? `<ul class="names">${list.map(v => `<li><a class="c" href="${esc(href('pipelines', '', { q: `${field}:"${v}"` }))}">${esc(v)}</a></li>`).join('')}</ul>` : `<p class="d">${none}</p>`;
  return `<p class="say">Select a table or a column to find every other pipeline that uses it.</p><div class="two"><section><h2>Reads from</h2>${names(p.sources.filter(Boolean), 'source', 'Batcher did not record a name for its input, which is usual for data already in memory.')}</section><section><h2>Returns</h2>${names(p.columns, 'column', 'Its columns are recorded once it finishes a run.')}</section>${p.output ? `<section><h2>Writes to</h2>${names([p.output], 'output', '')}</section>` : ''}</div>`;
}
