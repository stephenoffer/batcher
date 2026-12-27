/** The machine, its use over time, every setting, the cluster, and what each thread is doing. */
import { series } from '../core/chart.js';
import { bytes, esc, full, plural } from '../core/format.js';
import { $, go, here, href, put, route } from '../core/ui.js';
import { glide, swap } from '../look/motion.js';

const TABS = [['', 'Overview'], ['usage', 'CPU and memory'], ['settings', 'Settings'], ['workers', 'Workers'], ['threads', 'Threads']];
const tab = () => { const t = route().params.tab || ''; return TABS.some(([id]) => id === t) ? t : ''; };
const NEEDS = { '': 'system', workers: 'system', usage: 'resources', settings: 'settings', threads: 'threads' };

export const wants = () => { const need = NEEDS[tab()]; return { [need]: `/api/${need}` }; };
export function mount(el) {
  el.innerHTML = '<div class="page"><h1>System</h1><div class="tabs" id="sy-tabs"></div><div class="tools flat" id="sy-tools" hidden><input id="sq" type="search" placeholder="Find a setting" aria-label="Find a setting"><label><input type="checkbox" id="changed"> Only settings that were changed</label><span id="sn" class="d"></span></div><div id="sy"></div></div>';
  $('#sq').value = route().params.q || ''; $('#changed').checked = !!route().params.changed;
  $('#sq').addEventListener('input', e => go(here({ q: e.target.value }), { replace: true }));
  $('#changed').addEventListener('change', e => go(here({ changed: e.target.checked ? 1 : '' }), { replace: true }));
}
export function draw(d) {
  const on = tab(), { data, failed } = d[NEEDS[on]];
  glide($('#sy-tabs'), () => put($('#sy-tabs'), TABS.map(([id, t]) => `<a href="${esc(href('system', '', { tab: id }))}"${id === on ? ' aria-current="page"' : ''}>${t}</a>`).join('')));
  $('#sy-tools').hidden = on !== 'settings'; swap($('#sy'), on);
  put($('#sy'), !data ? `<p class="empty">${failed ? 'Batcher is not answering. The page keeps trying.' : 'Loading.'}</p>` : { '': overview, usage, settings, workers, threads }[on](data));
}
function overview(s) {
  const h = s.host, c = s.config, block = (t, rows) => `<section><h2>${t}</h2><dl>${rows.filter(([, v]) => v !== '' && v != null).map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join('')}</dl></section>`;
  return `<div class="two">${block('Machine', [['Cores', h.cpus], ['Memory', `${bytes(h.memory_total_bytes)}, ${bytes(h.memory_available_bytes)} available`], ['Platform', `${h.platform} ${h.arch}`], ['GPUs', h.gpus.length || 'none'], ['Cluster', s.cluster.attached ? `${plural(s.cluster.nodes, 'node')}, ${full(s.cluster.cpus || 0)} cores` : 'not attached']])}
  ${block('Batcher', [['Version', s.engine.version || s.engine.native], ['Engine', s.engine.native], ['Python', s.runtime.python], ['Process', s.runtime.pid], ['Parallelism', c.parallelism || 'automatic'], ['Memory limit', c.max_memory_bytes ? bytes(c.max_memory_bytes) : 'automatic'], ['Batch size', `${full(c.morsel_rows)} rows or ${bytes(c.morsel_bytes)}`]])}
  <section><h2>How long runs are kept</h2><p>Each finished run is saved as a file in <span class="c">${esc(c.event_log_dir)}</span>. ${c.event_log_max_files ? `Batcher keeps the newest ${plural(c.event_log_max_files, 'file')} and deletes older ones.` : 'Batcher never deletes them.'} Names, tags, notes and stars are kept separately and do not expire.</p>${c.event_log_max_files ? '<p>To keep more runs:</p><pre class="code">from batcher.config import set_option\nset_option("observability.event_log_max_files", 20000)</pre>' : ''}<p>${c.ui_result_rows ? `The first ${plural(c.ui_result_rows, 'row')} of each result are held in memory for the Result tab.` : 'The rows of results are not kept.'}</p></section>
  <section><h2>Reading this from other tools</h2><p>Everything on these pages is also available as JSON. <a href="/api" target="_blank" rel="noopener">List of addresses</a></p><p>Prometheus can collect the counters from <a href="/metrics" target="_blank" rel="noopener">/metrics</a>.</p></section></div>`;
}
function usage(r) {
  if (r.samples.length < 2) return '<p class="empty">Collecting the first readings. If this stays empty, install psutil.</p>';
  return `<section><h2>Cores busy</h2><p class="d">This process, out of ${plural(r.cores, 'core')}</p>${series(r.samples, { key: 'cores', text: v => v.toFixed(1), limit: r.cores, height: 130 })}</section><section><h2>Memory</h2><p class="d">This process${r.memory ? `, out of ${bytes(r.memory)}` : ''}</p>${series(r.samples, { key: 'memory', text: bytes, limit: r.memory, height: 130 })}</section>`;
}
function settings({ settings: all }) {
  const { q = '', changed } = route().params, show = v => v === null ? 'none' : v === '' ? 'empty' : typeof v === 'object' ? JSON.stringify(v) : String(v), found = all.filter(s => (!changed || s.changed) && s.name.toLowerCase().includes(q.toLowerCase()));
  $('#sn').textContent = `${full(found.length)} of ${plural(all.length, 'setting')}`;
  return `<section class="scroll"><table class="data wide"><thead><tr><th scope="col">Setting</th><th scope="col">Value</th><th scope="col">Default</th></tr></thead><tbody>${found.map(s => `<tr><td class="c">${esc(s.name)}</td><td>${s.changed ? `<b>${esc(show(s.value))}</b>` : esc(show(s.value))}</td><td class="d">${s.changed ? esc(show(s.default)) : ''}</td></tr>`).join('') || '<tr><td colspan="3" class="d">No setting matches.</td></tr>'}</tbody></table></section><p class="d">Bold values differ from the default. Some are set by Batcher itself when it reads the machine. Secrets are never shown.</p>`;
}
function workers(s) {
  const w = s.cluster.workers || [];
  if (!w.length) return '<p class="empty">This process is not attached to a cluster, so everything runs on this machine.</p>';
  return `<section class="scroll"><table class="data wide"><thead><tr><th scope="col">Machine</th><th scope="col">State</th><th scope="col" class="n">Cores</th><th scope="col" class="n">GPUs</th><th scope="col" class="n">Memory</th><th scope="col">Node ID</th></tr></thead><tbody>${w.map(n => `<tr><td>${esc(n.host)}${n.head ? ' <span class="tag">head</span>' : ''}</td><td><span class="st ${n.alive ? 'ok' : 'failed'}">${n.alive ? 'Up' : 'Lost'}</span></td><td class="n">${n.cpus == null ? '' : full(n.cpus)}</td><td class="n">${n.gpus == null ? '' : full(n.gpus)}</td><td class="n">${n.memory_bytes ? bytes(n.memory_bytes) : ''}</td><td class="c">${esc(n.id)}</td></tr>`).join('')}</tbody></table></section>`;
}
function threads({ threads: all }) {
  return `<p class="say">Where each Python thread is now, for a query that seems stuck. The last line is the innermost call. Work inside the engine shows as the call that entered it.</p>${all.map(t => `<details class="stack"${t.main ? ' open' : ''}><summary>${esc(t.name)} <span class="d">${esc((t.stack.at(-1) || '').split('/').pop())}${t.dashboard ? ', part of this dashboard' : ''}</span></summary><ol class="names">${t.stack.map(f => `<li class="c">${esc(f)}</li>`).join('')}</ol></details>`).join('')}`;
}
