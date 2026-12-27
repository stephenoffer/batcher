/** The machine, the settings that explain timings, and how long things are kept. */
import { bytes, esc, full, plural } from '../core/format.js';
import { $, put } from '../core/ui.js';

export const wants = () => ({ system: '/api/system' });
export const mount = el => { el.innerHTML = '<div class="page"><h1>System</h1><div id="sy"></div></div>'; };
export function draw({ system }) {
  const s = system.data;
  if (!s) return put($('#sy'), `<p class="empty">${system.failed ? 'Batcher is not answering. The page keeps trying.' : 'Loading system details.'}</p>`);
  const h = s.host, c = s.config, block = (t, rows) => `<section><h2>${t}</h2><dl>${rows.filter(([, v]) => v !== '' && v != null).map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join('')}</dl></section>`;
  put($('#sy'), `<div class="two">${block('Machine', [['Cores', h.cpus], ['Memory', `${bytes(h.memory_total_bytes)}, ${bytes(h.memory_available_bytes)} available`], ['Platform', `${h.platform} ${h.arch}`], ['GPUs', h.gpus.length || 'none'], ['Cluster', s.cluster.attached ? `${plural(s.cluster.nodes, 'node')}, ${full(s.cluster.cpus || 0)} cores` : 'not attached']])}
  ${block('Batcher', [['Version', s.engine.version || s.engine.native], ['Engine', s.engine.native], ['Python', s.runtime.python], ['Process', s.runtime.pid]])}
  ${block('Settings', [['Parallelism', c.parallelism || 'automatic'], ['Memory limit', c.max_memory_bytes ? bytes(c.max_memory_bytes) : 'automatic'], ['Batch size', `${full(c.morsel_rows)} rows or ${bytes(c.morsel_bytes)}`], ['Logging', c.verbosity]])}
  <section><h2>How long runs are kept</h2><p>Each finished run is saved as a file in <span class="c">${esc(c.event_log_dir)}</span>. ${c.event_log_max_files ? `Batcher keeps the newest ${plural(c.event_log_max_files, 'file')} and deletes older ones.` : 'Batcher never deletes them.'} Names, tags, notes and stars are kept separately and do not expire.</p>${c.event_log_max_files ? '<p>To keep more runs:</p><pre class="code">from batcher.config import set_option\nset_option("observability.event_log_max_files", 20000)</pre>' : ''}<p>${c.ui_result_rows ? `The first ${plural(c.ui_result_rows, 'row')} of each result are held in memory for the Result tab.` : 'The rows of results are not kept.'}</p></section></div>`);
}
