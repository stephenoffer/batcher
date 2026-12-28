/** Saving a run's full record to a file, and opening one that somebody sent. */
import { accept, get } from '../core/api.js';
import { $, download, go, href, say } from '../core/ui.js';

/** What the pages place in markup or do arithmetic on as a number, wherever it appears in a record. */
const NUMBERS = new Set(['op_id', 'depth', 'rows', 'rows_in', 'rows_out', 'est_rows', 'elapsed_ms', 'cpu_ms', 'total_ms', 'started_wall', 'rows_seen', 'bytes_seen', 'n_stages', 'n_done', 'at', 'ms', 'threads', 'result_bytes', 'spill_bytes', 'io_read_bytes', 'peak_rss_bytes', 'memory_budget_bytes', 'cores_busy', 'uncovered_ms', 'files', 'duration', 'started', 'returned', 'read', 'cpu', 'memory', 'usual', 'peers', 'ratio', 'spill']);
const record = v => !!v && typeof v === 'object' && !Array.isArray(v), text = v => typeof v === 'string', each = (list, is) => list == null || (Array.isArray(list) && list.every(is));
/** Whether a parsed file is a finished run's record that is safe to draw. A file is not trusted: the pages escape
 *  the text they draw, and this checks that what they take for a number, a record or a list is one. */
export function readable(doc) {
  const sound = v => !v || typeof v !== 'object' || Object.entries(v).every(([k, x]) => (!NUMBERS.has(k) || x == null || Array.isArray(x) || typeof x === 'number') && sound(x));
  if (!record(doc) || !text(doc.query_id) || !['ok', 'error'].includes(doc.status) || !record(doc.summary) || typeof doc.total_ms !== 'number') return false;
  const p = doc.profile ?? {}, graph = g => g == null || (record(g) && each(g.nodes ?? [], record) && each(g.edges ?? [], record));
  return [doc.sources, doc.raised_at].every(l => Array.isArray(l) && l.every(text)) && [doc.columns, doc.decisions].every(l => Array.isArray(l) && l.every(record)) && record(p) && each(p.ops, record) && each(p.phases, record) && each(doc.timeline, record) && each(doc.explain, r => record(r) && Array.isArray(r.ancestors)) && each(doc.logical_explain, r => record(r) && Array.isArray(r.ancestors)) && each(doc.summary.problems, record) && each(doc.preview, Array.isArray) && graph(doc.dag) && graph(doc.logical_dag) && sound(doc);
}
export async function save(id) {
  try { download(`batcher-run-${id}.json`, JSON.stringify(await get(`/api/query/${encodeURIComponent(id)}`)), 'application/json'); say('Saved the run to a file'); } catch { say('Could not save: Batcher did not answer'); }
}
export async function open(file) {
  let doc;
  try { doc = JSON.parse(await file.text()); } catch { return say('That file is not a saved run'); }
  if (!readable(doc)) return say('That file is not a saved run');
  // Under a name of its own, so a file never stands in for a run that Batcher has.
  const id = `file:${doc.query_id}`;
  accept({ ...doc, query_id: id, siblings: [], live: null, cancellable: false, from_file: true });
  go(href('run', id));
}
/** The button that picks a file. Listeners belong to `el`. */
export const picker = '<label class="btn">Open a saved run<input type="file" id="runfile" accept="application/json,.json" class="sr"></label>';
export const bindPicker = el => el.addEventListener('change', e => { if (e.target.id === 'runfile' && e.target.files[0]) { open(e.target.files[0]); $('#runfile', el).value = ''; } });
