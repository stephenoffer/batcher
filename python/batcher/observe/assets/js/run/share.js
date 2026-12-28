/** Saving a run's full record to a file, and opening one that somebody sent. */
import { accept, get } from '../core/api.js';
import { $, download, go, href, say } from '../core/ui.js';

/** What the pages do arithmetic on, wherever it appears in a record. */
const NUMBERS = new Set(['depth', 'rows', 'rows_in', 'rows_out', 'est_rows', 'elapsed_ms', 'cpu_ms', 'total_ms', 'started_wall', 'rows_seen', 'bytes_seen', 'n_stages', 'n_done', 'at', 'ms', 'threads', 'result_bytes', 'spill_bytes', 'io_read_bytes', 'peak_rss_bytes', 'memory_budget_bytes', 'cores_busy', 'uncovered_ms', 'files', 'duration', 'started', 'returned', 'read', 'cpu', 'memory', 'usual', 'peers', 'ratio', 'spill']);
/** Step ids are placed in markup as they are. */
const IDS = new Set(['op_id', 'op', 'from', 'to']);
/** Parts no page draws. A plan's own encoding uses the names above for other things. */
const UNDRAWN = new Set(['logical_ir', 'optimized_ir', 'detail']);
const record = v => !!v && typeof v === 'object' && !Array.isArray(v), text = v => typeof v === 'string', each = (list, is) => list == null || (Array.isArray(list) && list.every(is));
/** Whether a parsed file is a finished run's record that is safe to draw. A file is not trusted: the pages escape
 *  the text they draw, and this checks that what they take for a number, a record or a list is one. */
export function readable(doc) {
  const sound = v => !v || typeof v !== 'object' || Object.entries(v).every(([k, x]) => (record(x) && UNDRAWN.has(k)) || x == null || ((!IDS.has(k) || Number.isInteger(x)) && (!NUMBERS.has(k) || typeof x === 'number') && sound(x)));
  if (!record(doc) || !text(doc.query_id) || !['ok', 'error'].includes(doc.status) || !record(doc.summary) || typeof doc.total_ms !== 'number') return false;
  const p = doc.profile ?? {}, graph = g => g == null || (record(g) && each(g.nodes ?? [], record) && each(g.edges ?? [], record)), named = v => record(v) && text(v.label), row = r => record(r) && Array.isArray(r.ancestors), maybe = (v, is) => v == null || is(v);
  return [doc.sources, doc.raised_at].every(l => Array.isArray(l) && l.every(text)) && [doc.columns, doc.decisions].every(l => Array.isArray(l) && l.every(record)) && record(p) && each(p.ops, record) && each(p.phases, named) && maybe(p.usage, record) && each(doc.timeline, named) && each(doc.explain, row) && each(doc.logical_explain, row) && each(doc.summary.problems, record) && each(doc.preview, Array.isArray) && maybe(doc.output, record) && maybe(doc.sql, q => record(q) && text(q.text)) && maybe(doc.plan_diff, d => record(d) && each(d.changes, record)) && graph(doc.dag) && graph(doc.logical_dag) && sound(doc);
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
