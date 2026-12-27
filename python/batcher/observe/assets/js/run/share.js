/** Saving a run's full record to a file, and opening one that somebody sent. */
import { get, opened } from '../core/api.js';
import { $, download, go, href, say } from '../core/ui.js';

/** Whether a parsed file is a run's record that is safe to draw. A file is not trusted: every page escapes the
 *  text it draws, and step ids, which are placed in markup as they are, have to be numbers. */
export function readable(doc) {
  const sound = v => !v || typeof v !== 'object' || Object.entries(v).every(([k, x]) => (k !== 'op_id' || x == null || Number.isInteger(x)) && sound(x));
  return !!doc && typeof doc === 'object' && typeof doc.query_id === 'string' && typeof doc.status === 'string' && !!doc.summary && ['siblings', 'sources', 'columns', 'decisions', 'raised_at'].every(k => Array.isArray(doc[k])) && sound(doc);
}
export async function save(id) {
  try { download(`batcher-run-${id}.json`, JSON.stringify(await get(`/api/query/${encodeURIComponent(id)}`)), 'application/json'); say('Saved the run to a file'); } catch { say('Could not save: Batcher did not answer'); }
}
export async function open(file) {
  let doc;
  try { doc = JSON.parse(await file.text()); } catch { return say('That file is not a saved run'); }
  if (!readable(doc)) return say('That file is not a saved run');
  opened.set(doc.query_id, { ...doc, siblings: [], live: null, cancellable: false, from_file: true });
  go(href('run', doc.query_id));
}
/** The button that picks a file. Listeners belong to `el`. */
export const picker = '<label class="btn">Open a saved run<input type="file" id="runfile" accept="application/json,.json" class="sr"></label>';
export const bindPicker = el => el.addEventListener('change', e => { if (e.target.id === 'runfile' && e.target.files[0]) { open(e.target.files[0]); $('#runfile', el).value = ''; } });
