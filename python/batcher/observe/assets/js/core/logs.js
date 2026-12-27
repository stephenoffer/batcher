/** Log lines as a table, shared by the Logs page and the log tabs. */
import { at, esc, full, plural, stamp } from './format.js';
import { href } from './ui.js';

export const LEVELS = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'];
const more = l => Object.entries(l.fields || {}).map(([k, v]) => `${k}=${typeof v === 'object' && v ? JSON.stringify(v) : v}`).join('  ');
export const logRows = (lines, linked) => `<div class="scroll log"><table><tbody>${lines.map(l => `<tr class="${esc(l.level.toLowerCase())}"><td title="${esc(stamp(l.wall))}">${at(l.wall)}</td><td>${esc(l.level.toLowerCase())}</td><td>${esc(l.logger)}</td><td class="c">${esc(l.message)} <span class="d">${esc(more(l))}</span></td>${linked ? `<td>${l.query_id ? `<a href="${esc(href('run', l.query_id, { tab: 'log' }))}">Open run</a>` : ''}</td>` : ''}</tr>`).join('')}</tbody></table></div>`;
/** Says when most lines were never recorded, and how to record them. */
export const logNote = f => f && LEVELS.indexOf(f.recording) > 1 ? `<div><p class="say">Batcher is recording ${f.recording.toLowerCase()} messages and above. To see what later runs decide and why, run this in the same process:</p><pre class="code">from batcher.config import set_log_level
set_log_level("info")</pre></div>` : '';
export const logCount = found => found ? found.matched > found.lines.length ? `Newest ${full(found.lines.length)} of ${plural(found.matched, 'line')}` : plural(found.matched, 'line') : '';
