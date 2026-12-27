/** Continuous queries: whether each keeps up, how fast it runs, and how much state it holds. */
import { series } from '../core/chart.js';
import { ago, bytes, count, esc, full, ms, plural } from '../core/format.js';
import { $, put } from '../core/ui.js';

export const wants = () => ({ found: '/api/streams' });
export const mount = el => { el.innerHTML = '<div class="page"><h1>Streams</h1><p class="say">Queries that run continuously, one small batch at a time.</p><div id="st"></div></div>'; };
/** Whether a stream keeps up, from its newest batch and how long ago that was. */
export function health(b, now) {
  const quiet = now - b.wall;
  if (quiet > Math.max(60, b.duration_ms / 100)) return ['idle', `No batch for ${ago(b.wall).replace(' ago', '')}`];
  return b.behind_by_ms > 0 ? ['late', `Behind by ${ms(b.behind_by_ms)} on the last batch`] : ['ok', 'Keeping up'];
}
export function draw({ found }) {
  const list = found.data?.streams;
  if (!list) return put($('#st'), `<p class="empty">${found.failed ? 'Batcher is not answering. The page keeps trying.' : 'Loading streams.'}</p>`);
  put($('#st'), list.map(s => {
    const b = s.recent.at(-1), [state, words] = health(b, Date.now() / 1000), phases = Object.entries(b.phases || {}).sort((x, y) => y[1] - x[1]), took = phases.reduce((a, [, v]) => a + v, 0);
    const fact = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`, chart = (title, key, text, limit) => s.recent.length > 1 ? `<div><h3>${title}</h3>${series(s.recent, { key, text, limit })}</div>` : '';
    return `<section><div class="sh"><h2>${esc(s.name)}</h2><span class="${state === 'late' ? 'warn' : 'd'}">${words}</span></div><dl class="facts">${fact('Batches', full(s.batches))}${fact('Rows in', full(s.input))}${fact('Rows out', full(s.output))}${fact('Last batch', ms(b.duration_ms))}${b.state_rows ? fact('State held', `${plural(b.state_rows, 'row')}${b.state_bytes ? `, ${bytes(b.state_bytes)}` : ''}`) : ''}</dl><div class="charts">${chart('Rows read per second', 'input_rows_per_second', count)}${chart('Time per batch', 'duration_ms', ms)}${s.recent.some(r => r.state_rows) ? chart('Rows held in state', 'state_rows', count) : ''}</div>${took ? `<h3>Where the last batch spent its time</h3><p class="d">${phases.map(([k, v]) => `${esc(k.replace(/_/g, ' '))} ${ms(v)}`).join(', ')}</p>` : ''}</section>`;
  }).join('') || '<p class="empty">No stream has finished a batch since this process started.</p>');
}
