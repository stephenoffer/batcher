/** A run in progress: what it is doing, how far along it is, and the button that stops it. */
import { cancel, live } from '../core/api.js';
import { ms, plural } from '../core/format.js';
import { $, put, say } from '../core/ui.js';
import { phase } from './timeline.js';

export const markup = '<div class="going"><div class="sh"><b id="go-what"></b><span id="go-hint" class="d"></span><span class="grow"></span><button type="button" data-do="stop">Cancel run</button></div><div class="bar"><i></i></div></div>';
export const elapsed = d => Math.max(0, Date.now() - d.started_wall * 1000);
/** How far along a run is, from 0 to 1: finished partitions when it has them, else its usual time. */
export function fraction(d, usual, took) {
  const p = d.live?.partitions;
  if (p?.total) return { at: p.done / p.total, from: `${p.done} of ${plural(p.total, 'partition')} finished` };
  // It is not finished until it finishes, so the usual time alone never fills the bar.
  if (usual) return { at: Math.min(took / usual, .95), from: took > usual * 1.5 ? `Taking longer than usual. Runs before it took about ${ms(usual)}` : `Runs before it took about ${ms(usual)}` };
  return { at: null, from: d.rows_seen ? '' : 'The first run of this pipeline, so there is no usual time to compare with' };
}
export function show(el, d, s) {
  el.hidden = d.status !== 'running';
  if (el.hidden) return;
  put(el, markup);
  const took = elapsed(d), f = fraction(d, s.usual, took), now = phase(d.timeline?.at(-1)?.label || 'running'), bar = $('.bar i', el);
  $('#go-what', el).textContent = `${now}, ${ms(took)} so far`;
  $('#go-hint', el).textContent = f.from;
  bar.parentElement.classList.toggle('unknown', f.at == null); bar.style.width = f.at == null ? '' : `${(f.at * 100).toFixed(1)}%`;
  $('[data-do=stop]', el).hidden = !d.cancellable;
}
let sure = 0;
/** The first press asks, the second one stops the run. */
export async function stop(button, id) {
  if (Date.now() > sure) { sure = Date.now() + 4000; button.textContent = 'Press again to cancel'; button.classList.add('bad'); setTimeout(() => { button.textContent = 'Cancel run'; button.classList.remove('bad'); }, 4000); return; }
  sure = 0; button.disabled = true;
  try { say(await cancel(id) ? 'Cancelling. It stops at its next batch of rows' : 'It had already finished'); } catch (e) { say(e.message === 'refused' ? 'Cancelling works only on a dashboard bound to this machine' : 'Could not cancel: Batcher did not answer'); } finally { button.disabled = live.online === false; }
}
