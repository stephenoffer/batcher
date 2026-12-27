/** Everything flagged, grouped by kind, with the pipelines each one affects. */
import { describe, get } from '../core/api.js';
import { ago, esc, plural } from '../core/format.js';
import { $, go, here, href, put, route, say } from '../core/ui.js';
import { SEVERITY } from '../core/words.js';

const LEVELS = [['', 'Needs attention'], ['info', 'With notes'], ['muted', 'Muted']];
const open = new Set();
let rules = [];

export const wants = () => ({ list: `/api/warnings${route().params.every ? '?every=1' : ''}` });
export function mount(el) {
  el.innerHTML = `<div class="page"><h1>Warnings</h1><p class="say" id="w-say"></p><div class="tools flat"><div class="seg" role="group" aria-label="Which warnings">${LEVELS.map(([v, t]) => `<button type="button" data-show="${v}">${t}</button>`).join('')}</div><label><input type="checkbox" id="every"> Include runs that have since been replaced by a newer one</label></div><div id="w-list"></div></div>`;
  $('#every').checked = !!route().params.every;
  $('#every').addEventListener('change', e => go(here({ every: e.target.checked ? 1 : '' })));
  el.addEventListener('click', async e => {
    const show = e.target.closest('[data-show]'), all = e.target.closest('[data-all]')?.dataset.all, one = e.target.closest('[data-one]'), more = e.target.closest('[data-more]')?.dataset.more;
    if (show) go(here({ show: show.dataset.show }));
    if (more) { if (!open.delete(more)) open.add(more); dispatchEvent(new Event('batcher:draw')); }
    try {
      if (all) { const now = rules.filter(r => r.muted).map(r => r.rule), on = now.includes(all); await describe('*', { muted: on ? now.filter(r => r !== all) : [...now, all] }); say(on ? 'Unmuted for every pipeline' : 'Muted for every pipeline'); }
      if (one) { const { one: id, rule } = one.dataset, on = one.dataset.on === '1', p = (await get(`/api/pipeline?signature=${encodeURIComponent(id)}`)).pipeline; await describe(id, { muted: on ? p.muted.filter(r => r !== rule) : [...p.muted, rule] }); say(on ? 'Unmuted for that pipeline' : 'Muted for that pipeline'); }
    } catch { say('Could not save: Batcher did not answer'); }
  });
}
export function draw({ list }) {
  const show = route().params.show || '', d = list.data;
  document.querySelectorAll('[data-show]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.show === show)));
  if (!d) return put($('#w-list'), `<p class="empty">${list.failed ? 'Batcher is not answering. The page keeps trying.' : 'Loading warnings.'}</p>`);
  rules = d.rules;
  const shown = d.rules.filter(r => show === 'muted' ? r.muted || r.open < r.pipelines : show === 'info' || r.severity !== 'info').map(r => ({ ...r, rows: r.affected.filter(a => show === 'muted' ? a.muted : !a.muted) })).filter(r => r.rows.length);
  $('#w-say').textContent = route().params.every ? 'Everything flagged on any run that is kept.' : 'What was flagged on the newest run of each pipeline. A warning leaves this list once a later run is free of it.';
  put($('#w-list'), shown.map(r => {
    const all = open.has(r.rule), rows = all ? r.rows : r.rows.slice(0, 5), n = show === 'muted' ? r.pipelines - r.open : r.open;
    return `<section class="al"><div class="sh"><h2>${esc(r.title)}</h2><span class="sev ${esc(r.severity)}">${SEVERITY[r.severity]}</span><span class="d">${plural(n, 'pipeline')}</span><span class="grow"></span><button type="button" data-all="${esc(r.rule)}" data-key="all-${esc(r.rule)}">${r.muted ? 'Unmute everywhere' : 'Mute everywhere'}</button></div><ul>${rows.map(a => `<li><div><a class="q" href="${esc(href('pipeline', a.pipeline))}">${esc(a.name || a.pipeline)}</a><p>${esc(a.problem.text)} <span class="d">${esc(a.problem.hint)}</span></p></div><span class="d">${a.runs > 1 ? `${plural(a.runs, 'run')}, last ` : ''}${ago(a.started)}</span><a href="${esc(href('run', a.run, a.problem.op == null ? {} : { tab: 'plan', step: a.problem.op }))}">Open run</a>${r.muted ? '' : `<button type="button" class="plain" data-one="${esc(a.pipeline)}" data-rule="${esc(r.rule)}" data-on="${a.muted ? 1 : ''}" data-key="one-${esc(r.rule)}-${esc(a.pipeline)}">${a.muted ? 'Unmute' : 'Mute'}</button>`}</li>`).join('')}</ul>${n > 5 ? `<p>${r.rows.length > 5 ? `<button type="button" class="plain" data-more="${esc(r.rule)}" data-key="more-${esc(r.rule)}">${all ? 'Show fewer' : `Show ${r.rows.length - 5} more`}</button> ` : ''}<a href="${esc(href('pipelines', '', { q: `warning:${r.rule}` }))}">Open as a list</a></p>` : ''}</section>`;
  }).join('') || `<p class="empty">${show === 'muted' ? 'Nothing is muted.' : 'Nothing needs attention.'}</p>`);
}
