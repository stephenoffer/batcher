/** Every log line Batcher holds, searchable. */
import { LEVELS, logCount, logNote, logRows } from '../core/logs.js';
import { $, go, here, put, route } from '../core/ui.js';

export const wants = () => { const p = route().params, q = new URLSearchParams(); if (p.q) q.set('q', p.q); if (p.level) q.set('level', p.level); return { found: `/api/logs/search?${q}` }; };
export function mount(el) {
  el.innerHTML = `<div class="page wide"><h1>Logs</h1><div class="tools flat"><input id="lq" type="search" placeholder="Search messages, loggers and fields" aria-label="Search the log"><select id="level" aria-label="Lowest level">${LEVELS.map(l => `<option value="${l}">${l[0] + l.slice(1).toLowerCase()} and above</option>`).join('')}</select><span id="ln" class="d"></span></div><div id="lines"></div><div id="lnote"></div></div>`;
  $('#lq').value = route().params.q || ''; $('#level').value = route().params.level || 'DEBUG';
  let t; $('#lq').addEventListener('input', e => { clearTimeout(t); t = setTimeout(() => go(here({ q: e.target.value }), { replace: true }), 150); });
  $('#level').addEventListener('change', e => go(here({ level: e.target.value === 'DEBUG' ? '' : e.target.value }), { replace: true }));
}
export function draw({ found }) {
  const f = found.data; $('#ln').textContent = logCount(f);
  put($('#lines'), !f ? '<p class="empty">Loading the log.</p>' : f.lines.length ? logRows(f.lines, true) : `<p class="empty">${f.total ? 'No log line matches.' : 'Nothing has been logged since this process started.'}</p>`);
  put($('#lnote'), logNote(f));
}
