/** Search everything: pages, pipelines, runs, tables, columns, tags. Opens with Ctrl K or Command K. */
import { get } from './api.js';
import { ago, base, esc, ms } from './format.js';
import { token } from './search.js';
import { $, go, href, pref, put } from './ui.js';
import { nameOf, status } from './words.js';

const PAGES = [['Home', 'home', 'start overview attention'], ['Pipelines', 'pipelines', 'queries jobs list'], ['Runs', 'runs', 'history executions list'], ['Warnings', 'warnings', 'alerts problems failures'], ['Logs', 'logs', 'messages'], ['Streams', 'streams', 'continuous streaming batches lag'], ['Learning', 'learning', 'optimizer kyber estimates statistics metadata cardinality cost'], ['System', 'system', 'machine settings memory cores version'], ['Settings', 'system', 'options config defaults', 'settings'], ['CPU and memory', 'system', 'resources usage', 'usage'], ['Threads', 'system', 'stack stuck hang', 'threads'], ['Help', 'help', 'shortcuts terms search syntax']];
const KIND = { source: 'Table', column: 'Column', tag: 'Tag', label: 'Label' };
let turn = 0, delay = 0, pick = 0;

/** Results as `{group, href, main, side}`, in the order they are listed. */
export function results(text, found) {
  const q = text.trim().toLowerCase(), out = [];
  const pages = PAGES.filter(([n, , more]) => !q || n.toLowerCase().startsWith(q) || (q.length > 2 && more.includes(q)));
  if (!q) return [...pref.get('recent', []).map(r => ({ group: 'Recent', ...r })), ...pages.map(([n, p, , t]) => ({ group: 'Go to', href: href(p, '', { tab: t }), main: n, side: '' }))];
  for (const p of found?.pipelines || []) out.push({ group: 'Pipelines', href: href('pipeline', p.id), main: nameOf(p), side: p.last ? `last run ${ago(p.last)}` : '', status: p.status });
  if (found?.n_pipelines > found?.pipelines?.length) out.push({ group: 'Pipelines', href: href('pipelines', '', { q: text.trim() }), main: `All ${found.n_pipelines} matching pipelines`, side: '' });
  for (const t of found?.terms || []) out.push({ group: 'Used by pipelines', href: href('pipelines', '', { q: token(t.kind, t.value) }), main: t.kind === 'source' ? base(t.value) : t.value, side: `${KIND[t.kind]}, ${t.pipelines} ${t.pipelines === 1 ? 'pipeline' : 'pipelines'}` });
  for (const r of found?.runs || []) out.push({ group: 'Runs', href: href('run', r.id), main: r.title, side: `${r.error ? r.error.split('\n')[0].slice(0, 70) : r.id}, ${ms(r.duration)}`, status: r.status });
  if (found?.n_runs > found?.runs?.length) out.push({ group: 'Runs', href: href('runs', '', { q: text.trim() }), main: `All ${found.n_runs} matching runs`, side: '' });
  out.push(...pages.map(([n, p, , t]) => ({ group: 'Go to', href: href(p, '', { tab: t }), main: n, side: '' })));
  out.push({ group: 'Go to', href: href('logs', '', { q: text.trim() }), main: `Search the logs for "${text.trim()}"`, side: '' });
  return out;
}
export const remember = (main, to) => pref.set('recent', [{ main, href: to, side: '' }, ...pref.get('recent', []).filter(r => r.href !== to)].slice(0, 6));

let items = [];
function show(text, found, busy) {
  items = results(text, found); pick = Math.min(pick, Math.max(0, items.length - 1));
  let group = '';
  put($('#pal-list'), items.map((it, i) => `${it.group !== group ? `<li class="group" role="presentation">${esc(group = it.group)}</li>` : ''}<li role="option" id="pi${i}" data-i="${i}" aria-selected="${i === pick}"><span class="q">${esc(it.main)}</span>${it.status ? status(it.status) : ''}<span class="d">${esc(it.side)}</span></li>`).join(''));
  $('#pal-note').textContent = busy ? 'Searching' : '';
  $('#pal-q').setAttribute('aria-activedescendant', `pi${pick}`);
}
async function look() {
  const text = $('#pal-q').value, mine = ++turn;
  if (!text.trim()) return show('', null, false);
  try { const found = await get(`/api/search?q=${encodeURIComponent(text)}`); if (mine === turn) show(text, found, false); } catch { if (mine === turn) $('#pal-note').textContent = 'Cannot reach Batcher'; }
}
const move = by => { pick = (pick + by + items.length) % items.length; document.querySelectorAll('#pal-list [data-i]').forEach(li => li.setAttribute('aria-selected', String(+li.dataset.i === pick))); $(`#pi${pick}`)?.scrollIntoView({ block: 'nearest' }); $('#pal-q').setAttribute('aria-activedescendant', `pi${pick}`); };
const open = i => { const it = items[i]; if (!it) return; $('#palette').close(); go(it.href); };
export function openPalette() { if ($('#palette').open) return; $('#pal-q').value = ''; pick = 0; show('', null, false); $('#palette').showModal(); $('#pal-q').focus(); }
export function bindPalette() {
  $('#find').addEventListener('click', openPalette);
  $('#pal-q').addEventListener('input', () => { pick = 0; clearTimeout(delay); delay = setTimeout(look, 90); });
  $('#pal-q').addEventListener('keydown', e => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); if (items.length) move(e.key === 'ArrowDown' ? 1 : -1); }
    if (e.key === 'Enter') { e.preventDefault(); clearTimeout(delay); look().then(() => open(pick)); }
  });
  $('#pal-list').addEventListener('click', e => { const li = e.target.closest('[data-i]'); if (li) open(+li.dataset.i); });
  $('#palette').addEventListener('click', e => { if (e.target.id === 'palette') $('#palette').close(); });
}
