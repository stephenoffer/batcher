/** The shell: which page is up, the menu, theme, pausing and keyboard shortcuts. */
import { data, describe, live, pause, retry, start, visit } from './core/api.js';
import { full } from './core/format.js';
import { bindPalette, openPalette } from './core/palette.js';
import { $, go, href, pref, put, route, say } from './core/ui.js';
import { icon } from './look/icons.js';
import { enter, glide } from './look/motion.js';
import { bindTips, tidy } from './look/tip.js';
import * as compare from './pages/compare.js';
import * as help from './pages/help.js';
import * as home from './pages/home.js';
import * as learning from './pages/learning.js';
import * as logs from './pages/logs.js';
import * as pipeline from './pages/pipeline.js';
import * as pipelines from './pages/pipelines.js';
import * as run from './pages/run.js';
import * as runs from './pages/runs.js';
import * as streams from './pages/streams.js';
import * as system from './pages/system.js';
import * as warnings from './pages/warnings.js';

const PAGES = { home, pipelines, pipeline, runs, run, compare, warnings, logs, streams, learning, system, help };
const PARENT = { pipeline: 'pipelines', run: 'runs', compare: 'runs' }, JUMP = { h: 'home', p: 'pipelines', r: 'runs', w: 'warnings', l: 'logs', t: 'streams', o: 'learning', s: 'system' };
const TITLE = { home: 'Home', pipelines: 'Pipelines', runs: 'Runs', warnings: 'Warnings', logs: 'Logs', streams: 'Streams', learning: 'Learning', system: 'System', help: 'Help', compare: 'Compare runs' };
const page = () => { const p = route().page; return Object.hasOwn(PAGES, p) ? p : 'home'; };
let shown = '', jump = 0;

function draw() {
  const now = page(), { id } = route(), key = `${now}/${id}`, d = data();
  if (key !== shown) {
    // A fresh node per page, so one page's listeners never outlive it.
    PAGES[shown.split('/')[0]]?.leave?.();
    const root = Object.assign(document.createElement('main'), { id: 'main', tabIndex: -1 }), first = !shown;
    $('#main').replaceWith(root); shown = key; PAGES[now].mount(root); scrollTo(0, 0); menu(false); document.dispatchEvent(new Event('batcher:page'));
    if (!first) enter(root);
    if (!first && !$('dialog[open]')) root.focus({ preventScroll: true });
  }
  PAGES[now].draw(d);
  tidy();
  glide($('#side'), () => document.querySelectorAll('[data-nav]').forEach(a => { if (a.dataset.nav === (PARENT[now] || now)) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); }));
  const p = live.pulse;
  if (p) {
    $('#n-pipelines').textContent = full(p.pipelines); $('#n-runs').textContent = full(p.runs);
    // Most programs run no stream, so the page is offered once there is one.
    $('[data-nav=streams]').hidden = !p.streams && now !== 'streams'; $('#n-streams').textContent = full(p.streams);
    $('#n-open').hidden = !p.open; $('#n-open').textContent = full(p.open);
  }
  const doc = d.run?.data?.summary || d.report?.data?.pipeline;
  document.title = `${doc ? doc.name || doc.title : TITLE[now] || 'Not found'}, Batcher`;
  const c = $('#conn'); c.className = live.online === false ? 'bad' : live.paused ? 'held' : 'live';
  put(c, live.online === false ? 'Cannot reach Batcher <button type="button" id="retry">Try again</button>' : live.paused ? 'Updates paused' : !p ? 'Connecting' : p.loading ? 'Reading saved runs' : p.running ? `${full(p.running)} running` : 'Live');
  button('#pause', live.paused ? 'runs' : 'pause', live.paused ? 'Resume updates' : 'Pause updates'); $('#pause').setAttribute('aria-pressed', String(live.paused));
}

const button = (id, name, label) => { const b = $(id); put(b, icon(name)); b.setAttribute('aria-label', label); b.dataset.tip = label; };
const menu = on => { $('#side').classList.toggle('open', on); $('#menu').setAttribute('aria-expanded', String(on)); };
const theme = t => { document.documentElement.dataset.theme = t; button('#theme', t === 'dark' ? 'sun' : 'moon', t === 'dark' ? 'Light theme' : 'Dark theme'); };
const dark = matchMedia('(prefers-color-scheme: dark)');
theme(pref.get('theme', null) || (dark.matches ? 'dark' : 'light'));
dark.addEventListener('change', e => { if (!pref.get('theme', null)) theme(e.matches ? 'dark' : 'light'); });
$('#theme').addEventListener('click', () => { const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; pref.set('theme', t); theme(t); });
$('#pause').addEventListener('click', () => pause(!live.paused));
$('#menu').addEventListener('click', () => menu(!$('#side').classList.contains('open')));
if (/Mac|iPhone|iPad/.test(navigator.platform)) $('#find-key').textContent = '⌘ K';
bindPalette(); bindTips($('#tip'));
document.querySelectorAll('[data-nav]').forEach(a => a.insertAdjacentHTML('afterbegin', icon(a.dataset.nav)));
$('#find').insertAdjacentHTML('afterbegin', icon('search'));

document.addEventListener('click', async e => {
  if (e.target.id === 'retry') retry();
  const s = e.target.closest('[data-star]');
  if (s) { e.preventDefault(); const on = s.getAttribute('aria-pressed') !== 'true'; try { await describe(s.dataset.star, { starred: on }); say(on ? 'Starred' : 'Star removed'); } catch { say('Could not save: Batcher did not answer'); } }
  document.querySelectorAll('details.menu[open]').forEach(d => { if (!d.contains(e.target) || (e.target.closest('.pop button[data-do]'))) d.open = false; });
});
document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); openPalette(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey || $('dialog[open]')) return;
  const open = $('details.menu[open]');
  if (e.key === 'Escape' && open) { open.open = false; $('summary', open).focus(); return; }
  if (e.target.matches('input,select,textarea')) return;
  if (Date.now() - jump < 1200 && JUMP[e.key]) { jump = 0; go(href(JUMP[e.key])); return; }
  const box = $('#q') || $('#ps:not([hidden])') || $('#lq');
  if (e.key === 'g') jump = Date.now();
  else if (e.key === '/' && box) { e.preventDefault(); box.focus(); }
  else if (e.key === '?') go('#/help');
  else if (page() === 'run') { if (e.key === 'v') run.togglePlan(); if (e.key === 'j') run.neighbour(1); if (e.key === 'k') run.neighbour(-1); }
});
addEventListener('hashchange', visit); addEventListener('batcher:draw', draw);
let t; addEventListener('resize', () => { clearTimeout(t); t = setTimeout(draw, 100); });
start(() => PAGES[page()].wants(), draw); visit();
