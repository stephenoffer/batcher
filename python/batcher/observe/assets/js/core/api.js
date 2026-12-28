/** Talks to Batcher. One small poll says whether anything changed; pages are fetched again only then. */
export const live = { pulse: null, online: null, paused: false };
const held = new Map();
let wanted = () => ({}), draw = () => {}, timer = 0, wait = 0, turn = 0;

/** Records opened from a file, by run ID. They are read here instead of asked for. */
export const opened = new Map();
/** Take a record from a file, in place of any opened before it for the same run. */
export function accept(doc) { opened.set(doc.query_id, doc); held.clear(); }
export async function get(url) {
  const file = /^\/api\/query\/([^?]+)$/.exec(url);
  if (file && opened.has(decodeURIComponent(file[1]))) return opened.get(decodeURIComponent(file[1]));
  const r = await fetch(url, { signal: AbortSignal.timeout(20000) });
  if (r.status === 404) return null;
  if (!r.ok) throw new Error(`${url} answered ${r.status}`);
  return r.json();
}
const post = (url, body) => fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
/** Ask a run to stop. True when it was still running. */
export async function cancel(id) {
  const r = await post('/api/run/cancel', { run_id: id });
  if (!r.ok) throw new Error(r.status === 403 ? 'refused' : 'failed');
  const { cancelled } = await r.json();
  await poll();
  return cancelled;
}
/** Save what people have said about a pipeline. */
export async function describe(id, fields) {
  const r = await post('/api/pipeline/meta', { pipeline_id: id, ...fields });
  if (!r.ok) throw new Error('not saved');
  held.clear(); await poll();
}

/** Whether two addresses ask the same kind of thing, so the answer to one can stand in for the other. */
export const alike = (a, b) => [a, b].map(u => u.split('?')[0].split('/', 3).join('/')).every((u, _, all) => u === all[0]);
/** `{data, loading}` for each address the page wants. Old data stays up while newer data of the same kind loads. */
export const data = () => Object.fromEntries(Object.entries(wanted()).map(([k, url]) => { const h = held.get(k); return [k, { data: h && alike(h.url, url) ? h.data : undefined, loading: !h || h.url !== url, failed: !!h?.failed }]; }));

/** Readings that move without a run starting or ending, which is all the revision counts. */
const MOVING = /^\/api\/(resources|streams|threads)\b/;
/** Fetch whatever the page wants that is missing or out of date. */
async function load() {
  const mine = ++turn, revision = live.pulse?.revision, busy = on => document.documentElement.classList.toggle('busy', on);
  busy(Object.entries(wanted()).some(([key, url]) => held.get(key)?.url !== url));
  await Promise.all(Object.entries(wanted()).map(async ([key, url]) => {
    const h = held.get(key);
    if (h && h.url === url && h.revision === revision && !h.failed && !MOVING.test(url) && h.data?.status !== 'running') return;
    try {
      const data = await get(url);
      if (mine === turn || wanted()[key] === url) held.set(key, { url, revision, data });
    } catch { if (wanted()[key] === url) held.set(key, { url, revision, data: h?.url === url ? h.data : undefined, failed: true }); }
  }));
  if (mine === turn) { busy(false); draw(); }
}
async function poll() {
  try {
    const pulse = await get('/api/pulse');
    // The process restarted, so nothing held here belongs to it.
    if (live.pulse && live.pulse.pid !== pulse.pid) held.clear();
    live.pulse = pulse; live.online = true; wait = 0;
    await load();
  } catch { live.online = false; wait = Math.min((wait || 1000) * 2, 30000); draw(); }
}
function schedule() {
  clearTimeout(timer);
  const p = live.pulse;
  timer = setTimeout(async () => { if (!live.paused) await poll(); schedule(); }, wait || (document.hidden ? 15000 : p?.loading || p?.running ? 1000 : 2500));
}
/** The address changed: show what is held at once, then fetch the rest. */
export function visit() { draw(); return load(); }
export function start(wants, onDraw) {
  wanted = wants;
  // One page that cannot be drawn must not end the updates of every other.
  draw = () => { try { onDraw(); } catch (e) { console.error(e); } };
  poll().then(schedule);
  document.addEventListener('visibilitychange', () => { if (!document.hidden && !live.paused) { wait = 0; poll().then(schedule); } });
}
export function pause(on) { live.paused = on; draw(); if (!on) poll().then(schedule); }
export function retry() { wait = 0; return poll().then(schedule); }
