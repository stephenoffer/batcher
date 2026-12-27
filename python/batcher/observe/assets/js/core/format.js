/** Formatting and escaping. Pure: no DOM, no state.
 *  Numbers read exactly as they do in the terminal (`_internal.humanize`); a test compares the two. */
export const NONE = '—';
export const esc = v => String(v ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);

export function count(n) {
  if (n == null || Number.isNaN(n)) return NONE;
  for (const [size, unit] of [[1e12, 'T'], [1e9, 'B'], [1e6, 'M'], [1e3, 'K']]) if (Math.abs(n) >= size) return `${(n / size).toFixed(1)}${unit}`;
  return `${Math.round(n)}`;
}
export function ms(v) {
  if (v == null || Number.isNaN(v)) return NONE;
  if (v === 0) return '0';
  if (v < 1) return `${Math.max(1, Math.round(v * 1000))}µs`;
  if (v < 1000) return `${v.toFixed(v < 10 ? 1 : 0)}ms`;
  if (v < 6e4) return `${(v / 1000).toFixed(2)}s`;
  if (v < 36e5) return `${Math.floor(v / 6e4)}m${((v % 6e4) / 1000).toFixed(0).padStart(2, '0')}s`;
  return `${Math.floor(v / 36e5)}h${String(Math.floor((v % 36e5) / 6e4)).padStart(2, '0')}m`;
}
export function bytes(n) {
  if (n == null || n === 0) return NONE;
  let size = n;
  for (const unit of ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB']) {
    if (size < 1024 || unit === 'PiB') return `${unit === 'B' ? size : size.toFixed(1)} ${unit}`;
    size /= 1024;
  }
  return NONE;
}
export function pct(f, digits = 0) {
  if (f == null || Number.isNaN(f)) return NONE;
  if (!f) return '0%';
  return f > 0 && f < .01 ? '<1%' : `${(f * 100).toFixed(digits)}%`;
}
export function seconds(s) {
  if (s == null || !Number.isFinite(s) || s < 0) return NONE;
  if (s < 1) return '<1s';
  if (s < 60) return `${Math.round(s)}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
}

export const full = v => Math.round(v).toLocaleString('en-US');
export const plural = (n, one, many = `${one}s`) => `${full(n)} ${n === 1 ? one : many}`;
export const at = wall => new Date(wall * 1000).toLocaleTimeString([], { hour12: false });
export const stamp = wall => new Date(wall * 1000).toLocaleString([], { hour12: false });
/** The time alone for today, and the date as well for anything older. */
export function when(wall) {
  const d = new Date(wall * 1000);
  return d.toDateString() === new Date().toDateString() ? at(wall) : `${d.toLocaleDateString([], { month: 'short', day: 'numeric' })}, ${d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false })}`;
}
export function ago(wall) {
  const s = Math.max(0, Date.now() / 1000 - wall);
  if (s < 10) return 'just now';
  if (s < 60) return `${Math.floor(s)}s ago`;
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${plural(Math.floor(s / 3600), 'hour')} ago`;
  return `${plural(Math.floor(s / 86400), 'day')} ago`;
}
/** How a run compares with its usual time. Past double, a multiple reads better than a percentage. */
export const against = r => r == null ? '' : r >= 2 ? `${r.toFixed(r < 10 ? 1 : 0)}x the usual time` : Math.abs(r - 1) < .1 ? 'As usual' : `${Math.round(Math.abs(r - 1) * 100)}% ${r > 1 ? 'slower' : 'faster'}`;
/** The last part of a path, which is the part people know a table by. */
export const base = name => String(name).replace(/\/+$/, '').split('/').pop() || String(name);
