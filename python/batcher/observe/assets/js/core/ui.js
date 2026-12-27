/** Small DOM helpers shared by the pages: patching, addresses, saved preferences, downloads. */
export const $ = (s, el = document) => el.querySelector(s);
const last = new WeakMap();
/** Replace an element's content only when it changed, so polling never steals focus, scroll or a selection. */
export function put(el, html) {
  if (!el || last.get(el) === html) return false;
  const a = document.activeElement, key = el.contains(a) && (a.id ? `#${CSS.escape(a.id)}` : a.dataset.key ? `[data-key="${CSS.escape(a.dataset.key)}"]` : null);
  last.set(el, html); el.innerHTML = html;
  if (key) $(key, el)?.focus({ preventScroll: true });
  return true;
}

/** The address: `#/run/<id>?tab=plan` is `{page: 'run', id, params: {tab: 'plan'}}`. */
export function route(hash = location.hash) {
  const [path, query = ''] = hash.replace(/^#\/?/, '').split('?'), [page, ...rest] = path.split('/');
  let id = rest.join('/');
  try { id = decodeURIComponent(id); } catch { /* a hand-edited address; use it as it is */ }
  return { page: page || 'home', id, params: Object.fromEntries(new URLSearchParams(query)) };
}
export function href(page, id = '', params = {}) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v != null && v !== '' && v !== false) p.set(k, v);
  const q = p.toString();
  return `#/${page}${id ? `/${encodeURIComponent(id)}` : ''}${q ? `?${q}` : ''}`;
}
/** The current page with some parameters changed. */
export const here = changes => { const r = route(); return href(r.page, r.id, { ...r.params, ...changes }); };
export function go(to, { replace = false } = {}) {
  if (to === location.hash) return;
  if (replace) { history.replaceState(null, '', to); dispatchEvent(new HashChangeEvent('hashchange')); } else location.hash = to;
}

export const pref = {
  get(k, fallback) { try { return JSON.parse(localStorage.getItem(`batcher.${k}`)) ?? fallback; } catch { return fallback; } },
  set(k, v) { try { localStorage.setItem(`batcher.${k}`, JSON.stringify(v)); } catch { /* storage is off, so the setting lasts until reload */ } },
};
export function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type })), a = Object.assign(document.createElement('a'), { href: url, download: name });
  a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export function say(text) { const el = $('#say'); el.textContent = text; el.classList.add('on'); clearTimeout(say.t); say.t = setTimeout(() => el.classList.remove('on'), 2500); }
export async function copy(text, what) { try { await navigator.clipboard.writeText(text); say(`Copied ${what}`); } catch { say('The browser blocked copying'); } }
