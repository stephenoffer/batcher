/** The one table the lists are drawn with: sortable headers, chosen columns, pages, CSV. */
import { esc, full, plural } from './format.js';
import { here, pref, route } from './ui.js';

export const PAGE = 100;
/** Columns: `{id, label, hint, n, sort, fixed, off, cell(row), csv(row)}`. */
export const shown = (name, columns) => { const p = pref.get(`columns.${name}`, {}); return columns.filter(c => c.fixed || (p[c.id] ?? !c.off)); };
export const columnMenu = (name, columns) => { const on = new Set(shown(name, columns)); return columns.filter(c => !c.fixed).map(c => `<label><input type="checkbox" data-col="${c.id}" data-key="col-${c.id}"${on.has(c) ? ' checked' : ''}> ${esc(c.label)}</label>`).join(''); };
export const setColumn = (name, id, on) => pref.set(`columns.${name}`, { ...pref.get(`columns.${name}`, {}), [id]: on });

/** `opts`: {name, columns, rows, sort, link(row), pick: {on:Set, label(row)}} */
export function table({ name, columns, rows, sort = '', link, pick, sortable = true }) {
  const cols = shown(name, columns), by = sort.replace(/^-/, ''), down = sort[0] === '-';
  const head = c => {
    const on = by === (c.sort || c.id), label = `${esc(c.label)}${on ? `<span aria-hidden="true"> ${down ? '↓' : '↑'}</span>` : ''}`;
    return `<th scope="col" class="${c.n ? 'n' : ''}"${c.hint ? ` title="${esc(c.hint)}"` : ''}${on ? ` aria-sort="${down ? 'descending' : 'ascending'}"` : ''}>${sortable && c.sort !== false ? `<button type="button" data-sort="${c.sort || c.id}" data-down="${c.n || c.down ? 1 : ''}" data-key="s-${c.id}">${label}</button>` : label || `<span class="sr">${esc(c.id)}</span>`}</th>`;
  };
  return `<div class="scroll"><table class="rows"><thead><tr>${pick ? '<th scope="col"><span class="sr">Pick to compare</span></th>' : ''}${cols.map(head).join('')}</tr></thead><tbody>${rows.map(r => `<tr data-href="${esc(link(r))}" data-flip="${esc(r.id)}">${pick ? `<td class="pick"><input type="checkbox" data-pick="${esc(r.id)}" data-key="p-${esc(r.id)}" aria-label="${esc(pick.label(r))}"${pick.on.has(r.id) ? ' checked' : ''}></td>` : ''}${cols.map(c => `<td class="${c.n ? 'n ' : ''}${c.cls || ''}">${c.cell(r)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
/** What the next click on a header should sort by. */
export const nextSort = (current, id, down) => current.replace(/^-/, '') === id ? (current[0] === '-' ? id : `-${id}`) : `${down ? '-' : ''}${id}`;

export function pager({ matched, offset }, what) {
  if (matched <= PAGE && !offset) return '';
  const to = Math.min(offset + PAGE, matched), link = (label, page, on) => on ? `<a class="btn" href="${esc(here({ page: page > 1 ? page : '' }))}" data-key="pg-${label}">${label}</a>` : `<button type="button" disabled>${label}</button>`, page = offset / PAGE + 1;
  return `<div class="pager">${link('Previous', page - 1, offset > 0)}<span>${matched ? full(offset + 1) : 0} to ${full(to)} of ${plural(matched, what)}</span>${link('Next', page + 1, to < matched)}</div>`;
}
/** The list part of an API address, from the page's own address. */
export function listQuery(params = route().params, extra = {}) {
  const p = new URLSearchParams(), all = { q: params.q, sort: params.sort, last: params.last, since: params.from, until: params.to, offset: (Math.max(1, Math.floor(+params.page) || 1) - 1) * PAGE || '', limit: PAGE, ...extra };
  for (const [k, v] of Object.entries(all)) if (v) p.set(k, v);
  return p.toString();
}
/** CSV that a spreadsheet will not execute: text that looks like a formula is marked as text. */
export function toCSV(rows, columns) {
  const cell = v => {
    if (v == null) return '';
    let s = String(v);
    if (typeof v === 'string' && /^[=+\-@\t\r]/.test(s)) s = `'${s}`;
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [columns.map(c => cell(c.unit ? `${c.label} (${c.unit})` : c.label)), ...rows.map(r => columns.map(c => cell(c.csv ? c.csv(r) : r[c.id])))].map(l => l.join(',')).join('\r\n');
}
