/** The search box over a list: suggestions, a filter form, removable filters. What it matches is decided by Batcher. */
import { esc } from './format.js';
import { $, go, here, put, route } from './ui.js';

const quote = v => /\s/.test(v) ? `"${v}"` : v;
export const token = (field, value, not = false) => `${not ? '-' : ''}${field}:${quote(value)}`;
export const removeTerm = (input, raw) => { const i = input.indexOf(raw); return i < 0 ? input : (input.slice(0, i) + input.slice(i + raw.length)).replace(/\s+/g, ' ').trim(); };
/** Suggestions for the word being typed: field names, then that field's values. */
export function suggest(word, fields) {
  const [name, value] = word.replace(/^-/, '').split(/:(.*)/s), field = fields.find(f => f.name === name.toLowerCase());
  if (value == null) return word ? fields.filter(f => f.name.startsWith(name.toLowerCase()) || f.label.toLowerCase().startsWith(name.toLowerCase())).map(f => [`${f.name}:`, f.label]) : [];
  if (!field) return [];
  if (field.values.length) return field.values.filter(v => v.toLowerCase().includes(value.toLowerCase()) && v !== value).slice(0, 12).map(v => [token(field.name, v), '']);
  return value ? [] : [[`${field.name}:${field.hint}`, 'for example']];
}

let fields = { runs: [], pipelines: [] }, hint = -1, delay = 0;
export const setFields = f => { if (f) fields = f; };
export const allFields = () => fields;

export const markup = (placeholder) => `<div class="search"><input id="q" type="search" autocomplete="off" spellcheck="false" placeholder="${esc(placeholder)}" aria-label="${esc(placeholder)}" role="combobox" aria-expanded="false" aria-controls="hints" aria-autocomplete="list"><ul id="hints" role="listbox" aria-label="Suggestions" hidden></ul></div>
  <details class="menu" id="addf"><summary>Filter</summary><form class="pop" id="ff"><label>Field<select id="ffk"></select></label><label>Condition<select id="ffo"></select></label><label>Value<span id="ffv"></span></label><button class="go">Add filter</button></form></details>`;

export function bind(root, kind) {
  const q = $('#q', root), box = $('#hints', root), known = () => fields[kind] || [];
  q.value = route().params.q || '';
  const close = () => { box.hidden = true; q.setAttribute('aria-expanded', 'false'); };
  const offer = () => {
    const word = q.value.slice(0, q.selectionStart).split(/\s/).pop(), items = suggest(word, known());
    hint = -1;
    put(box, items.map(([t, d], i) => `<li role="option" id="h${i}" data-take="${esc(t)}">${esc(t)} <span class="d">${esc(d)}</span></li>`).join(''));
    box.hidden = !items.length; q.setAttribute('aria-expanded', String(!!items.length)); q.removeAttribute('aria-activedescendant');
  };
  const apply = now => { clearTimeout(delay); delay = setTimeout(() => go(here({ q: q.value.trim(), page: '' }), { replace: true }), now ? 0 : 180); };
  const take = text => {
    const before = q.value.slice(0, q.selectionStart), after = q.value.slice(q.selectionStart), neg = /(?:^|\s)-\S*$/.test(before) ? '-' : '';
    const head = before.replace(/\S*$/, '') + neg + text + (text.endsWith(':') ? '' : ' ');
    q.value = head + after.trimStart(); q.setSelectionRange(head.length, head.length); q.focus();
    if (text.endsWith(':')) offer(); else { close(); apply(true); }
  };
  q.addEventListener('input', () => { apply(); offer(); });
  q.addEventListener('focus', offer);
  q.addEventListener('blur', () => setTimeout(close, 120));
  q.addEventListener('keydown', e => {
    const items = [...box.children];
    if (e.key === 'Escape') { if (box.hidden) q.blur(); close(); e.stopPropagation(); return; }
    if (e.key === 'Enter' && hint < 0) { close(); apply(true); return; }
    if (box.hidden || !items.length) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault(); hint = hint < 0 ? (e.key === 'ArrowDown' ? 0 : items.length - 1) : (hint + (e.key === 'ArrowDown' ? 1 : items.length - 1)) % items.length;
      items.forEach((li, i) => li.setAttribute('aria-selected', String(i === hint))); items[hint].scrollIntoView({ block: 'nearest' }); q.setAttribute('aria-activedescendant', `h${hint}`);
    }
    if ((e.key === 'Enter' || e.key === 'Tab') && hint >= 0) { e.preventDefault(); take(items[hint].dataset.take); }
  });
  box.addEventListener('mousedown', e => { const li = e.target.closest('li'); if (li) { e.preventDefault(); take(li.dataset.take); } });

  const form = () => {
    const f = known().find(x => x.name === $('#ffk', root).value);
    if (!f) return;
    put($('#ffo', root), (f.number ? [['>', 'more than'], ['<', 'less than'], ['>=', 'at least'], ['<=', 'at most']] : [['', f.values.length ? 'is' : 'contains'], ['not', f.values.length ? 'is not' : 'does not contain']]).map(([v, t]) => `<option value="${v}">${t}</option>`).join(''));
    put($('#ffv', root), f.values.length ? `<select aria-label="Value">${f.values.map(v => `<option>${esc(v)}</option>`).join('')}</select>` : `<input aria-label="Value" placeholder="${esc(f.hint.replace(/^[<>]/, ''))}">`);
  };
  $('#addf', root).addEventListener('toggle', () => { put($('#ffk', root), known().map(f => `<option value="${f.name}">${esc(f.label)}</option>`).join('')); form(); });
  $('#ffk', root).addEventListener('change', form);
  $('#ff', root).addEventListener('submit', e => {
    e.preventDefault();
    const v = $('#ffv', root).firstChild.value.trim(), o = $('#ffo', root).value;
    if (!v) return;
    set(`${route().params.q || ''} ${token($('#ffk', root).value, (o === 'not' ? '' : o) + v, o === 'not')}`.trim()); $('#addf', root).open = false;
  });
}
export function set(q) { const box = $('#q'); if (box) box.value = q; go(here({ q, page: '' })); }
/** Keep the box in step with the address, except while somebody is typing in it. */
export function sync() { const box = $('#q'), q = route().params.q || ''; if (box && box !== document.activeElement && box.value !== q) box.value = q; }
export const chips = found => (found?.terms || []).map(t => `<button type="button" data-chip="${esc(t.raw)}" aria-label="Remove filter ${esc(t.label)}">${esc(t.label)} <span aria-hidden="true">×</span></button>`).join('') + (found?.errors?.length ? `<span class="bad">${esc(found.errors[0])}</span>` : '');
