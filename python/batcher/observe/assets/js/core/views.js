/** Saved views: a name for a page's filters, sort and time range, kept in this browser. */
import { esc } from './format.js';
import { $, go, href, pref, route, say } from './ui.js';

const READY = {
  runs: [['Failed', { q: 'status:failed' }], ['Slower than usual', { q: 'warning:slower' }], ['Used disk', { q: 'warning:spill' }], ['Longest in the last day', { sort: '-duration', last: '86400' }], ['Most rows read', { sort: '-read' }]],
  pipelines: [['Failing now', { q: 'status:failing' }], ['Starred', { q: 'starred:yes' }], ['Needs attention', { q: '-warning:none -warning:info' }], ['Most total time', { sort: '-total' }], ['Slowest', { sort: '-median' }]],
};
const KEEP = ['q', 'sort', 'last', 'from', 'to'];
const mine = page => pref.get(`views.${page}`, []);

export const markup = '<details class="menu right" id="views"><summary>Views</summary><div class="pop" id="vlist"></div></details>';
function list(page) {
  $('#vlist').innerHTML = `${READY[page].map(([n, p]) => `<a href="${esc(href(page, '', p))}">${esc(n)}</a>`).join('')}${mine(page).length ? `<hr>${mine(page).map((v, i) => `<span class="own"><a href="${esc(href(page, '', v.params))}">${esc(v.name)}</a><button type="button" data-drop="${i}" aria-label="Delete view ${esc(v.name)}">Delete</button></span>`).join('')}` : ''}<hr><form id="vsave"><input id="vname" maxlength="60" aria-label="Name for this view" placeholder="Name for this view"><button class="go">Save</button></form>`;
}
export function bind(root, page) {
  const box = $('#views', root);
  box.addEventListener('toggle', () => { if (box.open) list(page); });
  box.addEventListener('click', e => {
    if (e.target.dataset.drop) { e.preventDefault(); pref.set(`views.${page}`, mine(page).filter((_, i) => i !== +e.target.dataset.drop)); list(page); }
    if (e.target.matches('a')) { e.preventDefault(); box.open = false; go(e.target.getAttribute('href')); }
  });
  box.addEventListener('submit', e => {
    e.preventDefault();
    const name = $('#vname').value.trim(), now = route().params;
    if (!name) return;
    pref.set(`views.${page}`, [...mine(page).filter(v => v.name !== name), { name, params: Object.fromEntries(KEEP.filter(k => now[k]).map(k => [k, now[k]])) }]);
    box.open = false; say(`Saved view ${name}`);
  });
}
