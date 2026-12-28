/** What the words mean, how to search, and the keys. */
import { esc } from '../core/format.js';
import { allFields, setFields } from '../core/search.js';
import { $, href, put } from '../core/ui.js';
import { STEPS } from '../core/steps.js';
import { TERMS } from '../core/words.js';

const KEYS = [['Ctrl K or ⌘ K', 'Search everything'], ['/', 'Go to the search box on this page'], ['g then h, p, r, w, l, t, o, s', 'Go to Home, Pipelines, Runs, Warnings, Logs, Streams, Learning, System'], ['j and k', 'On a run, the later and the earlier run'], ['v', 'On a plan, go from graph to steps to text'], ['Arrow keys', 'In a plan graph, move between steps'], ['+  -  0', 'In a plan graph, zoom in, out, and fit'], ['?', 'Open this page']];
const EXAMPLES = [['runs', 'status:failed'], ['runs', 'duration:>10s warning:slower'], ['runs', 'orders -status:failed'], ['pipelines', 'source:orders median:>1s'], ['pipelines', 'column:revenue tag:finance'], ['pipelines', 'failed:>0 -warning:none']];

export const wants = () => ({ fields: '/api/fields' });
export const mount = el => { el.innerHTML = '<div class="page" id="hp"></div>'; };
export function draw({ fields }) {
  setFields(fields.data);
  const f = allFields(), known = list => `<div class="scroll"><table class="data"><thead><tr><th scope="col">Write</th><th scope="col">To filter by</th><th scope="col">Values</th></tr></thead><tbody>${list.map(x => `<tr><td class="c">${esc(x.name)}:</td><td>${esc(x.label)}</td><td class="d">${esc(x.values.length ? x.values.join(', ') : `for example ${x.hint}`)}</td></tr>`).join('')}</tbody></table></div>`;
  put($('#hp'), `<h1>Help</h1><section><h2>What the words mean</h2><dl class="terms">${TERMS.map(([t, d]) => `<dt>${t}</dt><dd>${d}</dd>`).join('')}</dl></section>
  <section><h2>Searching a list</h2><p class="say">Type any words to match names, tables, labels and errors. Add filters such as <span class="c">status:failed</span>, put <span class="c">-</span> in front of one to exclude it, and use quotes around anything with a space. Every term has to match. Times take ms, s, m and h, counts take k, M and B, and sizes take KB, MB and GB.</p><ul class="names">${EXAMPLES.map(([p, q]) => `<li><a class="c" href="${esc(href(p, '', { q }))}">${esc(q)}</a> <span class="d">in ${p}</span></li>`).join('')}</ul></section>
  <div class="two"><section><h2>Filters for pipelines</h2>${known(f.pipelines)}</section><section><h2>Filters for runs</h2>${known(f.runs)}</section></div>
  <section><h2>What each step does</h2><dl class="terms">${Object.values(STEPS).map(([t, what, slow]) => `<dt>${t}</dt><dd>${what} <span class="d">If it is slow: ${slow}</span></dd>`).join('')}</dl></section>
  <section><h2>Keys</h2><dl class="keys">${KEYS.map(([k, d]) => `<dt><kbd>${k}</kbd></dt><dd>${d}</dd>`).join('')}</dl></section>`);
}
