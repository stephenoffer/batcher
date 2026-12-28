/** The Plan tab of a run: graph or steps, search, versions, and the step that is selected. */
import { esc, plural } from '../core/format.js';
import { $, copy, go, here, pref, put, route } from '../core/ui.js';
import { clean, kind } from '../core/words.js';
import { icon } from '../look/icons.js';
import { play, swap } from '../look/motion.js';
import { METRICS, PlanGraph, found } from './graph.js';
import { drawSteps, stepPanel } from './steps.js';
import { planText } from './text.js';

export class PlanView {
  constructor(el) {
    this.el = el; this.search = ''; this.sort = 'order'; this.variant = 'run'; this.run = null;
    el.innerHTML = `<div class="sh"><div class="seg" role="group" aria-label="Plan view"><button type="button" data-plan="graph">Graph</button><button type="button" data-plan="steps">Steps</button><button type="button" data-plan="text">Text</button></div>
    <input id="ps" type="search" placeholder="Find a step" aria-label="Find a step"><span id="pn" class="d"></span><span class="grow"></span>
    <label class="g">Bars show <select id="pm">${Object.entries(METRICS).map(([k, m]) => `<option value="${k}">${m.label}</option>`).join('')}</select></label>
    <select id="pv" aria-label="Plan version"><option value="run">As run</option><option value="written">As written</option></select>
    <span class="seg g">${[['turn', 'turn', 'Turn the graph'], ['full', 'full', 'Full screen'], ['save', 'svg', 'Save as SVG']].map(([i, act, label]) => `<button type="button" data-do="${act}" aria-label="${label}" data-tip="${label}">${icon(i)}</button>`).join('')}</span></div>
    <p id="pd" class="d"></p><div class="pw"><div><div id="pg"></div><div id="pt"></div><div id="px"></div></div><aside id="pa" hidden></aside></div>`;
    $('#pm', el).value = pref.get('metric', 'cpu');
    el.addEventListener('click', e => {
      const t = e.target, step = t.closest('[data-step]'), view = t.closest('[data-plan]'), act = t.closest('[data-do]')?.dataset.do, sort = t.closest('[data-psort]');
      if (step) this.pick(+step.dataset.step === this.step ? null : +step.dataset.step);
      else if (view) { pref.set('plan', view.dataset.plan); this.draw(); }
      else if (sort) { this.sort = this.sort === sort.dataset.psort ? 'order' : sort.dataset.psort; this.draw(); }
      else if (act === 'copyplan') copy(planText(this.rows(), this.run.sources), 'the plan');
      else if (act === 'unpick') this.pick(null);
      else if (act === 'turn') { pref.set('across', !this.graph.across); this.draw(); }
      else if (act === 'full') document.fullscreenElement ? document.exitFullscreen() : el.requestFullscreen?.();
      else if (act === 'svg') this.graph?.export(`batcher-plan-${this.run.query_id}.svg`);
    });
    el.addEventListener('input', e => { if (e.target.id === 'ps') { this.search = e.target.value; this.draw(); } });
    el.addEventListener('change', e => {
      if (e.target.id === 'pm') { pref.set('metric', e.target.value); this.draw(); }
      if (e.target.id === 'pv') { this.variant = e.target.value; this.pick(null); this.draw(); }
    });
    el.addEventListener('keydown', e => {
      if (e.key === 'Enter' && e.target.id === 'ps') { const hits = this.steps().filter(n => found(n, this.search, this.run.sources)); if (hits.length) { const id = hits[(hits.findIndex(h => h.op_id === this.step) + 1) % hits.length].op_id; this.pick(id); this.draw(); this.graph?.show(id); } }
      if (e.key === 'Enter' && e.target.matches('tr[data-step]')) this.pick(+e.target.dataset.step === this.step ? null : +e.target.dataset.step);
      if (e.key === 'Escape' && e.target.id === 'ps' && e.target.value) { e.stopPropagation(); e.target.value = this.search = ''; this.draw(); }
    });
  }
  get step() { const s = route().params.step; return s == null ? null : +s; }
  pick(id) { go(here({ step: id }), { replace: true }); }
  toggle() { const all = ['graph', 'steps', 'text']; pref.set('plan', all[(all.indexOf(pref.get('plan', 'graph')) + 1) % 3]); this.draw(); }
  rows() { return (this.variant === 'written' ? this.run.logical_explain : this.run.explain) || []; }
  steps() { return (this.variant === 'written' ? this.run.logical_dag?.nodes : this.run.profile?.ops) || []; }
  destroy() { this.graph?.destroy(); }

  draw(run = this.run) {
    if (!run) return;
    this.run = run;
    const { el, search } = this, ops = run.profile?.ops || [], s = run.summary || {}, sources = run.sources, diff = run.plan_diff;
    // A failed run has the plan it was given and no measurements, so only that version is shown.
    if (!ops.length && run.logical_dag?.nodes?.length) this.variant = 'written';
    const written = this.variant === 'written', g = written ? run.logical_dag : run.dag, view = pref.get('plan', 'graph'), asGraph = view === 'graph' && !!g?.nodes?.length;
    el.querySelectorAll('[data-plan]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.plan === view)));
    el.querySelectorAll('.g').forEach(x => { x.hidden = !asGraph; });
    $('#pv', el).hidden = !ops.length || !run.logical_dag?.nodes?.length; $('#pv', el).value = this.variant;
    const hits = search ? this.steps().filter(n => found(n, search, sources)).length : 0;
    $('#pn', el).textContent = search ? hits ? plural(hits, 'match', 'matches') : 'No match' : '';
    const gone = (diff?.changes || []).filter(c => c.change === 'removed');
    put($('#pd', el), !ops.length && written ? 'The run failed, so this is the plan as you wrote it, without measurements.' : view === 'graph' && !asGraph ? 'This kind of run records its steps but not how they connect, so there is no graph.' : diff?.available ? esc(diff.summary) + (written && gone.length ? ` Removed: ${esc(gone.map(c => `${kind(c.kind).toLowerCase()} ${clean(c.detail)}`).join('; '))}.` : '') : '');
    $('#pg', el).hidden = !asGraph; const asText = view === 'text' && this.rows().length > 0; $('#pt', el).hidden = asGraph || asText; $('#px', el).hidden = !asText; $('#ps', el).hidden = asText;
    const metric = pref.get('metric', 'cpu'), across = pref.get('across', null), selected = this.step;
    if (asGraph) {
      this.graph ||= new PlanGraph($('#pg', el), id => this.pick(id));
      const tags = new Map(written ? [] : (diff?.changes || []).filter(c => c.change === 'added' && c.op_id != null).map(c => [c.op_id, ['Added by the optimizer', 0]]));
      const key = [run.query_id, run.status, this.variant, selected, search, metric, across].join('|');
      if (this.drawn !== key) { this.drawn = key; this.graph.update({ graph: { ...g, measured: !written }, id: `${run.query_id}/${this.variant}`, metric, across, selected, search, sources, cpu: s.cpu, path: written ? [] : g.critical_path, tags }); }
    } else if (asText) put($('#px', el), `<div class="sh"><span class="grow"></span><button type="button" data-do="copyplan">Copy</button></div><pre class="code full">${esc(planText(this.rows(), sources))}</pre>`);
    else drawSteps($('#pt', el), { ops: this.steps(), cpu: s.cpu, sort: this.sort, search, selected, sources });
    const o = this.steps().find(x => x.op_id === selected), side = $('#pa', el);
    const opened = side.hidden && !!o; side.hidden = !o; side.parentElement.classList.toggle('side', !!o);
    if (o) put(side, stepPanel(o, { cpu: s.cpu, sources, written, problems: written ? [] : (s.problems || []).filter(w => w.op === o.op_id), change: written ? null : (diff?.changes || []).find(c => c.op_id === o.op_id) }));
    if (opened) play(side, [{ opacity: 0, transform: 'translateX(14px)' }, { opacity: 1, transform: 'none' }], { ms: 240 }); else if (o) swap(side, String(selected));
    swap($('.pw', el), view);
  }
}
