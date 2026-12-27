/** The Plan tab of a run: graph or steps, search, versions, and the step that is selected. */
import { esc, plural } from '../core/format.js';
import { $, go, here, pref, put, route } from '../core/ui.js';
import { clean, kind } from '../core/words.js';
import { METRICS, PlanGraph, found } from './graph.js';
import { drawSteps, stepPanel } from './steps.js';

export class PlanView {
  constructor(el) {
    this.el = el; this.search = ''; this.sort = 'order'; this.variant = 'run'; this.run = null;
    el.innerHTML = `<div class="sh"><div class="seg" role="group" aria-label="Plan view"><button type="button" data-plan="graph">Graph</button><button type="button" data-plan="steps">Steps</button></div>
    <input id="ps" type="search" placeholder="Find a step" aria-label="Find a step"><span id="pn" class="d"></span><span class="grow"></span>
    <label class="g">Bars show <select id="pm">${Object.entries(METRICS).map(([k, m]) => `<option value="${k}">${m.label}</option>`).join('')}</select></label>
    <select id="pv" aria-label="Plan version"><option value="run">As run</option><option value="written">As written</option></select>
    <details class="menu right g"><summary>View</summary><div class="pop"><button type="button" data-do="turn">Turn the graph</button><button type="button" data-do="full">Full screen</button><button type="button" data-do="svg">Save as SVG</button></div></details></div>
    <p id="pd" class="d"></p><div class="pw"><div><div id="pg"></div><div id="pt"></div></div><aside id="pa" hidden></aside></div>`;
    $('#pm', el).value = pref.get('metric', 'cpu');
    el.addEventListener('click', e => {
      const t = e.target, step = t.closest('[data-step]'), view = t.closest('[data-plan]'), act = t.closest('[data-do]')?.dataset.do, sort = t.closest('[data-psort]');
      if (step) this.pick(+step.dataset.step === this.step ? null : +step.dataset.step);
      else if (view) { pref.set('plan', view.dataset.plan); this.draw(); }
      else if (sort) { this.sort = this.sort === sort.dataset.psort ? 'order' : sort.dataset.psort; this.draw(); }
      else if (act === 'unpick') this.pick(null);
      else if (act === 'turn') { pref.set('across', !pref.get('across', false)); this.draw(); }
      else if (act === 'full') el.requestFullscreen?.();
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
  toggle() { pref.set('plan', pref.get('plan', 'graph') === 'graph' ? 'steps' : 'graph'); this.draw(); }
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
    $('#pg', el).hidden = !asGraph; $('#pt', el).hidden = asGraph;
    const metric = pref.get('metric', 'cpu'), across = pref.get('across', false), selected = this.step;
    if (asGraph) {
      this.graph ||= new PlanGraph($('#pg', el), id => this.pick(id));
      const tags = new Map(written ? [] : (diff?.changes || []).filter(c => c.change === 'added' && c.op_id != null).map(c => [c.op_id, ['Added by the optimizer', 0]]));
      const key = [run.query_id, run.status, this.variant, selected, search, metric, across].join('|');
      if (this.drawn !== key) { this.drawn = key; this.graph.update({ graph: { ...g, measured: !written }, id: `${run.query_id}/${this.variant}`, metric, across, selected, search, sources, path: written ? [] : g.critical_path, tags }); }
    } else drawSteps($('#pt', el), { ops: this.steps(), cpu: s.cpu, sort: this.sort, search, selected, sources });
    const o = this.steps().find(x => x.op_id === selected), side = $('#pa', el);
    side.hidden = !o; side.parentElement.classList.toggle('side', !!o);
    if (o) put(side, stepPanel(o, { cpu: s.cpu, sources, written, problems: written ? [] : (s.problems || []).filter(w => w.op === o.op_id), change: written ? null : (diff?.changes || []).find(c => c.op_id === o.op_id) }));
  }
}
