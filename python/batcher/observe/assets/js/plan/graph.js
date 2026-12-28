/** The plan graph: pan, zoom, fit, minimap, collapse, search, tracing, walkthrough, keyboard movement and SVG export. */
import { bytes, count, esc, ms, pct } from '../core/format.js';
import { download } from '../core/ui.js';
import { detail, kind, miss, snake } from '../core/words.js';
import { icon, look } from '../look/icons.js';
import { play, tween } from '../look/motion.js';
import { NODE, flow, layout, lineage } from './layout.js';

export const METRICS = {
  cpu: { label: 'CPU time', value: n => n.elapsed_ms, text: n => ms(n.elapsed_ms), scale: (v, all) => v / (all.reduce((a, b) => a + b, 0) || 1) },
  rows: { label: 'Rows out', value: n => n.rows_out, text: n => count(n.rows_out), scale: (v, all) => Math.log10(v + 1) / Math.log10(Math.max(...all) + 1 || 2) },
  estimate: { label: 'Estimate error', value: n => miss(n), text: n => miss(n) < 1.1 ? 'on target' : `${count(miss(n))}x ${n.est_rows > n.rows_out ? 'high' : 'low'}`, scale: (v, all) => Math.log10(v) / Math.max(Math.log10(Math.max(...all)), 1) },
  size: { label: 'Output size', value: n => n.result_bytes || 0, text: n => bytes(n.result_bytes || 0), scale: (v, all) => v / (Math.max(...all) || 1) },
};
/** Past this many steps, a change of layout is shown at once rather than animated. */
const MANY = 400;
const cut = (s, n) => s.length > n ? `${s.slice(0, n - 1)}…` : s;
export const found = (n, q, sources) => !!q && `${kind(n.kind)} ${detail(n, sources)}`.toLowerCase().includes(q.toLowerCase());

/** What a step shows when the pointer rests on it. */
export function hint(n, cpu, sources) {
  const rows = [`${kind(n.kind)}${detail(n, sources) ? `: ${cut(detail(n, sources), 90)}` : ''}`];
  if (!n.measured) return rows[0];
  rows.push(`Rows\t${n.rows_in == null || n.kind === 'scan' ? count(n.rows_out) : `${count(n.rows_in)} in, ${count(n.rows_out)} out`}`);
  if (n.est_rows != null) rows.push(`Expected\t${count(n.est_rows)}`);
  rows.push(`CPU time\t${ms(n.elapsed_ms)}${cpu ? `, ${pct(n.elapsed_ms / cpu)} of the run` : ''}`);
  if (n.result_bytes) rows.push(`Output\t${bytes(n.result_bytes)}`);
  if (n.spilled) rows.push('Used disk\tyes');
  return rows.join('\n');
}

export class PlanGraph {
  constructor(el, onSelect) {
    this.el = el; this.onSelect = onSelect; this.collapsed = new Set(); this.v = { x: 0, y: 0, k: 1 }; this.moved = false; this.s = {};
    this.at = new Map(); this.parts = new Map(); this.hover = null; this.walk = null; this.stops = {};
    const tool = (z, name, label) => `<button type="button" data-z="${z}" aria-label="${label}" data-tip="${label}">${icon(name)}</button>`;
    el.innerHTML = `<svg class="pg" tabindex="0" role="group" aria-label="Plan graph. Data flows from the sources to the result. Use the arrow keys to move between steps."><defs><pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r="1" style="fill:var(--line)"/></pattern></defs><rect class="back" width="100%" height="100%" fill="url(#dots)"/><g class="vp"><g class="edges"></g><g class="labels"></g><g class="nodes"></g></g></svg>
      <div class="zoom">${tool('in', 'plus', 'Zoom in')}${tool('out', 'minus', 'Zoom out')}${tool('fit', 'fit', 'Fit the whole plan')}<span class="d" data-k data-tip="Zoom\nPinch, or hold Ctrl or ⌘ and scroll"></span></div>
      <div class="walk"><button type="button" data-w="start">${icon('walk')} Walk through</button><span hidden><button type="button" data-w="back">Back</button><b role="status"></b><button type="button" class="go" data-w="next">Next</button><button type="button" data-w="end">Done</button></span></div><svg class="mini" aria-hidden="true"></svg>`;
    const $ = s => el.querySelector(s);
    this.svg = $('.pg'); this.vp = $('.vp'); this.mini = $('.mini'); this.layers = { edges: $('.edges'), labels: $('.labels'), nodes: $('.nodes') };
    this.size = new ResizeObserver(() => { if (this.plan) this.moved ? this.apply() : this.fit(this.ready); }); this.size.observe(el);
    this.svg.addEventListener('pointerdown', e => { if (e.button) return; this.stops.view?.(); this.pan = { x: e.clientX, y: e.clientY, vx: this.v.x, vy: this.v.y, on: false }; });
    this.svg.addEventListener('pointermove', e => {
      if (!this.pan) return;
      const dx = e.clientX - this.pan.x, dy = e.clientY - this.pan.y;
      if (!this.pan.on && Math.hypot(dx, dy) < 4) return;
      if (!this.pan.on) { this.pan.on = true; this.svg.setPointerCapture(e.pointerId); }
      this.v = { ...this.v, x: this.pan.vx + dx, y: this.pan.vy + dy }; this.moved = true; this.apply();
    });
    const end = () => { this.dragged = this.pan?.on; this.pan = null; };
    this.svg.addEventListener('pointerup', end); this.svg.addEventListener('pointercancel', end);
    this.svg.addEventListener('pointerover', e => { if (!this.pan?.on) this.trace(e.target.closest('[data-id]')); });
    this.svg.addEventListener('pointerleave', () => this.trace(null));
    this.svg.addEventListener('click', e => {
      if (this.dragged) { this.dragged = false; return; }
      const t = e.target.closest('[data-fold]'), n = e.target.closest('[data-id]');
      if (t) this.fold(+t.dataset.fold); else if (n) this.onSelect(+n.dataset.id === this.s.selected ? null : +n.dataset.id); else if (this.s.selected != null) this.onSelect(null);
    });
    // Plain scrolling keeps scrolling the page, except full screen. A trackpad pinch arrives with ctrlKey set.
    this.svg.addEventListener('wheel', e => { if (!e.ctrlKey && !e.metaKey && !document.fullscreenElement) return; e.preventDefault(); const r = this.svg.getBoundingClientRect(); this.zoom(Math.exp(-e.deltaY * (e.ctrlKey ? .01 : .003)), e.clientX - r.left, e.clientY - r.top, false); }, { passive: false });
    this.svg.addEventListener('keydown', e => this.key(e));
    $('.zoom').addEventListener('click', e => { const z = e.target.closest('[data-z]')?.dataset.z; if (z === 'fit') { this.moved = false; this.fit(); } else if (z) this.zoom(z === 'in' ? 1.35 : 1 / 1.35); });
    $('.walk').addEventListener('click', e => { const w = e.target.closest('[data-w]')?.dataset.w; if (w) this.step({ start: 0, back: this.walk - 1, next: this.walk + 1, end: null }[w]); });
    this.mini.addEventListener('pointerdown', e => { const r = this.mini.getBoundingClientRect(), m = this.m; this.center((e.clientX - r.left) / m.k + m.x, (e.clientY - r.top) / m.k + m.y); });
  }
  destroy() { this.size.disconnect(); Object.values(this.stops).forEach(stop => stop?.()); }

  /** `s`: {graph, id, metric, across, selected, search, path, tags, sources, cpu}. `across` null means whichever way fits better. */
  update(s) {
    const fresh = s.id !== this.s.id, refit = fresh || s.across !== this.s.across;
    if (fresh) { this.collapsed.clear(); this.at.clear(); this.parts.clear(); Object.values(this.layers).forEach(l => l.replaceChildren()); this.step(null, false); }
    this.s = s; this.draw();
    if (refit) { this.moved = false; this.fit(!fresh); } else this.apply();
  }
  fold(id) { if (!this.collapsed.delete(id)) this.collapsed.add(id); this.draw(); if (this.moved) this.apply(); else this.fit(); }
  plans() {
    const [W, H] = this.box(), { across } = this.s, make = a => layout(this.s.graph, { collapsed: this.collapsed, across: a });
    if (across != null) return [make(across), across];
    const room = p => Math.min(1, (W - 48) / p.width, (H - 96) / p.height), a = make(true), b = make(false);
    // A fold must not turn the graph round, so the way it faces is chosen once.
    this.way = { id: this.s.id, across: this.way?.id === this.s.id ? this.way.across : room(a) >= room(b) };
    return [this.way.across ? a : b, this.way.across];
  }

  draw() {
    const { graph, metric, selected, search, path, sources, tags = new Map(), cpu } = this.s, m = METRICS[metric], first = !this.at.size;
    const before = this.plan; [this.plan, this.across] = this.plans();
    const all = graph.nodes.filter(n => n.measured).map(m.value), hot = new Set(path || []), live = new Set();
    const upsert = (layer, key, tag, html) => {
      live.add(key);
      let part = this.parts.get(key);
      if (!part) { part = { el: document.createElementNS('http://www.w3.org/2000/svg', tag), html: null }; this.parts.set(key, part); this.layers[layer].append(part.el); }
      if (part.html !== html) { part.html = html; part.el.innerHTML = html; }
      return part.el;
    };
    for (const e of this.plan.edges) {
      const n = graph.nodes.find(x => x.op_id === e.from), on = hot.has(e.from) && hot.has(e.to), wide = n.measured ? 1.2 + Math.log10(n.rows_out + 1) * .6 : 1.5, ink = on ? '--blue' : '--edge';
      upsert('edges', `e${e.from}-${e.to}`, 'g', `<path class="line" style="fill:none;stroke:var(${ink});stroke-width:${wide.toFixed(1)};stroke-opacity:${on ? .55 : .8}"/><path class="flow" style="fill:none;stroke:var(--blue);stroke-width:2.5"/><path class="head" d="M-9-4.5 0 0-9 4.5z" style="fill:var(${ink})"/>`);
      upsert('labels', `l${e.from}-${e.to}`, 'g', n.measured ? `<text style="fill:var(--ink2);stroke:var(--sub);stroke-width:5px;paint-order:stroke;font-size:11.5px;text-anchor:middle">${count(n.rows_out)}</text>` : '');
    }
    for (const p of this.plan.nodes) {
      const el = upsert('nodes', `n${p.id}`, 'g', this.card(p, { m, all, metric, tag: tags.get(p.id), sources, sel: p.id === selected, cpu, last: !graph.edges.some(e => e.from === p.id) }));
      el.dataset.id = p.id; el.dataset.tip = hint(p.node, cpu, sources); el.style.cursor = 'pointer';
      el.classList.toggle('miss', !!search && !found(p.node, search, sources));
    }
    // Where each step comes from: its old place, the step it unfolds from, or, the first time, its own place.
    const goal = new Map(this.plan.nodes.map(p => [p.id, p])), reader = id => graph.edges.find(e => e.from === id)?.to, most = Math.max(1, ...this.plan.nodes.map(p => p.main));
    const from = new Map(), near = (id, map) => { let r = id; for (let i = 0; r != null && i < graph.nodes.length; i++) { if (map.has(r)) return map.get(r); r = reader(r); } return null; };
    for (const [id, p] of goal) { const old = this.at.get(id), up = old || (first ? null : near(id, this.at)); from.set(id, old ? { ...old } : { x: (up || p).x, y: (up || p).y, o: 0 }); }
    const gone = [...this.at].filter(([id]) => !goal.has(id)).map(([id, p]) => [id, p, near(id, goal)]);
    const stale = [...this.parts.keys()].filter(k => !live.has(k));
    this.stops.nodes?.();
    const lead = first ? .6 : 0, late = p => first ? p.main / most * lead : 0;
    const move = t => {
      for (const [id, p] of goal) { const a = from.get(id), u = Math.min(1, Math.max(0, (t - late(p)) / (1 - lead))); this.at.set(id, { x: a.x + (p.x - a.x) * u, y: a.y + (p.y - a.y) * u, o: a.o + (1 - a.o) * u }); }
      for (const [id, a, to] of gone) this.at.set(id, { x: a.x + ((to || a).x - a.x) * t, y: a.y + ((to || a).y - a.y) * t, o: a.o * (1 - t) });
      this.place();
    };
    const same = before && !first && !gone.length && [...goal].every(([id, p]) => { const a = this.at.get(id); return a && a.x === p.x && a.y === p.y && a.o === 1; });
    const done = () => { for (const k of stale) { this.parts.get(k)?.el.remove(); this.parts.delete(k); } for (const [id] of gone) this.at.delete(id); };
    if (same) { move(1); done(); } else this.stops.nodes = tween(graph.nodes.length > MANY ? 0 : first ? 620 : 340, move, done);
    this.mark();
  }
  card(p, { m, all, metric, tag, sources, sel, cpu, last }) {
    const n = p.node, { w, h } = NODE, { name, hue } = look(snake(n.kind)), wrong = miss(n) >= 10;
    const f = n.measured ? Math.min(1, Math.max(0, m.scale(m.value(n), all))) : 0, note = tag || (n.spilled ? ['Used disk', 1] : wrong ? [`expected ${count(n.est_rows)} rows`, 1] : null);
    const text = (x, y, s, ink, size, more = '') => `<text x="${x}" y="${y}" style="fill:var(${ink});font-size:${size}px;${more}">${esc(s)}</text>`, across = this.across;
    return `<g class="node">${sel ? `<rect x="-4" y="-4" width="${w + 8}" height="${h + 8}" rx="12" style="fill:var(--blue);fill-opacity:.16"/>` : ''}<rect class="card" width="${w}" height="${h}" rx="8" style="fill:var(--bg);stroke:var(${sel ? '--blue' : note?.[1] ? '--mark' : '--edge'});stroke-width:${sel ? 2 : 1}"/>
      ${n.measured && metric !== 'estimate' && f > .15 ? `<rect x="1" y="1" width="${w - 2}" height="${h - 2}" rx="7" style="fill:var(--mark);fill-opacity:${(f * .2).toFixed(2)}"/>` : ''}<rect class="tile" x="10" y="10" width="30" height="30" rx="7" style="fill:${hue};fill-opacity:.14"/><g class="glyph" transform="translate(17 17)" style="color:${hue}">${icon(name)}</g>
      ${text(50, 23, kind(n.kind), '--ink', 13.5, 'font-weight:600')}<g class="fine">${text(50, 39, cut(detail(n, sources), 25), '--ink2', 12)}
      ${note ? text(11, 60, cut(note[0], 24), note[1] ? '--warn' : '--blue', 11.5) : text(11, 60, !n.measured ? '' : last && metric !== 'rows' ? `${count(n.rows_out)} rows` : metric === 'cpu' && cpu ? `${pct(n.elapsed_ms / cpu)} of the CPU` : '', '--ink2', 11.5)}${text(w - 11, 60, n.measured ? m.text(n) : this.s.graph.measured ? 'not timed' : '', '--ink', 12, 'text-anchor:end;font-weight:550')}
      ${n.measured ? `<rect x="11" y="${h - 12}" width="${w - 22}" height="4" rx="2" style="fill:var(--track)"/><rect class="meter" x="11" y="${h - 12}" width="${((w - 22) * f).toFixed(1)}" height="4" rx="2" style="fill:var(${metric === 'estimate' && wrong ? '--mark' : '--blue'})"/>` : ''}</g>
      ${p.inputs ? `<g data-fold="${+n.op_id}" transform="translate(${across ? 0 : w / 2} ${across ? h / 2 : 0})"><circle r="13" style="fill:transparent"/><rect x="${p.hidden ? -16 : -8}" y="-8" width="${p.hidden ? 32 : 16}" height="16" rx="8" style="fill:var(--bg);stroke:var(--edge)"/><text y="4" style="fill:var(--ink2);font-size:11px;text-anchor:middle">${p.hidden ? `+${p.hidden}` : '−'}</text></g>` : ''}</g>`;
  }
  /** Put every step and edge where `this.at` says it is now. */
  place() {
    const { w, h } = NODE, { across } = this;
    for (const [id, p] of this.at) { const el = this.parts.get(`n${id}`)?.el; if (el) { el.setAttribute('transform', `translate(${p.x.toFixed(1)} ${p.y.toFixed(1)})`); el.style.opacity = p.o; } }
    for (const { from, to } of this.s.graph.edges) {
      const line = this.parts.get(`e${from}-${to}`)?.el, a = this.at.get(from), b = this.at.get(to);
      if (!line || !a || !b) continue;
      const [x1, y1, x2, y2] = across ? [a.x + w, a.y + h / 2, b.x - 10, b.y + h / 2] : [a.x + w / 2, a.y + h, b.x + w / 2, b.y - 10], mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
      const d = across ? `M${x1} ${y1}C${mx} ${y1} ${mx} ${y2} ${x2 - 7} ${y2}` : `M${x1} ${y1}C${x1} ${my} ${x2} ${my} ${x2} ${y2 - 7}`;
      line.children[0].setAttribute('d', d); line.children[1].setAttribute('d', d); line.children[2].setAttribute('transform', `translate(${x2} ${y2})${across ? '' : ' rotate(90)'}`);
      line.style.opacity = Math.min(a.o, b.o);
      const label = this.parts.get(`l${from}-${to}`).el; label.setAttribute('transform', `translate(${mx - (across ? 4 : 0)} ${my + (across ? -6 : 4)})`); label.style.opacity = line.style.opacity;
    }
  }
  /** Point out what a step depends on and what depends on it. */
  trace(el) { const id = el ? +el.dataset.id : null; if (id !== this.hover) { this.hover = id; this.mark(); } }
  mark() {
    const { graph, selected } = this.s, id = this.hover ?? selected, on = id == null ? null : lineage(graph.edges, id);
    this.vp.classList.toggle('tracing', this.hover != null || this.walk != null);
    for (const [key, { el }] of this.parts) {
      const ids = key.slice(1).split('-').map(Number), hit = !!on && ids.every(i => on.has(i));
      el.classList.toggle('on', hit);
    }
  }

  box() { return [this.el.clientWidth, this.el.clientHeight]; }
  look(to, smooth = true) {
    this.stops.view?.();
    const from = { ...this.v };
    this.stops.view = tween(smooth ? 320 : 0, t => { this.v = { x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t, k: from.k + (to.k - from.k) * t }; this.apply(); });
  }
  fit(smooth = true) {
    const [W, H] = this.box(), { width, height } = this.plan;
    if (!W || !width) return;
    const k = Math.min(1, (W - 48) / width, (H - 96) / height);
    this.ready = true;
    this.look({ k, x: (W - width * k) / 2, y: Math.max(20, (H - 56 - height * k) / 2) }, smooth);
  }
  zoom(f, x = this.el.clientWidth / 2, y = this.el.clientHeight / 2, smooth = true) {
    const k = Math.min(3, Math.max(.1, this.v.k * f)), r = k / this.v.k;
    this.moved = true; this.look({ k, x: x - (x - this.v.x) * r, y: y - (y - this.v.y) * r }, smooth);
  }
  center(x, y, k = this.v.k) { const [W, H] = this.box(); this.moved = true; this.look({ k, x: W / 2 - x * k, y: H / 2 - y * k }); }
  /** Bring a step into view, opening any folded step after it. */
  show(id, always = false) {
    let p = this.plan.nodes.find(n => n.id === id);
    if (!p) { this.collapsed.clear(); this.draw(); p = this.plan.nodes.find(n => n.id === id); if (!p) return; }
    const [W, H] = this.box(), { x, y, k } = this.v, l = p.x * k + x, t = p.y * k + y;
    if (always || k < .6 || l < 8 || t < 8 || l + NODE.w * k > W - 8 || t + NODE.h * k > H - 60) this.center(p.x + NODE.w / 2, p.y + NODE.h / 2, Math.max(k, .9));
  }
  /** The walkthrough: one step at a time, in the order data passes through them. */
  step(i, tell = true) {
    const order = this.plan && this.s.graph ? flow(this.plan.nodes) : [], on = i != null && i >= 0 && i < order.length, bar = this.el.querySelector('.walk'), was = this.walk;
    this.walk = on ? i : null;
    bar.children[0].hidden = on; bar.children[1].hidden = !on;
    if (on) {
      bar.querySelector('b').textContent = `Step ${i + 1} of ${order.length}`; bar.querySelector('[data-w=back]').disabled = !i; bar.querySelector('[data-w=next]').disabled = i === order.length - 1;
      this.onSelect(order[i]); this.show(order[i], true);
      play(this.parts.get(`n${order[i]}`)?.el.querySelector('.card'), [{ strokeWidth: 8 }, {}], { ms: 500 });
    } else if (tell && was != null) { this.onSelect(null); this.moved = false; this.fit(); }
    if (this.s.graph) this.mark();
  }
  apply() {
    const { x, y, k } = this.v, [W, H] = this.box(), { width, height, nodes } = this.plan;
    this.vp.setAttribute('transform', `translate(${x} ${y}) scale(${k})`); this.vp.classList.toggle('far', k < .5);
    const dots = this.svg.querySelector('#dots'); dots.setAttribute('patternTransform', `translate(${x} ${y}) scale(${Math.max(k, .5)})`);
    this.el.querySelector('[data-k]').textContent = `${Math.round(k * 100)}%`;
    const whole = x >= -1 && y >= -1 && x + width * k <= W + 1 && y + height * k <= H + 1;
    this.mini.classList.toggle('off', whole && k > .5);
    const mw = 168, mh = 104, mk = Math.min((mw - 8) / width, (mh - 8) / height), mx = -(mw / mk - width) / 2, my = -(mh / mk - height) / 2;
    this.m = { k: mk, x: mx, y: my };
    this.mini.setAttribute('viewBox', `${mx} ${my} ${mw / mk} ${mh / mk}`);
    this.mini.innerHTML = nodes.map(p => `<rect x="${p.x}" y="${p.y}" width="${NODE.w}" height="${NODE.h}" rx="8" style="fill:${p.id === this.s.selected ? 'var(--blue)' : look(snake(p.node.kind)).hue};fill-opacity:${p.id === this.s.selected ? 1 : .5}"/>`).join('') + `<rect x="${-x / k}" y="${-y / k}" width="${W / k}" height="${H / k}" style="fill:var(--blue);fill-opacity:.1;stroke:var(--blue);stroke-width:${1.5 / mk}"/>`;
  }
  key(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const { graph, selected } = this.s, { across } = this, cur = this.plan.nodes.find(p => p.id === selected);
    if (e.key === '+' || e.key === '=') this.zoom(1.35); else if (e.key === '-') this.zoom(1 / 1.35); else if (e.key === '0') { this.moved = false; this.fit(); } else if (e.key === 'Escape' && selected != null) { this.walk == null ? this.onSelect(null) : this.step(null); } else if (/^Arrow/.test(e.key)) {
      let next;
      if (!cur) next = flow(this.plan.nodes)[0];
      else {
        const [into, on] = across ? ['ArrowLeft', 'ArrowRight'] : ['ArrowUp', 'ArrowDown'], side = across ? 'y' : 'x';
        if (e.key === into) next = this.plan.edges.find(d => d.to === selected)?.from;
        else if (e.key === on) next = graph.edges.find(d => d.from === selected)?.to;
        else { const row = this.plan.nodes.filter(p => p.main === cur.main).sort((a, b) => a[side] - b[side]); next = row[row.indexOf(cur) + (/Right|Down/.test(e.key) ? 1 : -1)]?.id; }
      }
      if (next != null) { this.onSelect(next); this.show(next); }
    } else return;
    e.preventDefault(); e.stopPropagation();
  }
  export(name) {
    const css = getComputedStyle(document.documentElement), { width, height } = this.plan, copy = this.vp.cloneNode(true);
    copy.querySelectorAll('.flow').forEach(x => x.remove());
    const body = copy.innerHTML.replace(/var\((--[a-z0-9]+)\)/g, (_, v) => css.getPropertyValue(v).trim());
    download(name, `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-24 -24 ${width + 48} ${height + 48}" width="${width + 48}" height="${height + 48}" font-family="system-ui,sans-serif"><rect x="-24" y="-24" width="100%" height="100%" fill="${css.getPropertyValue('--bg').trim()}"/>${body}</svg>`, 'image/svg+xml');
  }
}
