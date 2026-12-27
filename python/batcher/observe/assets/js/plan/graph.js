/** The plan graph: pan, zoom, fit, minimap, collapse, search, keyboard movement and SVG export. */
import { bytes, count, esc, ms } from '../core/format.js';
import { detail, kind, miss } from '../core/words.js';
import { NODE, layout } from './layout.js';
import { download } from '../core/ui.js';

export const METRICS = {
  cpu: { label: 'CPU time', value: n => n.elapsed_ms, text: n => ms(n.elapsed_ms), scale: (v, all) => v / (all.reduce((a, b) => a + b, 0) || 1) },
  rows: { label: 'Rows out', value: n => n.rows_out, text: n => count(n.rows_out), scale: (v, all) => Math.log10(v + 1) / Math.log10(Math.max(...all) + 1 || 2) },
  estimate: { label: 'Estimate error', value: n => miss(n), text: n => miss(n) < 1.1 ? 'on target' : `${count(miss(n))}x ${n.est_rows > n.rows_out ? 'high' : 'low'}`, scale: (v, all) => Math.log10(v) / Math.max(Math.log10(Math.max(...all)), 1) },
  size: { label: 'Output size', value: n => n.result_bytes || 0, text: n => bytes(n.result_bytes || 0), scale: (v, all) => v / (Math.max(...all) || 1) },
};
const cut = (s, n) => s.length > n ? `${s.slice(0, n - 1)}…` : s;
export const found = (n, q, sources) => !!q && `${kind(n.kind)} ${detail(n, sources)}`.toLowerCase().includes(q.toLowerCase());

export class PlanGraph {
  constructor(el, onSelect) {
    this.el = el; this.onSelect = onSelect; this.collapsed = new Set(); this.v = { x: 0, y: 0, k: 1 }; this.moved = false; this.s = {};
    el.innerHTML = `<svg class="pg" tabindex="0" role="group" aria-label="Plan graph. Use the arrow keys to move between steps."><g class="vp"></g></svg><div class="zoom"><button type="button" data-z="in" aria-label="Zoom in">+</button><button type="button" data-z="out" aria-label="Zoom out">-</button><button type="button" data-z="fit">Fit</button><span class="d" data-k></span></div><svg class="mini" aria-hidden="true"></svg>`;
    this.svg = el.querySelector('.pg'); this.vp = el.querySelector('.vp'); this.mini = el.querySelector('.mini');
    this.size = new ResizeObserver(() => { if (this.plan) this.moved ? this.apply() : this.fit(); }); this.size.observe(el);
    this.svg.addEventListener('pointerdown', e => { if (e.button) return; this.pan = { x: e.clientX, y: e.clientY, vx: this.v.x, vy: this.v.y, on: false }; });
    this.svg.addEventListener('pointermove', e => {
      if (!this.pan) return;
      const dx = e.clientX - this.pan.x, dy = e.clientY - this.pan.y;
      if (!this.pan.on && Math.hypot(dx, dy) < 4) return;
      if (!this.pan.on) { this.pan.on = true; this.svg.setPointerCapture(e.pointerId); }
      this.v.x = this.pan.vx + dx; this.v.y = this.pan.vy + dy; this.moved = true; this.apply();
    });
    const end = () => { this.dragged = this.pan?.on; this.pan = null; };
    this.svg.addEventListener('pointerup', end); this.svg.addEventListener('pointercancel', end);
    this.svg.addEventListener('click', e => {
      if (this.dragged) { this.dragged = false; return; }
      const t = e.target.closest('[data-fold]'), n = e.target.closest('[data-id]');
      if (t) this.fold(+t.dataset.fold); else if (n) this.onSelect(+n.dataset.id === this.s.selected ? null : +n.dataset.id);
    });
    // Plain scrolling keeps scrolling the page. A trackpad pinch arrives with ctrlKey set.
    this.svg.addEventListener('wheel', e => { if (!e.ctrlKey && !e.metaKey) return; e.preventDefault(); const r = this.svg.getBoundingClientRect(); this.zoom(Math.exp(-e.deltaY * .01), e.clientX - r.left, e.clientY - r.top); }, { passive: false });
    this.svg.addEventListener('keydown', e => this.key(e));
    el.querySelector('.zoom').addEventListener('click', e => { const z = e.target.dataset.z; if (z === 'fit') { this.moved = false; this.fit(); } else if (z) this.zoom(z === 'in' ? 1.25 : .8); });
    this.mini.addEventListener('pointerdown', e => { const r = this.mini.getBoundingClientRect(), m = this.m; this.center((e.clientX - r.left) / m.k + m.x, (e.clientY - r.top) / m.k + m.y); });
  }
  destroy() { this.size.disconnect(); }

  /** `s`: {graph, id, metric, across, selected, search, path, tags, sources}. A new `id` refits the view. */
  update(s) {
    if (s.id !== this.s.id) { this.collapsed.clear(); this.moved = false; }
    const refit = s.id !== this.s.id || s.across !== this.s.across;
    this.s = s; this.draw();
    if (refit) { this.moved = false; this.fit(); } else this.apply();
  }
  fold(id) { if (!this.collapsed.delete(id)) this.collapsed.add(id); this.draw(); if (this.moved) this.apply(); else this.fit(); }

  draw() {
    const { graph, metric, across, selected, search, path, sources, tags = new Map() } = this.s, m = METRICS[metric], { w, h } = NODE;
    this.plan = layout(graph, { collapsed: this.collapsed, across });
    const at = new Map(this.plan.nodes.map(p => [p.id, p])), all = graph.nodes.filter(n => n.measured).map(m.value), hot = new Set(path || []);
    const edges = this.plan.edges.map(e => {
      const a = at.get(e.from), b = at.get(e.to), n = a.node, [x1, y1, x2, y2] = across ? [a.x, a.y + h / 2, b.x + w, b.y + h / 2] : [a.x + w / 2, a.y, b.x + w / 2, b.y + h];
      const mid = across ? (x1 + x2) / 2 : (y1 + y2) / 2, c = across ? `C${mid} ${y1} ${mid} ${y2} ${x2} ${y2}` : `C${x1} ${mid} ${x2} ${mid} ${x2} ${y2}`;
      const on = hot.has(e.from) && hot.has(e.to), wide = n.measured ? 1 + Math.log10(n.rows_out + 1) * .55 : 1.5;
      return `<path d="M${x1} ${y1}${c}" style="fill:none;stroke:var(${on ? '--blue' : '--edge'});stroke-width:${wide.toFixed(1)}"/>${n.measured ? `<text x="${across ? x1 - 6 : x1 + 8}" y="${across ? y1 - 7 : y1 - 7}" style="fill:var(--ink2);stroke:var(--sub);stroke-width:4px;paint-order:stroke;font-size:11px;text-anchor:${across ? 'end' : 'start'}">${count(n.rows_out)}</text>` : ''}`;
    });
    const nodes = this.plan.nodes.map(p => {
      const n = p.node, f = n.measured ? Math.min(1, Math.max(0, m.scale(m.value(n), all))) : 0, tag = tags.get(n.op_id) || (n.spilled ? ['Spilled', 1] : miss(n) >= 10 ? [`expected ${count(n.est_rows)}, got ${count(n.rows_out)}`, 1] : null);
      const dim = search && !found(n, search, sources), sel = n.op_id === selected, bad = metric === 'estimate' && miss(n) >= 10;
      return `<g data-id="${n.op_id}" transform="translate(${p.x} ${p.y})" style="cursor:pointer;opacity:${dim ? .3 : 1}"><title>${esc(`${kind(n.kind)} ${detail(n, sources)}`)}</title><rect width="${w}" height="${h}" rx="4" style="fill:var(--bg);stroke:var(${sel ? '--blue' : '--edge'});stroke-width:${sel ? 2.5 : 1}"/><text x="10" y="19" style="fill:var(--ink);font-size:13px;font-weight:600">${esc(kind(n.kind))}</text><text x="${w - 10}" y="19" style="fill:var(--ink);font-size:12px;text-anchor:end">${n.measured ? esc(m.text(n)) : graph.measured ? 'not timed' : ''}</text><text x="10" y="36" style="fill:var(--ink2);font-size:12px">${esc(cut(detail(n, sources), 32))}</text>${tag ? `<text x="10" y="52" style="fill:var(${tag[1] ? '--warn' : '--blue'});font-size:11px">${esc(tag[0])}</text>` : ''}${n.measured ? `<rect x="1" y="${h - 5}" width="${w - 2}" height="4" style="fill:var(--track)"/><rect x="1" y="${h - 5}" width="${((w - 2) * f).toFixed(1)}" height="4" style="fill:var(${bad ? '--mark' : '--blue'})"/>` : ''}${p.inputs ? `<g data-fold="${n.op_id}" transform="translate(${across ? w : w / 2} ${across ? h / 2 : h})"><title>${p.hidden ? 'Show' : 'Hide'} the steps feeding this one</title><circle r="12" style="fill:transparent"/><rect x="${p.hidden ? -15 : -8}" y="-8" width="${p.hidden ? 30 : 16}" height="16" rx="8" style="fill:var(--bg);stroke:var(--edge)"/><text y="4" style="fill:var(--ink2);font-size:11px;text-anchor:middle">${p.hidden ? `+${p.hidden}` : '−'}</text></g>` : ''}</g>`;
    });
    const lines = edges.map(e => e.split('<text')), labels = lines.map(l => l[1] ? `<text${l[1]}` : '');
    this.vp.innerHTML = lines.map(l => l[0]).join('') + labels.join('') + nodes.join('');
  }
  box() { return [this.el.clientWidth, this.el.clientHeight]; }
  fit() {
    const [W, H] = this.box(), { width, height } = this.plan;
    if (!W || !width) return;
    const k = Math.min(1, (W - 48) / width, (H - 84) / height);
    this.v = { k, x: (W - width * k) / 2, y: Math.max(24, (H - 52 - height * k) / 2) }; this.apply();
  }
  zoom(f, x = this.el.clientWidth / 2, y = this.el.clientHeight / 2) {
    const k = Math.min(3, Math.max(.1, this.v.k * f)), r = k / this.v.k;
    this.v = { k, x: x - (x - this.v.x) * r, y: y - (y - this.v.y) * r }; this.moved = true; this.apply();
  }
  center(x, y) { const [W, H] = this.box(); this.v.x = W / 2 - x * this.v.k; this.v.y = H / 2 - y * this.v.k; this.moved = true; this.apply(); }
  /** Bring a step into view, opening any folded step above it. */
  show(id) {
    let p = this.plan.nodes.find(n => n.id === id);
    if (!p) { this.collapsed.clear(); this.draw(); p = this.plan.nodes.find(n => n.id === id); if (!p) return; }
    const [W, H] = this.box(), { x, y, k } = this.v, l = p.x * k + x, t = p.y * k + y;
    if (k < .5) { this.v.k = 1; this.center(p.x + NODE.w / 2, p.y + NODE.h / 2); } else if (l < 8 || t < 8 || l + NODE.w * k > W - 8 || t + NODE.h * k > H - 8) this.center(p.x + NODE.w / 2, p.y + NODE.h / 2);
  }
  apply() {
    const { x, y, k } = this.v, [W, H] = this.box(), { width, height, nodes } = this.plan;
    this.vp.setAttribute('transform', `translate(${x} ${y}) scale(${k})`);
    this.el.querySelector('[data-k]').textContent = `${Math.round(k * 100)}%`;
    const whole = x >= -1 && y >= -1 && x + width * k <= W + 1 && y + height * k <= H + 1;
    this.mini.style.display = whole && k > .5 ? 'none' : '';
    const mw = 168, mh = 104, mk = Math.min((mw - 8) / width, (mh - 8) / height), mx = -(mw / mk - width) / 2, my = -(mh / mk - height) / 2;
    this.m = { k: mk, x: mx, y: my };
    this.mini.setAttribute('viewBox', `${mx} ${my} ${mw / mk} ${mh / mk}`);
    this.mini.innerHTML = nodes.map(p => `<rect x="${p.x}" y="${p.y}" width="${NODE.w}" height="${NODE.h}" style="fill:var(${p.id === this.s.selected ? '--blue' : '--edge'})"/>`).join('') + `<rect x="${-x / k}" y="${-y / k}" width="${W / k}" height="${H / k}" style="fill:var(--blue);fill-opacity:.1;stroke:var(--blue);stroke-width:${1.5 / mk}"/>`;
  }
  key(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const { graph, across, selected } = this.s, cur = this.plan.nodes.find(p => p.id === selected);
    if (e.key === '+' || e.key === '=') this.zoom(1.25); else if (e.key === '-') this.zoom(.8); else if (e.key === '0') { this.moved = false; this.fit(); } else if (/^Arrow/.test(e.key)) {
      let next;
      if (!cur) next = this.plan.nodes[0]?.id;
      else {
        const [into, back] = across ? ['ArrowRight', 'ArrowLeft'] : ['ArrowDown', 'ArrowUp'], [main, side] = across ? ['x', 'y'] : ['y', 'x'];
        if (e.key === into) next = this.plan.edges.find(d => d.to === selected)?.from;
        else if (e.key === back) next = graph.edges.find(d => d.from === selected)?.to;
        else { const row = this.plan.nodes.filter(p => p[main] === cur[main]).sort((a, b) => a[side] - b[side]); next = row[row.indexOf(cur) + (/Right|Down/.test(e.key) ? 1 : -1)]?.id; }
      }
      if (next != null) { this.onSelect(next); this.show(next); }
    } else return;
    e.preventDefault(); e.stopPropagation();
  }
  export(name) {
    const css = getComputedStyle(document.documentElement), { width, height } = this.plan;
    const body = this.vp.innerHTML.replace(/var\((--[a-z0-9]+)\)/g, (_, v) => css.getPropertyValue(v).trim());
    download(name, `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-24 -24 ${width + 48} ${height + 48}" width="${width + 48}" height="${height + 48}" font-family="system-ui,sans-serif"><rect x="-24" y="-24" width="100%" height="100%" fill="${css.getPropertyValue('--bg').trim()}"/>${body}</svg>`, 'image/svg+xml');
  }
}
