/** Plan graph layout. Pure. Data flows one way: sources at the left or top, the result at the right or bottom. */
export const NODE = { w: 224, h: 80 };
const GAP = { across: { main: 88, side: 22 }, down: { main: 52, side: 32 } };

export function layout(graph, { collapsed = new Set(), across = false } = {}) {
  const nodes = new Map(graph.nodes.map(n => [n.op_id, n])), inputs = new Map(), fed = new Set();
  for (const { from, to } of graph.edges) if (nodes.has(from) && nodes.has(to)) {
    if (!inputs.has(to)) inputs.set(to, []);
    inputs.get(to).push(from); fed.add(from);
  }
  const roots = [...nodes.keys()].filter(id => !fed.has(id)), level = new Map(), order = new Map();
  const kids = id => collapsed.has(id) ? [] : inputs.get(id) || [];
  // Longest path from the result, so a shared input sits before everything that reads it.
  const visit = (id, d, path) => {
    if (path.has(id) || level.get(id) >= d) return;
    level.set(id, d); path.add(id);
    for (const k of kids(id)) visit(k, d + 1, path);
    path.delete(id);
  };
  roots.forEach(r => visit(r, 0, new Set()));
  const right = [];
  let next = 0;
  const place = id => {
    if (order.has(id)) return order.get(id);
    order.set(id, 0);
    const ks = kids(id).map(place), d = level.get(id);
    let x = ks.length ? (Math.min(...ks) + Math.max(...ks)) / 2 : next;
    // A parent centred over its inputs can still land on a neighbour from another branch.
    if (right[d] != null) x = Math.max(x, right[d] + 1);
    right[d] = x;
    if (!ks.length) next = Math.max(next, x + 1);
    order.set(id, x);
    return x;
  };
  roots.forEach(place);
  const below = id => {
    const seen = new Set(), walk = i => { for (const k of inputs.get(i) || []) if (!seen.has(k)) { seen.add(k); walk(k); } };
    walk(id);
    return seen.size;
  };
  const { w, h } = NODE, gap = GAP[across ? 'across' : 'down'], deepest = Math.max(0, ...level.values());
  const placed = [...level.keys()].map(id => {
    const side = order.get(id), main = deepest - level.get(id);
    return { id, main, node: nodes.get(id), inputs: (inputs.get(id) || []).length, hidden: collapsed.has(id) ? below(id) : 0, x: across ? main * (w + gap.main) : side * (w + gap.side), y: across ? side * (h + gap.side) : main * (h + gap.main) };
  });
  return {
    nodes: placed, edges: graph.edges.filter(e => level.has(e.from) && level.has(e.to) && !collapsed.has(e.to)),
    width: Math.max(0, ...placed.map(p => p.x + w)), height: Math.max(0, ...placed.map(p => p.y + h)),
  };
}
/** Everything a step depends on, and everything that depends on it, itself included. */
export function lineage(edges, id) {
  const out = new Set([id]);
  for (const [a, b] of [['to', 'from'], ['from', 'to']]) {
    const todo = [id];
    while (todo.length) { const at = todo.pop(); for (const e of edges) if (e[a] === at && !out.has(e[b])) { out.add(e[b]); todo.push(e[b]); } }
  }
  return out;
}
/** The order data passes through the steps: sources first, the result last. */
export const flow = nodes => [...nodes].sort((a, b) => a.main - b.main || a.y - b.y || a.x - b.x).map(p => p.id);
