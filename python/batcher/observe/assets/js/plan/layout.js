/** Plan graph layout. Pure. The result is at the top or left; its inputs sit below or to the right. */
export const NODE = { w: 208, h: 66, gapX: 28, gapY: 46 };

export function layout(graph, { collapsed = new Set(), across = false } = {}) {
  const nodes = new Map(graph.nodes.map(n => [n.op_id, n])), inputs = new Map(), fed = new Set();
  for (const { from, to } of graph.edges) if (nodes.has(from) && nodes.has(to)) {
    if (!inputs.has(to)) inputs.set(to, []);
    inputs.get(to).push(from); fed.add(from);
  }
  const roots = [...nodes.keys()].filter(id => !fed.has(id)), level = new Map(), order = new Map();
  const kids = id => collapsed.has(id) ? [] : inputs.get(id) || [];
  // Longest path from the result, so a shared input sits below everything that reads it.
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
  const { w, h, gapX, gapY } = NODE;
  const placed = [...level.keys()].map(id => {
    const a = order.get(id), b = level.get(id);
    return { id, node: nodes.get(id), inputs: (inputs.get(id) || []).length, hidden: collapsed.has(id) ? below(id) : 0, x: across ? b * (w + 74) : a * (w + gapX), y: across ? a * (h + 18) : b * (h + gapY) };
  });
  return {
    nodes: placed, edges: graph.edges.filter(e => level.has(e.from) && level.has(e.to) && !collapsed.has(e.to)),
    width: Math.max(0, ...placed.map(p => p.x + w)), height: Math.max(0, ...placed.map(p => p.y + h)),
  };
}
