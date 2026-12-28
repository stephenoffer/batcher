/** The icons: one stroke width, a 16 pixel grid, and the color of the text around them. Pure. */
const PATHS = {
  home: 'M2.5 7.5 8 3l5.5 4.5M4 6.5V13h8V6.5', pipelines: 'M2.5 3.5h4v3h-4zM9.5 9.5h4v3h-4zM6.5 5h2a2 2 0 0 1 2 2v2.5', runs: 'M5 3.5 12 8l-7 4.5z', warnings: 'M8 2.8 14 13H2zM8 6.6v3M8 11.2v.1', logs: 'M3 4h10M3 8h10M3 12h6', system: 'M3 3h10v4H3zM3 9h10v4H3zM5.2 5h.1M5.2 11h.1', help: 'M6 6.2a2 2 0 1 1 2.8 1.9c-.6.3-.8.7-.8 1.3M8 11.6v.1M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12z',
  streams: 'M2 5.5c2 0 2-2 4-2s2 2 4 2 2-2 4-2M2 9c2 0 2-2 4-2s2 2 4 2 2-2 4-2M2 12.5c2 0 2-2 4-2s2 2 4 2 2-2 4-2',
  learning: 'M2.5 13.5h11M4 11l3-3.5 2.5 2L13 4.5M13 7.5v-3h-3',
  read: 'M3 4.2C3 3 5.2 2.3 8 2.3s5 .7 5 1.9-2.2 1.9-5 1.9-5-.7-5-1.9zM3 4.2v7.6c0 1.2 2.2 1.9 5 1.9s5-.7 5-1.9V4.2M3 8c0 1.2 2.2 1.9 5 1.9S13 9.2 13 8', filter: 'M2.5 3.5h11L9.5 8.5v4l-3 1v-5z', columns: 'M3 3h10v10H3zM6.3 3v10M9.7 3v10', join: 'M6.3 12a4 4 0 1 1 0-8 4 4 0 0 1 0 8zM9.7 12a4 4 0 1 1 0-8 4 4 0 0 1 0 8z', group: 'M12 3.5H4L8.3 8 4 12.5h8', sort: 'M5 3v10M2.8 10.8 5 13l2.2-2.2M9 4h5M9 8h3.5M9 12h2', limit: 'M3 3h10M8 13V6.5M5.3 9 8 6.3 10.7 9', window: 'M2.5 3h11v10h-11zM2.5 6.5h11M6 6.5V13', code: 'M5.5 4.5 2 8l3.5 3.5M10.5 4.5 14 8l-3.5 3.5', stack: 'm8 2.5 5.5 3L8 8.5l-5.5-3zM2.5 8.5l5.5 3 5.5-3', dots: 'M4 8h.1M8 8h.1M12 8h.1',
  search: 'M7 11.5a4.5 4.5 0 1 0 0-9 4.5 4.5 0 0 0 0 9zM10.3 10.3 13.5 13.5', sun: 'M8 10.8a2.8 2.8 0 1 0 0-5.6 2.8 2.8 0 0 0 0 5.6zM8 1.5v1.3M8 13.2v1.3M1.5 8h1.3M13.2 8h1.3M3.4 3.4l.9.9M11.7 11.7l.9.9M12.6 3.4l-.9.9M4.3 11.7l-.9.9', moon: 'M13 9.5A5.5 5.5 0 0 1 6.5 3a5.5 5.5 0 1 0 6.5 6.5z', pause: 'M5.5 3.5v9M10.5 3.5v9', plus: 'M8 3.5v9M3.5 8h9', minus: 'M3.5 8h9', fit: 'M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10', turn: 'M3 9V5.5A2.5 2.5 0 0 1 5.5 3H13M10.5.8 13 3l-2.5 2.2M6 13h7V7.5', full: 'M9.5 2.5h4v4M6.5 13.5h-4v-4M13.5 2.5 9 7M2.5 13.5 7 9', save: 'M8 2.5V10M4.8 7 8 10.2 11.2 7M3 13.5h10', walk: 'M3 8h.1M7 8h.1M10 4.5 13.5 8 10 11.5',
};
export const ICONS = Object.keys(PATHS);
export const icon = (name, size = 16) => `<svg class="i" width="${size}" height="${size}" viewBox="0 0 16 16" aria-hidden="true" style="fill:none;stroke:currentColor;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round"><path d="${PATHS[name] || PATHS.dots}"/></svg>`;

const FAMILY = {
  scan: ['read', 'read'], filter: ['filter', 'shape'], project: ['columns', 'shape'], row_id: ['columns', 'shape'], sample: ['filter', 'shape'], unnest: ['stack', 'shape'], unpivot: ['columns', 'shape'],
  hash_join: ['join', 'join'], join: ['join', 'join'], asof_join: ['join', 'join'], range_join: ['join', 'join'], union: ['stack', 'join'],
  aggregate: ['group', 'group'], distinct: ['group', 'group'], window: ['window', 'group'], sort: ['sort', 'order'], top_n: ['sort', 'order'], limit: ['limit', 'order'], map_batches: ['code', 'code'], mapbatches: ['code', 'code'],
};
/** A step's icon and the color of its kind: reading, shaping, joining, grouping, ordering, or your own code. */
export const look = tag => { const [name, hue] = FAMILY[tag] || ['dots', 'shape']; return { name, hue: `var(--h${hue})` }; };
