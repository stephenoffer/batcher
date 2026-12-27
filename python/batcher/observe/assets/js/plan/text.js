/** The plan as indented text, to paste into a message or an issue. Pure. */
import { count, ms } from '../core/format.js';
import { detail, kind } from '../core/words.js';

export function planText(rows, sources) {
  return rows.map(r => {
    const lead = r.depth ? `${r.ancestors.slice(1).map(open => open ? '│  ' : '   ').join('')}${r.last ? '└─ ' : '├─ '}` : '', facts = r.measured ? `  [${count(r.rows_out)} rows${r.est_rows == null ? '' : `, ${count(r.est_rows)} expected`}, ${ms(r.elapsed_ms)}]` : '';
    return `${lead}${kind(r.kind)} ${detail(r, sources)}`.trimEnd() + facts;
  }).join('\n');
}
