/** What things are called on the page, and what the words mean. Pure. */
import { base, esc } from './format.js';
import { step } from './steps.js';

export const snake = k => String(k || '').replace(/([a-z])([A-Z])/g, '$1_$2').toLowerCase();
export const kind = k => step(snake(k))?.[0] || snake(k).replace(/_/g, ' ').replace(/^./, c => c.toUpperCase());
export const clean = s => (s || '').replace(/ · /g, ', ');
/** What a step does, naming the table a read is from when Batcher knows it. */
export const detail = (step, sources = []) => clean(step.detail).replace(/^source (\d+)/, (all, i) => sources[i] ? base(sources[i]) : `input ${+i + 1}`);

/** How far a row estimate was off, as a factor of at least 1 in either direction. */
export function miss(o) {
  if (!o.measured || o.est_rows == null) return 1;
  const actual = Math.max(o.rows_out, 1), guess = Math.max(o.est_rows, 1);
  return Math.max(actual / guess, guess / actual);
}

export const STATUS = { done: 'Done', failed: 'Failed', running: 'Running', cancelled: 'Cancelled', failing: 'Failing', ok: 'OK', idle: 'No recent run' };
export const status = s => `<span class="st ${esc(s)}">${STATUS[s] || esc(s)}</span>`;
export const SEVERITY = { critical: 'Critical', warning: 'Warning', info: 'Note' };
export const nameOf = p => p.name || p.title || `Pipeline ${p.id.slice(0, 8)}`;

export const TERMS = [
  ['Pipeline', 'Every run of the same query. Batcher groups runs by the shape of the plan, so running a query again with different values, or over newer data, is another run of the same pipeline.'],
  ['Run', 'One execution of a pipeline, from the call that started it to its result or its error.'],
  ['Step', 'One operation in the plan, such as reading a table, filtering, joining or sorting.'],
  ['Plan', 'The steps Batcher chose for a query and how they feed each other. The optimizer can reorder, add or remove steps, so the plan that ran can differ from the one you wrote.'],
  ['CPU time', 'Work added up over every thread. A step can use more CPU time than the run took, because threads work side by side.'],
  ['Usual time', 'The median of the runs of the same pipeline before this one, up to 50 of them.'],
  ['Row estimate', 'How many rows the optimizer expected a step to produce. It picks join order and memory from these, so a bad one can make a query slow.'],
  ['Spilled', 'A step needed more memory than it was allowed and used disk. The result is still correct, but the run is slower.'],
  ['Not accounted for', 'Time inside the run that no measured part of it covers.'],
  ['Label', 'A name your code gives to the queries it runs, with the setting observability.query_label. Useful for finding everything one job ran.'],
];
