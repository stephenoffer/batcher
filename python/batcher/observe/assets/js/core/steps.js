/** Every step a plan can hold: what it is called, what it does, and what to do when it is slow. Pure. */
export const STEPS = {
  scan: ['Read', 'Reads rows from a file, a table or data in memory.', 'Select only the columns you use. Filter on a partitioned or sorted column, so whole files can be skipped.'],
  filter: ['Filter', 'Keeps only the rows that match a condition.', 'Rarely slow itself. Check whether it runs late, after a join. A function applied to the column can stop the optimizer from moving it earlier.'],
  project: ['Select columns', 'Computes new columns and drops the ones no longer needed.', 'Prefer built-in expressions to a Python function.'],
  aggregate: ['Aggregate', 'Groups rows by a key and computes a summary of each group, such as a sum or a count.', 'It holds every group in memory. Filter before grouping, or group by fewer or coarser keys.'],
  sort: ['Sort', 'Orders rows by one or more columns.', 'It must see every row before it can return the first. Sort after filtering, and add a limit if you only need the top rows.'],
  hash_join: ['Join', 'Matches rows of two inputs on a key, using a hash table built from one of them.', 'Filter both inputs before the join. If the row estimate was far off, run it again: Batcher uses what it measured to plan the next run.'],
  asof_join: ['Nearest-match join', 'Matches each row with the closest earlier or later row of the other input, usually by time.', 'Filter both inputs to the time span you need before the join.'],
  range_join: ['Range join', 'Matches rows where a value falls inside a range of the other input.', 'Wide ranges match many rows. Narrow them, or add a key both inputs share.'],
  distinct: ['Distinct', 'Removes duplicate rows.', 'It holds every distinct row. Use the fewest columns that still give the right answer.'],
  union: ['Union', 'Puts the rows of its inputs together.', 'The cost is normally in the steps that feed it.'],
  window: ['Window', 'Computes a value for each row from the rows around it, such as a running total or a rank.', 'It sorts within each partition. Partition by a column that divides the data evenly.'],
  limit: ['Limit', 'Stops after a set number of rows.', 'Look at the step that feeds it, which may not be able to stop early.'],
  unnest: ['Expand lists', 'Turns a row holding a list into one row for each item.', 'It multiplies rows, and every later step pays for that. Filter before it, and expand as late as you can.'],
  unpivot: ['Unpivot', 'Turns columns into rows, one for each value.', 'It multiplies rows by the number of columns. Unpivot only the ones you need.'],
  row_id: ['Number rows', 'Gives each row a number.', 'The cost is normally in the steps that feed it.'],
  sample: ['Sample', 'Keeps a random part of the rows.', 'The cost is normally in the steps that feed it.'],
  map_batches: ['Python function', 'Runs your Python function on batches of rows.', 'Work on whole columns rather than looping over rows. A built-in expression, where one exists, is faster.'],
};
const SAME = { join: 'hash_join', top_n: 'sort', mapbatches: 'map_batches' };
export const step = tag => STEPS[tag] || STEPS[SAME[tag]];
