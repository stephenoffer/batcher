//! Run a batch of uneven tasks across the current pool, the heaviest first, results in order,
//! and cut a lazily read relation's units into the ranges the workers claim.
//!
//! A resident Parquet read is row groups of very different sizes: a wide dimension's next to a
//! narrow fact's. Handed to a parallel iterator in list order, the heaviest can be among the last
//! to start and then run alone while every other worker waits. TPC-H q10 at sf100 did exactly
//! that: half of the time it spent on one core was one thread decoding a `customer` row group's
//! strings, with every other engine thread asleep. Greedy longest-first list scheduling (Graham)
//! starts the heavy tasks while the pool is full and leaves only light ones for the end.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use rayon::prelude::*;

use crate::InterpError;

/// `f` of every item, the heaviest by `weights` started first, results in `items`' order.
///
/// Runs on the current rayon pool (wrap it in [`crate::install_on_pool`] to choose one): each
/// worker takes the heaviest item not yet started from a shared counter. Ties go to the earlier
/// item, so the start order is a function of the inputs. An item with no weight counts as zero.
///
/// # Errors
/// The first error `f` returned, in `items`' order, after every item has run.
pub fn map_largest_first<T, R, E, F>(items: &[T], weights: &[u64], f: F) -> Result<Vec<R>, E>
where
    T: Sync,
    R: Send,
    E: Send,
    F: Fn(&T) -> Result<R, E> + Sync,
{
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(weights.get(i).copied().unwrap_or(0)));
    let next = AtomicUsize::new(0);
    let lanes = rayon::current_num_threads().min(order.len()).max(1);
    let done: Vec<Vec<(usize, Result<R, E>)>> = (0..lanes)
        .into_par_iter()
        .map(|_| {
            let mut mine = Vec::new();
            while let Some(&i) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                mine.push((i, f(&items[i])));
            }
            mine
        })
        .collect();
    let mut slots: Vec<Option<Result<R, E>>> =
        std::iter::repeat_with(|| None).take(items.len()).collect();
    for (i, result) in done.into_iter().flatten() {
        slots[i] = Some(result);
    }
    slots.into_iter().flatten().collect()
}

/// `units` split into contiguous, in-order ranges for `workers` workers, each range no longer
/// than the one before it.
///
/// A range is [`PIECES_PER_WORKER`] to a worker's share at most, and once the units still
/// unassigned are few enough it takes `1 / workers` of them instead, so the last ranges are
/// single units (guided self-scheduling, capped). Workers claim ranges in order
/// ([`claim_in_order`]), so the work left when the first worker runs dry is a few units rather
/// than a whole equal range: with equal ranges that last range set the tail a query waited on
/// at the end of its scan, ~66 ms of TPC-H q6's 696 at sf100, and a worker on a busy
/// hyperthread sibling finished its ranges last.
///
/// The cap is what keeps a clustered cost spread. A date-ordered fact table under a date
/// filter has its expensive row groups in one contiguous band and the rest pruned nearly free;
/// uncapped, the first ranges were `1 / (2 * workers)` of the table, a band fell into two or
/// three of them, and TPC-DS q21, q37, q72 and q82 ran 15-25% slower over `inventory` at sf10.
///
/// The ranges are fixed before any runs and only their *assignment* to workers is dynamic,
/// and that is load-bearing: each range folds into its own partial and the partials combine
/// in range order, so a float aggregate sums in an order that depends on the plan and the
/// machine, never on timing. TPC-H q15 compares two executions' sums for equality and needs
/// exactly that.
pub(super) fn unit_ranges(units: usize, workers: usize) -> Vec<std::ops::Range<usize>> {
    let workers = workers.max(1);
    let cap = units
        .div_ceil(workers.saturating_mul(PIECES_PER_WORKER))
        .max(1);
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < units {
        let len = (units - start).div_ceil(workers).min(cap);
        ranges.push(start..start + len);
        start += len;
    }
    ranges
}

/// Ranges per worker at most, for a streamed core, spine or aggregate alike: a range is never
/// longer than this many to a worker's share.
///
/// At two per worker, sf100's ranges were ~7 row groups each and the last one to start set a
/// 300-400 ms tail with most of a 64-core box idle. A spine pays one pipeline set-up per range
/// and nothing else; an aggregate also pays one more partial to combine, which is why this was
/// measured on the near-unique keys too. A/B on TPC-H over three rounds (c4-ab-par1, 64 cores):
/// 2 -> 8 took sf100 from 31.6 to 29.2 s summed (geomean 0.91-0.93) and sf10 0.96-0.99, with
/// q13 and q18, the ~150M-group aggregates, unchanged within noise. The guided tail adds about
/// `workers * (ln(tail / workers) + 1)` single- and few-unit ranges past that: ~470 in all over
/// sf100's 4,900 `lineitem` row groups at 45 workers, against 360.
const PIECES_PER_WORKER: usize = 8;

/// `f` of every range's scan, each range a task of its own started in range order, results in
/// range order.
///
/// One task per range, spawned first-in first-out from one thread, so ranges start in order
/// (every worker, the spawning one included, takes the oldest task) and the long ones the cut
/// puts first start while the pool is full. A range is never part of a longer job: a worker
/// waiting inside one on its own nested parallel work steals at most one other range, where a
/// loop claiming ranges until none were left (the first form of this) ran that whole loop to the
/// end of the scan before the waiting range could finish.
///
/// A range that starts after another has failed is not run, as a parallel iterator's `collect`
/// into a `Result` stops handing out work: without that a cancelled scan went on to read the
/// first unit of every range left. Ranges start in order, so every skipped one comes after the
/// failure, and the error returned -- the first in range order -- is a real one.
pub(super) fn claim_in_order<R: Send>(
    lazies: &[super::units::LazyScan<'_>],
    f: impl Fn(&super::units::LazyScan<'_>) -> Result<R, InterpError> + Sync,
) -> Result<Vec<R>, InterpError> {
    let failed = AtomicBool::new(false);
    let slots: Vec<Mutex<Option<Result<R, InterpError>>>> =
        lazies.iter().map(|_| Mutex::new(None)).collect();
    rayon::scope_fifo(|scope| {
        for (lazy, slot) in lazies.iter().zip(&slots) {
            let (f, failed) = (&f, &failed);
            scope.spawn_fifo(move |_| {
                let result = if failed.load(Ordering::Relaxed) {
                    Err(InterpError::Cancelled)
                } else {
                    f(lazy)
                };
                if result.is_err() {
                    failed.store(true, Ordering::Relaxed);
                }
                *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(result);
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(PoisonError::into_inner)
                .expect("the scope waits for every range it spawned")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::map_largest_first;

    fn pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    /// Whatever order they ran in, the results come back in the items' order.
    #[test]
    fn results_keep_the_items_order() {
        let items: Vec<u64> = (0..500).collect();
        let weights: Vec<u64> = items.iter().map(|i| (i * 7919) % 101).collect();
        let got: Result<Vec<u64>, ()> =
            pool(8).install(|| map_largest_first(&items, &weights, |&i| Ok(i * 2)));
        assert_eq!(
            got.unwrap(),
            items.iter().map(|i| i * 2).collect::<Vec<_>>()
        );
    }

    /// On one worker the start order is observable: heaviest first, ties in item order.
    #[test]
    fn the_heaviest_item_starts_first() {
        let items = ["a", "b", "c", "d", "e"];
        let weights = [3, 9, 1, 9, 0];
        let started = Mutex::new(Vec::new());
        let got: Result<Vec<&str>, ()> = pool(1).install(|| {
            map_largest_first(&items, &weights, |&s| {
                started.lock().unwrap().push(s);
                Ok(s)
            })
        });
        assert_eq!(got.unwrap(), items);
        assert_eq!(started.into_inner().unwrap(), ["b", "d", "a", "c", "e"]);
    }

    /// An error is returned, the first in item order; an empty batch is an empty result.
    #[test]
    fn the_first_error_in_item_order_is_returned() {
        let items: Vec<u32> = (0..50).collect();
        let weights: Vec<u64> = items.iter().map(|&i| u64::from(i)).collect();
        let got = pool(4).install(|| {
            map_largest_first(
                &items,
                &weights,
                |&i| if i % 10 == 7 { Err(i) } else { Ok(i) },
            )
        });
        assert_eq!(got, Err(7));
        let none: Result<Vec<u32>, ()> = map_largest_first(&[], &[], |&i: &u32| Ok(i));
        assert_eq!(none, Ok(Vec::new()));
    }

    /// The ranges tile the units in order and never grow, none is longer than an equal split
    /// into `PIECES_PER_WORKER` per worker would make it, and with more than one worker the last
    /// ones are single units, so the work left when the first worker runs dry is a unit rather
    /// than an equal range. A lone worker has no tail to balance.
    #[test]
    fn ranges_tile_the_units_and_end_in_single_units() {
        for (units, workers) in [(0, 4), (1, 4), (7, 45), (490, 45), (4_900, 45), (4_900, 1)] {
            let r = super::unit_ranges(units, workers);
            assert_eq!(r.first().map_or(0, |x| x.start), 0, "{units}/{workers}");
            assert_eq!(r.last().map_or(0, |x| x.end), units, "{units}/{workers}");
            assert!(
                r.windows(2)
                    .all(|w| w[0].end == w[1].start && w[0].len() >= w[1].len()),
                "{units}/{workers}: {r:?}"
            );
            assert!(r.iter().all(|x| !x.is_empty()), "{units}/{workers}");
            let equal = units.div_ceil(workers * super::PIECES_PER_WORKER).max(1);
            assert!(
                r.iter().all(|x| x.len() <= equal),
                "{units}/{workers}: {r:?}"
            );
            if units > 0 && workers > 1 {
                assert_eq!(r.last().map(|x| x.len()), Some(1), "{units}/{workers}");
            }
        }
        assert!(super::unit_ranges(4_900, 45).len() <= 500);
    }
}
