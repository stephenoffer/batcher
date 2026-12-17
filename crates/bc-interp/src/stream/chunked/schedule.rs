//! Run a batch of uneven tasks across the current pool, the heaviest first, results in order.
//!
//! A resident Parquet read is row groups of very different sizes: a wide dimension's next to a
//! narrow fact's. Handed to a parallel iterator in list order, the heaviest can be among the last
//! to start and then run alone while every other worker waits. TPC-H q10 at sf100 did exactly
//! that: half of the time it spent on one core was one thread decoding a `customer` row group's
//! strings, with every other engine thread asleep. Greedy longest-first list scheduling (Graham)
//! starts the heavy tasks while the pool is full and leaves only light ones for the end.

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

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
}
