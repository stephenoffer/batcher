//! A process-wide cache of remote object bytes, kept in fixed-size blocks: the warm path.
//!
//! **A repeated scan over an object store is bound by the network, and the bytes it moves
//! are the same every time.** TPC-H at SF1000 on eight 16-core nodes reads `lineitem` at
//! ~780 MB/s a node with the CPUs half idle (q6: 7.8 s), and every query of a sweep reads
//! most of the same column chunks again. A warehouse engine keeps those bytes near the
//! cores after the first read -- Databricks' disk cache, which its published TPC-H numbers
//! are measured with, is exactly this, on local SSD -- and this module is that cache, in
//! memory, for every remote Parquet read the native reader makes.
//!
//! **What is cached is the object's bytes, not a decode.** A block is `BLOCK` bytes of the
//! file at a `BLOCK`-aligned offset, so any read of any projection is served from whichever
//! blocks cover it: a query reading four columns warms them for another reading two, and a
//! column chunk costs its compressed size, a third to a fifth of its decoded one. A read
//! assembles its range from the cached blocks and fetches only the blocks it lacks,
//! coalesced into runs and split into concurrent GETs as any other remote read is
//! ([`crate::split_read`]). Two runs separated by at most [`GAP_BLOCKS`] uncached blocks are
//! fetched as one, the way `object_store` coalesces ranges less than 1 MiB apart, so a cold
//! read through the cache issues the GETs the uncached reader would and moves about the same
//! bytes.
//!
//! **Identity is `(uri, size, version)`,** the identity the footer cache serves by: a warm
//! footer is only returned after a `HEAD` confirms the size and the version (`ETag`, else
//! last-modified; see `crate::object_version`), and every block read of a file follows its
//! footer read. An object rewritten in place, at any size, is a new identity and misses.
//!
//! **Off by default.** `BATCHER_OBJECT_CACHE_BYTES` sets the budget in bytes *for this
//! process*. The cache lives in the process that reads, so a node running several reading
//! processes holds one per process; it is meant for the long-lived executors that read on a
//! node's behalf (the aligned and shuffle fleets run one actor per node), and the budget is
//! that process's share of the node, taken out of what execution may use.
//!
//! **The bytes returned are the bytes of the object.** A cached block is a verbatim copy of
//! a GET of the same object at the same offset, and a range is reassembled from blocks in
//! order, so a warm read is byte-identical to a cold one: this changes where bytes come
//! from, never which bytes they are. The copy is what keeps the budget honest: a slice would
//! hold its whole GET's buffer alive, so evicting all but one block of a run would free
//! nothing while the count said otherwise.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use bytes::{BufMut, Bytes, BytesMut};
use parquet::errors::{ParquetError, Result as ParquetResult};

/// Bytes per cached block.
///
/// A cold read fetches every block its ranges touch, so a block is the unit of over-read and
/// has to be small against a column chunk, which is far smaller than a file. The public TPC-H
/// sf10 `lineitem` files hold 49 row groups in 271 MiB: about 350 KiB a column chunk. At 4 MiB
/// a block, one chunk pulled in most of its row group, and a cold query through the cache
/// moved 2.4x (q14) to 8.1x (q4) the bytes the uncached reader did, which made the first run
/// 35% slower (geomean over TPC-H, 2026-12-27). At 64 KiB the same queries read 1.03-1.13x
/// the uncached bytes. A run of missing blocks is still one GET however small its blocks,
/// and lookups take the lock once per read, so the smaller block costs requests nothing. What
/// it does cost is a copy: a range spanning blocks is assembled into a new buffer, which
/// made warm repeats about 2% slower.
pub(crate) const BLOCK: u64 = 64 << 10;

/// The widest stretch of uncached blocks a fetch spans to keep two runs one GET: 1 MiB, the
/// gap below which `object_store` merges ranges (`OBJECT_STORE_COALESCE_DEFAULT`).
const GAP_BLOCKS: u64 = (1 << 20) / BLOCK;

/// One cached block: `object` names the file and its size, `block` the aligned offset / BLOCK.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    object: Arc<str>,
    block: u64,
}

struct Entry {
    bytes: Bytes,
    /// Set on every hit and cleared as the clock hand passes: a block read since the hand
    /// last came round is spared once. This is CLOCK, the usual approximation of LRU that
    /// needs no reordering on a hit, so a hit takes the lock only to flip a flag.
    referenced: bool,
}

#[derive(Default)]
struct Inner {
    map: HashMap<Key, Entry>,
    /// The clock: every cached key once, oldest insertion first.
    order: VecDeque<Key>,
    used: u64,
}

/// What a read finds in the cache: the blocks held, the ones it needs but lacks, and the runs
/// to fetch for them (which may span uncached blocks it does not need; see [`bridged`]).
struct Lookup {
    have: HashMap<u64, Bytes>,
    missing: Vec<u64>,
    runs: Vec<Range<u64>>,
}

/// The cache, sized once per process.
pub(crate) struct BlockCache {
    capacity: u64,
    inner: Mutex<Inner>,
    hit_bytes: AtomicU64,
    fetched_bytes: AtomicU64,
}

/// Counters of the process's cache, for diagnostics and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    /// Bytes of requested ranges served from cached blocks.
    pub hit_bytes: u64,
    /// Bytes fetched from the store to fill missing blocks, including the uncached gaps a
    /// fetch bridges; a read that fails counts nothing.
    pub fetched_bytes: u64,
    /// Bytes the cache holds now.
    pub resident_bytes: u64,
}

/// The process's cache, or `None` when `BATCHER_OBJECT_CACHE_BYTES` is unset or zero.
pub(crate) fn global() -> Option<&'static BlockCache> {
    static CACHE: OnceLock<Option<BlockCache>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            std::env::var("BATCHER_OBJECT_CACHE_BYTES")
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .filter(|&n| n > 0)
                .map(BlockCache::new)
        })
        .as_ref()
}

/// The process cache's counters; all zero when the cache is off.
pub fn stats() -> CacheStats {
    global().map_or(
        CacheStats {
            hit_bytes: 0,
            fetched_bytes: 0,
            resident_bytes: 0,
        },
        BlockCache::stats,
    )
}

/// The identity a file's blocks are cached under: its URI and its size.
pub(crate) fn object_id(uri: &str, size: u64, version: &str) -> Arc<str> {
    Arc::from(format!("{uri}#{size}#{version}"))
}

impl BlockCache {
    pub(crate) fn new(capacity: u64) -> Self {
        BlockCache {
            capacity,
            inner: Mutex::new(Inner::default()),
            hit_bytes: AtomicU64::new(0),
            fetched_bytes: AtomicU64::new(0),
        }
    }

    pub(crate) fn stats(&self) -> CacheStats {
        CacheStats {
            hit_bytes: self.hit_bytes.load(Ordering::Relaxed),
            fetched_bytes: self.fetched_bytes.load(Ordering::Relaxed),
            resident_bytes: self.inner.lock().map_or(0, |g| g.used),
        }
    }

    /// Split `needed` (sorted block indices) into the cached blocks and the missing ones, and
    /// plan the fetch: the missing blocks as runs, with short uncached gaps bridged
    /// ([`bridged`]). One lock for the whole read rather than one per block.
    fn lookup(&self, object: &Arc<str>, needed: &[u64]) -> Lookup {
        let mut have = HashMap::with_capacity(needed.len());
        let Ok(mut guard) = self.inner.lock() else {
            // A poisoned lock serves nothing from memory: every block is fetched.
            return Lookup {
                have,
                missing: needed.to_vec(),
                runs: bridged(&runs_of(needed), |_| false),
            };
        };
        let key = |block| Key {
            object: Arc::clone(object),
            block,
        };
        let mut missing = Vec::new();
        for &b in needed {
            match guard.map.get_mut(&key(b)) {
                Some(entry) => {
                    entry.referenced = true;
                    have.insert(b, entry.bytes.clone());
                }
                None => missing.push(b),
            }
        }
        let runs = bridged(&runs_of(&missing), |b| guard.map.contains_key(&key(b)));
        Lookup {
            have,
            missing,
            runs,
        }
    }

    /// Insert fetched `blocks`, then evict back under budget. One lock for the batch.
    fn put_all(&self, object: &Arc<str>, blocks: Vec<(u64, Bytes)>) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        for (block, bytes) in blocks {
            let key = Key {
                object: Arc::clone(object),
                block,
            };
            if guard.map.contains_key(&key) {
                continue; // a concurrent reader filled it first; the bytes are the same
            }
            guard.used += bytes.len() as u64;
            guard.order.push_back(key.clone());
            guard.map.insert(
                key,
                Entry {
                    bytes,
                    referenced: false,
                },
            );
        }
        // Evict until back under budget. Each referenced block is spared once per pass of
        // the hand; bounded by two passes, since the first clears every flag it meets.
        let mut budget = 2 * guard.order.len();
        while guard.used > self.capacity && budget > 0 {
            budget -= 1;
            let Some(victim) = guard.order.pop_front() else {
                break;
            };
            let spare = match guard.map.get_mut(&victim) {
                Some(entry) if entry.referenced => {
                    entry.referenced = false;
                    true
                }
                _ => false,
            };
            if spare {
                guard.order.push_back(victim);
            } else if let Some(gone) = guard.map.remove(&victim) {
                guard.used -= gone.bytes.len() as u64;
            }
        }
    }

    /// Serve `ranges` of an object of `size` bytes from cached blocks, fetching the missing
    /// blocks with `fetch` (which must return one `Bytes` per range it is given, in order).
    ///
    /// Returns one `Bytes` per requested range, in the order asked for. A range inside one
    /// block is a zero-copy slice of it; one spanning blocks is copied together.
    pub(crate) async fn read<F, Fut>(
        &self,
        object: &Arc<str>,
        size: u64,
        ranges: &[Range<u64>],
        fetch: F,
    ) -> ParquetResult<Vec<Bytes>>
    where
        F: FnOnce(Vec<Range<u64>>) -> Fut,
        Fut: Future<Output = ParquetResult<Vec<Bytes>>>,
    {
        // A range past the end names blocks that hold no bytes, and their offsets would run
        // backwards when cut out of the fetched run. The ranges come from a file's footer, so
        // a corrupt file must get an error here, as the uncached reader gives it, not a panic.
        if let Some(r) = ranges.iter().find(|r| r.end > r.start && r.end > size) {
            return Err(ParquetError::General(format!(
                "block cache: range {r:?} runs past the object's end ({size} bytes)"
            )));
        }
        let mut needed: Vec<u64> = ranges
            .iter()
            .filter(|r| r.end > r.start)
            .flat_map(|r| r.start / BLOCK..r.end.div_ceil(BLOCK))
            .collect();
        needed.sort_unstable();
        needed.dedup();

        let Lookup {
            mut have,
            missing,
            runs,
        } = self.lookup(object, &needed);

        if !runs.is_empty() {
            let byte_runs: Vec<Range<u64>> = runs
                .iter()
                .map(|r| r.start * BLOCK..(r.end * BLOCK).min(size))
                .collect();
            let fetched = fetch(byte_runs.clone()).await?;
            if fetched.len() != runs.len() {
                return Err(ParquetError::General(format!(
                    "block cache: asked for {} runs, got {}",
                    runs.len(),
                    fetched.len()
                )));
            }
            // Every run is checked before any is used, so a short answer on a later run
            // leaves nothing cached and nothing counted from the earlier ones.
            for (span, bytes) in byte_runs.iter().zip(&fetched) {
                let want = span.end - span.start;
                if bytes.len() as u64 != want {
                    return Err(ParquetError::General(format!(
                        "block cache: a {want}-byte run came back as {} bytes",
                        bytes.len()
                    )));
                }
            }
            let mut filled = Vec::with_capacity(needed.len());
            for ((blocks, span), bytes) in runs.iter().zip(&byte_runs).zip(fetched) {
                self.fetched_bytes
                    .fetch_add(span.end - span.start, Ordering::Relaxed);
                for b in blocks.clone() {
                    let lo = (b * BLOCK - span.start) as usize;
                    let hi = (((b + 1) * BLOCK).min(size) - span.start) as usize;
                    let block = bytes.slice(lo..hi);
                    filled.push((b, Bytes::copy_from_slice(&block)));
                    have.insert(b, block);
                }
            }
            self.put_all(object, filled);
        }

        let mut out = Vec::with_capacity(ranges.len());
        let mut warm = 0u64;
        for r in ranges {
            out.push(assemble(r, &have)?);
            warm += overlap_outside(r, &missing);
        }
        self.hit_bytes.fetch_add(warm, Ordering::Relaxed);
        Ok(out)
    }
}

/// Bytes of `range` that fall in blocks *not* listed in `missing` (sorted): the part served
/// warm.
fn overlap_outside(range: &Range<u64>, missing: &[u64]) -> u64 {
    if range.end <= range.start {
        return 0;
    }
    let mut total = range.end - range.start;
    for b in range.start / BLOCK..range.end.div_ceil(BLOCK) {
        if missing.binary_search(&b).is_ok() {
            let lo = range.start.max(b * BLOCK);
            let hi = range.end.min((b + 1) * BLOCK);
            total -= hi - lo;
        }
    }
    total
}

/// Contiguous runs of block indices, from a sorted, deduplicated list.
fn runs_of(blocks: &[u64]) -> Vec<Range<u64>> {
    let mut runs: Vec<Range<u64>> = Vec::new();
    for &b in blocks {
        match runs.last_mut() {
            Some(run) if run.end == b => run.end = b + 1,
            _ => runs.push(b..b + 1),
        }
    }
    runs
}

/// `runs` (sorted, disjoint) with each gap of at most [`GAP_BLOCKS`] blocks folded into the
/// runs around it, unless a block in the gap is `cached`.
///
/// Column chunks of one row group sit a few hundred KiB apart, and fetching each as its own
/// GET costs a round trip apiece where the uncached reader, through `object_store`'s
/// coalescing, sends one. The gap's bytes are the object's own and are cached like any
/// other, so bridging over-reads by at most 1 MiB a gap, which is the price `object_store`
/// already pays. A gap holding a cached block is not bridged: that would fetch bytes the
/// cache already has.
fn bridged(runs: &[Range<u64>], cached: impl Fn(u64) -> bool) -> Vec<Range<u64>> {
    let mut out: Vec<Range<u64>> = Vec::with_capacity(runs.len());
    for run in runs {
        match out.last_mut() {
            Some(prev)
                if run.start - prev.end <= GAP_BLOCKS && !(prev.end..run.start).any(&cached) =>
            {
                prev.end = run.end;
            }
            _ => out.push(run.clone()),
        }
    }
    out
}

/// `range` cut out of the blocks in `have`, which must cover it.
fn assemble(range: &Range<u64>, have: &HashMap<u64, Bytes>) -> ParquetResult<Bytes> {
    if range.end <= range.start {
        return Ok(Bytes::new());
    }
    let first = range.start / BLOCK;
    let last = (range.end - 1) / BLOCK;
    let piece = |b: u64| -> ParquetResult<Bytes> {
        let block = have
            .get(&b)
            .ok_or_else(|| ParquetError::General(format!("block cache: block {b} missing")))?;
        let base = b * BLOCK;
        let lo = (range.start.max(base) - base) as usize;
        let hi = (range.end.min(base + BLOCK) - base) as usize;
        if hi > block.len() {
            return Err(ParquetError::General(format!(
                "block cache: range {range:?} runs past the object's end"
            )));
        }
        Ok(block.slice(lo..hi))
    };
    if first == last {
        return piece(first);
    }
    let mut buf = BytesMut::with_capacity((range.end - range.start) as usize);
    for b in first..=last {
        buf.put_slice(&piece(b)?);
    }
    Ok(buf.freeze())
}

#[cfg(test)]
// A read is a list of byte ranges, and one range is the common case these tests exercise.
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// An object whose byte at offset `i` is `i % 251`, so every slice is checkable.
    fn object(size: u64) -> Bytes {
        Bytes::from((0..size).map(|i| (i % 251) as u8).collect::<Vec<u8>>())
    }

    fn fetcher(
        data: Bytes,
        calls: Arc<AtomicUsize>,
        fetched: Arc<Mutex<Vec<Range<u64>>>>,
    ) -> impl FnOnce(Vec<Range<u64>>) -> futures::future::Ready<ParquetResult<Vec<Bytes>>> {
        move |runs| {
            calls.fetch_add(1, Ordering::SeqCst);
            fetched.lock().unwrap().extend(runs.iter().cloned());
            futures::future::ready(Ok(runs
                .into_iter()
                .map(|r| data.slice(r.start as usize..r.end as usize))
                .collect()))
        }
    }

    fn read(
        cache: &BlockCache,
        data: &Bytes,
        ranges: &[Range<u64>],
    ) -> (Vec<Bytes>, usize, Vec<Range<u64>>) {
        let id = object_id("s3://b/k", data.len() as u64, "v1");
        let calls = Arc::new(AtomicUsize::new(0));
        let fetched = Arc::new(Mutex::new(Vec::new()));
        let got = futures::executor::block_on(cache.read(
            &id,
            data.len() as u64,
            ranges,
            fetcher(data.clone(), calls.clone(), fetched.clone()),
        ))
        .unwrap();
        let runs = fetched.lock().unwrap().clone();
        (got, calls.load(Ordering::SeqCst), runs)
    }

    #[test]
    fn every_range_comes_back_as_the_objects_own_bytes() {
        let size = 3 * BLOCK + 12_345; // a short last block
        let data = object(size);
        let cache = BlockCache::new(1 << 40);
        let ranges = [
            0..10,
            BLOCK - 7..BLOCK + 9, // straddles a boundary
            BLOCK..2 * BLOCK,     // exactly one block
            5..3 * BLOCK + 100,   // spans every block into the short one
            size - 3..size,       // the object's tail
            42..42,               // empty
        ];
        let (got, calls, _) = read(&cache, &data, &ranges);
        assert_eq!(calls, 1, "every missing block is fetched in one call");
        for (r, b) in ranges.iter().zip(&got) {
            assert_eq!(b, &data.slice(r.start as usize..r.end as usize), "{r:?}");
        }
    }

    #[test]
    fn a_warm_read_fetches_nothing_and_a_partly_warm_one_only_what_it_lacks() {
        let size = 5 * BLOCK;
        let data = object(size);
        let cache = BlockCache::new(1 << 40);
        read(&cache, &data, &[BLOCK..2 * BLOCK + 1]); // warms blocks 1 and 2
        let (got, calls, _) = read(&cache, &data, &[BLOCK + 3..2 * BLOCK]);
        assert_eq!(calls, 0);
        assert_eq!(cache.stats().hit_bytes, BLOCK - 3);
        assert_eq!(
            got[0],
            data.slice((BLOCK + 3) as usize..(2 * BLOCK) as usize)
        );

        let (got, calls, runs) = read(&cache, &data, &[0..5 * BLOCK]);
        assert_eq!(calls, 1);
        // Blocks 0, 3 and 4 were missing: two runs, and the warm middle is not re-fetched.
        assert_eq!(runs, vec![0..BLOCK, 3 * BLOCK..5 * BLOCK]);
        assert_eq!(got[0], data);
        assert_eq!(cache.stats().fetched_bytes, 5 * BLOCK);
    }

    #[test]
    fn the_cache_stays_within_its_budget() {
        let size = 10 * BLOCK;
        let data = object(size);
        let cache = BlockCache::new(3 * BLOCK);
        let (got, _, _) = read(&cache, &data, &[0..size]);
        assert_eq!(
            got[0], data,
            "a read larger than the cache is still answered whole"
        );
        assert!(cache.stats().resident_bytes <= 3 * BLOCK);
    }

    #[test]
    fn a_block_read_again_outlives_one_that_was_not() {
        let data = object(4 * BLOCK);
        let cache = BlockCache::new(3 * BLOCK);
        read(&cache, &data, &[0..3 * BLOCK]); // blocks 0, 1, 2
        read(&cache, &data, &[0..1]); // block 0 is hit, so it is spared once
        read(&cache, &data, &[3 * BLOCK..3 * BLOCK + 1]); // block 3 must evict one
        let (_, calls, _) = read(&cache, &data, &[0..1]);
        assert_eq!(calls, 0, "the block read again was kept");
        let (_, calls, _) = read(&cache, &data, &[BLOCK..BLOCK + 1]);
        assert_eq!(
            calls, 1,
            "the oldest block nobody re-read was the one evicted"
        );
    }

    #[test]
    fn a_short_answer_from_the_store_is_an_error_not_a_wrong_read() {
        let data = object(2 * BLOCK);
        let cache = BlockCache::new(1 << 40);
        let id = object_id("s3://b/k", data.len() as u64, "v1");
        let short = |runs: Vec<Range<u64>>| {
            futures::future::ready(Ok(runs
                .into_iter()
                .map(|r| data.slice(r.start as usize..(r.end - 1) as usize))
                .collect()))
        };
        let err = futures::executor::block_on(cache.read(&id, 2 * BLOCK, &[0..10], short));
        assert!(err.is_err());
        assert_eq!(cache.stats().resident_bytes, 0);
    }

    #[test]
    fn runs_group_contiguous_blocks() {
        assert_eq!(runs_of(&[0, 1, 2, 5, 7, 8]), vec![0..3, 5..6, 7..9]);
        assert!(runs_of(&[]).is_empty());
    }

    #[test]
    fn a_short_uncached_gap_is_bridged_and_a_long_or_cached_one_is_not() {
        let g = GAP_BLOCKS;
        let none = |_| false;
        // At most GAP_BLOCKS uncached blocks apart: one run.
        assert_eq!(bridged(&[0..1, 1 + g..2 + g], none), vec![0..2 + g]);
        // One block further: two runs.
        assert_eq!(
            bridged(&[0..1, 2 + g..3 + g], none),
            vec![0..1, 2 + g..3 + g]
        );
        // A cached block in the gap: never re-fetched.
        assert_eq!(bridged(&[0..1, 3..4], |b| b == 2), vec![0..1, 3..4]);
        // Bridging chains across several short gaps.
        assert_eq!(bridged(&[0..1, 2..3, 4..5], none), vec![0..5]);
    }

    #[test]
    fn two_column_chunks_a_short_gap_apart_are_one_fetch() {
        let data = object(64 * BLOCK);
        let cache = BlockCache::new(1 << 40);
        let far = (2 + GAP_BLOCKS) * BLOCK;
        let ranges = [10..BLOCK - 10, 4 * BLOCK + 3..5 * BLOCK, far..far + 5];
        let (got, calls, runs) = read(&cache, &data, &ranges);
        assert_eq!(calls, 1);
        // Blocks 0 and 4 are three uncached blocks apart, so they join. Block `far / BLOCK` is
        // GAP_BLOCKS + 1 blocks past block 0 alone, too far, but GAP_BLOCKS - 3 past the
        // joined run's end at block 5, so it joins as well: one GET for all three.
        assert_eq!(runs, vec![0..far + BLOCK]);
        for (r, b) in ranges.iter().zip(&got) {
            assert_eq!(b, &data.slice(r.start as usize..r.end as usize), "{r:?}");
        }
        // Over-read is the bridged gaps, nothing past the last needed block.
        assert_eq!(cache.stats().fetched_bytes, far + BLOCK);
    }

    #[test]
    fn a_cached_block_does_not_hold_its_fetchs_buffer_alive() {
        let data = object(4 * BLOCK);
        let cache = BlockCache::new(1 << 40);
        read(&cache, &data, &[0..4 * BLOCK]);
        let id = object_id("s3://b/k", data.len() as u64, "v1");
        let found = cache.lookup(&id, &[0, 1, 2, 3]);
        assert!(found.missing.is_empty());
        let (lo, hi) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
        for (b, block) in &found.have {
            let p = block.as_ptr() as usize;
            assert!(
                p < lo || p >= hi,
                "block {b} is a view of the fetched buffer"
            );
            let start = (b * BLOCK) as usize;
            assert_eq!(block, &data.slice(start..start + BLOCK as usize));
        }
    }

    /// A read through `cache` whose store answers with `data`'s bytes, returning the result.
    fn try_read(cache: &BlockCache, data: &Bytes, size: u64, ranges: &[Range<u64>]) -> bool {
        let id = object_id("s3://b/k", size, "v1");
        let calls = Arc::new(AtomicUsize::new(0));
        let fetched = Arc::new(Mutex::new(Vec::new()));
        let answer = fetcher(data.clone(), calls, fetched);
        futures::executor::block_on(cache.read(&id, size, ranges, answer)).is_ok()
    }

    #[test]
    fn a_range_past_the_objects_end_is_an_error_not_a_panic() {
        let size = 3 * BLOCK + 12_345;
        let data = object(size);
        let cache = BlockCache::new(1 << 40);
        // Past the end within bridging distance of a valid range: one run would span both.
        assert!(!try_read(
            &cache,
            &data,
            size,
            &[0..10, 5 * BLOCK..5 * BLOCK + 10]
        ));
        // One range overrunning the end across a block boundary.
        assert!(!try_read(&cache, &data, size, &[3 * BLOCK..5 * BLOCK]));
        assert_eq!(cache.stats().resident_bytes, 0);
        assert_eq!(cache.stats().fetched_bytes, 0);
        // A range ending exactly at the end is fine.
        assert!(try_read(&cache, &data, size, &[3 * BLOCK..size]));
    }

    #[test]
    fn a_short_answer_on_a_later_run_caches_and_counts_nothing() {
        let data = object(40 * BLOCK);
        let cache = BlockCache::new(1 << 40);
        let id = object_id("s3://b/k", data.len() as u64, "v1");
        let far = (2 + GAP_BLOCKS) * BLOCK; // too far to bridge: two runs
        let second_short = |runs: Vec<Range<u64>>| {
            assert_eq!(runs.len(), 2);
            let first = data.slice(runs[0].start as usize..runs[0].end as usize);
            let second = data.slice(runs[1].start as usize..(runs[1].end - 1) as usize);
            futures::future::ready(Ok(vec![first, second]))
        };
        let ranges = [0..10, far..far + 10];
        let got = cache.read(&id, 40 * BLOCK, &ranges, second_short);
        assert!(futures::executor::block_on(got).is_err());
        assert_eq!(cache.stats().resident_bytes, 0);
        assert_eq!(cache.stats().fetched_bytes, 0);
    }
}
