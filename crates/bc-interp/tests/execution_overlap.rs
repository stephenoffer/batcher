//! Whether an execution had the process to itself, and whose CPU is whose when it did not.
//!
//! One test in its own binary: the ledger is process-wide, and any other test running an
//! execution alongside would change every figure here.

use std::time::{Duration, Instant};

use bc_interp::{unmetered_cpu_ns, ActiveExecution, QueryStopwatch};

fn burn() {
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(60) {
        std::hint::spin_loop();
    }
}

fn process_cpu(work: impl FnOnce()) -> u64 {
    let watch = QueryStopwatch::start();
    work();
    let q = watch.finish();
    assert!(!q.shared);
    q.cpu_ns
}

#[test]
fn overlapping_executions_split_the_cpu_they_shared() {
    // Back to back is not overlap, however many ran before.
    for _ in 0..3 {
        assert!(!QueryStopwatch::start().finish().shared);
    }

    // An unmetered execution counts, and still counts after it has finished.
    let watch = QueryStopwatch::start();
    drop(ActiveExecution::enter());
    assert!(watch.finish().shared);

    // One abandoned by an error stops counting as running.
    drop(QueryStopwatch::start());
    assert!(!QueryStopwatch::start().finish().shared);

    if !cfg!(unix) {
        return;
    }
    // Alone, then overlapped: the first owns its solo stretch and half of the joint one.
    let first = QueryStopwatch::start();
    burn();
    let second = QueryStopwatch::start();
    burn();
    let second = second.finish();
    let first = first.finish();
    assert!(first.shared && second.shared);
    assert!(second.cpu_ns > 0);
    assert!(
        first.cpu_ns > second.cpu_ns,
        "the first also ran alone: {} against {}",
        first.cpu_ns,
        second.cpu_ns
    );

    // What no document reports, and what the documents do, add up to the process: an execution
    // still running is already left out, and one that failed is given back.
    let before = unmetered_cpu_ns();
    let metered = QueryStopwatch::start();
    burn();
    let running = unmetered_cpu_ns() - before;
    let metered = metered.finish().cpu_ns;
    assert!(running < metered / 4, "{running} counted beside {metered}");
    let abandoned = QueryStopwatch::start();
    burn();
    drop(abandoned);
    let given_back = unmetered_cpu_ns() - before;
    assert!(given_back > metered / 2, "{given_back} of {metered}");
    let unmetered = ActiveExecution::enter();
    burn();
    drop(unmetered);
    let after = unmetered_cpu_ns() - before - given_back;
    assert!(after > metered / 2, "{after} of {metered}");

    // Eight at once report between them what the process used, not eight times it.
    let mut reported = 0;
    let used = {
        let mut watches = Vec::new();
        let outer = Instant::now();
        for _ in 0..8 {
            watches.push(QueryStopwatch::start());
        }
        burn();
        reported += watches.into_iter().map(|w| w.finish().cpu_ns).sum::<u64>();
        outer.elapsed().as_nanos() as u64
    };
    // One thread spun, so the process cannot have used more CPU than the wall clock.
    assert!(reported > 0);
    assert!(
        reported <= used + used / 4,
        "eight executions reported {reported} ns of CPU over {used} ns of one thread"
    );

    assert!(process_cpu(burn) > 0);
}
