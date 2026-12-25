//! A peer that accepts connections and never answers must cost a bounded wait.
//!
//! In its own test binary because the bound is the process-wide idle timeout, which the unit
//! tests share: shortening it there would time out whichever test ran beside this one.

use std::time::{Duration, Instant};

use bc_transport::{classify, ClientPool, FetchFault, ShuffleTicket};

/// The listener's backlog completes each TCP handshake and nothing replies to the call, which
/// is what a frozen host looks like from outside. The wait for the response to *start* had no
/// bound at all, so a reducer blocked here for as long as the peer kept its socket open.
#[tokio::test(flavor = "multi_thread")]
async fn a_peer_that_never_answers_is_a_retryable_fault() {
    let idle = Duration::from_millis(500);
    bc_transport::set_transport_timeouts(idle.as_millis() as u64, 0);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let pool = ClientPool::new();
    let ticket = ShuffleTicket::from_string("7/0/0/0/0").unwrap();

    let started = Instant::now();
    let fetches = (0..8).map(|_| pool.fetch_required(&addr, &ticket, 4, None));
    let out = tokio::time::timeout(Duration::from_secs(30), futures::future::join_all(fetches))
        .await
        .expect("a hung peer blocked the gather");
    for got in out {
        let err = got.expect_err("nothing serves this address");
        assert_eq!(classify(&err), FetchFault::Retryable, "{err}");
    }
    // One attempt and one redial each, run concurrently: far less than eight in a row.
    assert!(started.elapsed() < idle * 8, "took {:?}", started.elapsed());
}
