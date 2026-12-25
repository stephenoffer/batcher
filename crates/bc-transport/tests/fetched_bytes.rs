//! What a fetch reports as its bytes is what it carried, however many columns that was.
//!
//! In its own test binary because the per-peer totals are process-wide and the unit tests
//! fetch too.

use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use bc_transport::{ClientPool, ShuffleExchange, ShuffleTicket};

/// A buffer that crossed uncompressed is a slice of its message's body, so asking each for the
/// memory it keeps alive counted that body once per buffer. With no codec eight columns read as
/// ten times their bytes: the path's bandwidth was overstated by that much, and a gather
/// asked for that many fewer buckets than it had room for on each stream. A codec hides it for
/// the buffers it shrinks, which are decompressed into memory of their own.
#[tokio::test]
async fn a_wide_batch_is_counted_once_and_not_once_per_column() {
    let rows = 8_192i64;
    let mut columns: Vec<(String, ArrayRef)> = (0..8)
        .map(|c| {
            let values = Int64Array::from_iter_values((0..rows).map(|r| r * 7 + c));
            (format!("c{c}"), Arc::new(values) as ArrayRef)
        })
        .collect();
    let text = StringArray::from_iter_values((0..rows).map(|r| format!("row-{r:08}")));
    columns.push(("s".to_string(), Arc::new(text)));
    let sent = RecordBatch::try_from_iter(columns).unwrap();
    // Eight 8-byte columns, twelve characters and a 4-byte offset, plus the last offset.
    let expected = rows as u64 * (8 * 8 + 12 + 4) + 4;

    let server = ShuffleExchange::bind_ephemeral().await.unwrap();
    let ticket = ShuffleTicket::from_string("7/0/0/0/0").unwrap();
    server.publish(&ticket, vec![sent.clone()]).await.unwrap();
    let addr = server.addr().to_string();
    for codec in [0, 1] {
        bc_transport::set_compression(codec);
        bc_transport::reset_peer_transfers();
        let got = ClientPool::new()
            .fetch_required(&addr, &ticket, 4, None)
            .await
            .unwrap();
        let whole = arrow::compute::concat_batches(&sent.schema(), &got).unwrap();
        assert_eq!(whole, sent);

        let peers = bc_transport::peer_transfers();
        let (_, bytes, ..) = peers.iter().find(|p| p.0 == addr).unwrap();
        // A message boundary repeats one offset, and nothing else.
        let slack = 4 * got.len() as u64;
        assert!(
            (expected..=expected + slack).contains(bytes),
            "codec {codec}: {bytes} bytes reported for {expected}, in {} batches",
            got.len()
        );
    }
}
