//! The [`FlightService`] implementation backing a `FlightServer`, plus the
//! credit-grant encode/decode helpers it shares with the exchange client.

use std::sync::Arc;
use std::time::Duration;

use arrow::array::RecordBatch;
use arrow::datatypes::Schema;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::flight_service_server::FlightService;
use arrow_flight::{
    Action, ActionType, Criteria, Empty, FlightData, FlightDescriptor, FlightInfo,
    HandshakeRequest, HandshakeResponse, PollInfo, PutResult, SchemaResult, Ticket,
};
use futures::stream::{BoxStream, Stream, StreamExt, TryStreamExt};
use tokio::sync::Semaphore;
use tonic::{Request, Response, Status, Streaming};

use crate::store::{InflightGauge, PartitionStore};

/// The gRPC metadata key a `DoGet` caller presents its shuffle token under.
pub(crate) const AUTH_HEADER: &str = "authorization";
/// The scheme prefix of that header's value (`Bearer <token>`).
pub(crate) const AUTH_SCHEME: &str = "Bearer ";

/// Whether `provided` equals `expected`, compared in time independent of how many
/// leading bytes agree.
///
/// A short-circuiting `==` leaks, one failed request at a time, how long a common prefix
/// the guess shares with the real token — enough to recover it byte by byte over a
/// network an attacker can time. Length is not secret (it is fixed by the deployment), so
/// comparing lengths first is fine.
fn token_matches(provided: &str, expected: &str) -> bool {
    provided.len() == expected.len()
        && provided
            .bytes()
            .zip(expected.bytes())
            .fold(0u8, |acc, (a, b)| acc | (a ^ b))
            == 0
}

/// The [`FlightService`] implementation backing a [`FlightServer`].
///
/// [`FlightServer`]: crate::FlightServer
#[derive(Clone)]
pub(crate) struct FlightHandler {
    pub(crate) store: Arc<PartitionStore>,
    /// Optional shared-secret token. When set, a `do_exchange` whose first message
    /// does not carry a matching token (in `flight_descriptor.path[1]`) is rejected
    /// with `Unauthenticated` — so a process that can merely reach the port cannot
    /// exfiltrate shuffle partitions. `None` disables the check. A fleet the Python driver
    /// spawns always has one: a generated per-process secret when none is configured.
    pub(crate) token: Option<String>,
}

type DoGetStream = BoxStream<'static, Result<FlightData, Status>>;

#[tonic::async_trait]
impl FlightService for FlightHandler {
    type HandshakeStream = BoxStream<'static, Result<HandshakeResponse, Status>>;
    type ListFlightsStream = BoxStream<'static, Result<FlightInfo, Status>>;
    type DoGetStream = DoGetStream;
    type DoPutStream = BoxStream<'static, Result<PutResult, Status>>;
    type DoExchangeStream = BoxStream<'static, Result<FlightData, Status>>;
    type DoActionStream = BoxStream<'static, Result<arrow_flight::Result, Status>>;
    type ListActionsStream = BoxStream<'static, Result<ActionType, Status>>;

    // NOTE: `do_get` is the *un-credited* fetch — it encodes a whole partition
    // with no flow control, so a slow consumer could accumulate unbounded in-flight
    // frames. It is NOT on the production reducer path (which is the credit-bounded
    // `do_exchange`) and is not reachable from `bc-py`; it is retained only for the
    // crate's basic publish/fetch roundtrip tests. Do not wire it into the engine.
    async fn do_get(
        &self,
        request: Request<Ticket>,
    ) -> Result<Response<Self::DoGetStream>, Status> {
        // Auth: `do_get` shares the service and ticket space with `do_exchange`, so it
        // must enforce the same token — otherwise enabling `shuffle_token` protects the
        // credited path while leaving this one an open read of every partition. A `Ticket`
        // has no path field to carry the token (unlike `do_exchange`'s descriptor), so it
        // rides in the request's `authorization` metadata as `Bearer <token>`.
        if let Some(expected) = &self.token {
            let provided = request
                .metadata()
                .get(AUTH_HEADER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix(AUTH_SCHEME))
                .unwrap_or("");
            if !token_matches(provided, expected) {
                return Err(Status::unauthenticated("shuffle token mismatch"));
            }
        }
        let ticket = String::from_utf8(request.into_inner().ticket.to_vec())
            .map_err(|e| Status::invalid_argument(format!("ticket not valid utf-8: {e}")))?;

        let batches = self
            .store
            .get(&ticket)
            .await
            .map_err(|e| lost_bucket_status(&e))?
            .ok_or_else(|| Status::not_found(format!("unknown ticket: {ticket}")))?;

        // Empty partition: still send the schema so the reducer can reconstruct
        // an empty-but-typed result. Pick a schema from the batches if any.
        let schema = batches
            .first()
            .map_or_else(|| Arc::new(Schema::empty()), |b| b.schema());

        let batch_vec = (*batches).clone();
        let input = futures::stream::iter(batch_vec.into_iter().map(Ok));

        let stream = FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(input)
            .map_err(|e| Status::internal(format!("flight encode error: {e}")));

        Ok(Response::new(stream.boxed()))
    }

    async fn handshake(
        &self,
        _request: Request<Streaming<HandshakeRequest>>,
    ) -> Result<Response<Self::HandshakeStream>, Status> {
        Err(Status::unimplemented("handshake not implemented"))
    }

    async fn list_flights(
        &self,
        _request: Request<Criteria>,
    ) -> Result<Response<Self::ListFlightsStream>, Status> {
        Err(Status::unimplemented("list_flights not implemented"))
    }

    async fn get_flight_info(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        Err(Status::unimplemented("get_flight_info not implemented"))
    }

    async fn poll_flight_info(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> Result<Response<PollInfo>, Status> {
        Err(Status::unimplemented("poll_flight_info not implemented"))
    }

    async fn get_schema(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> Result<Response<SchemaResult>, Status> {
        Err(Status::unimplemented("get_schema not implemented"))
    }

    async fn do_put(
        &self,
        _request: Request<Streaming<FlightData>>,
    ) -> Result<Response<Self::DoPutStream>, Status> {
        Err(Status::unimplemented("do_put not implemented"))
    }

    async fn do_action(
        &self,
        _request: Request<Action>,
    ) -> Result<Response<Self::DoActionStream>, Status> {
        Err(Status::unimplemented("do_action not implemented"))
    }

    async fn list_actions(
        &self,
        _request: Request<Empty>,
    ) -> Result<Response<Self::ListActionsStream>, Status> {
        Err(Status::unimplemented("list_actions not implemented"))
    }

    /// Credit-gated producer side of the shuffle exchange.
    ///
    /// The consumer's request stream carries *credit-grant* control messages:
    /// the ticket lives in `flight_descriptor.path[0]` of the first message and
    /// each message's `app_metadata` holds a little-endian `u32` credit count.
    /// We feed those credits into a [`Semaphore`] and acquire one permit before
    /// encoding/sending each batch, so the producer never gets more than
    /// `credits` batches ahead of the consumer. See the crate-level docs.
    async fn do_exchange(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> Result<Response<Self::DoExchangeStream>, Status> {
        let mut inbound = request.into_inner();

        // The first message names the ticket (in flight_descriptor.path) and
        // may also carry an initial credit grant in app_metadata.
        //
        // Bounded: nothing has been authenticated yet, so a peer that opens the call and sends
        // nothing would otherwise hold a server task for as long as it kept the socket open.
        let first = tokio::time::timeout(crate::fetch_idle_timeout(), inbound.next())
            .await
            .map_err(|_| Status::deadline_exceeded("do_exchange: no opening message"))?
            .ok_or_else(|| Status::invalid_argument("do_exchange: empty request stream"))?
            .map_err(|e| Status::internal(format!("do_exchange: recv error: {e}")))?;

        let ticket = first
            .flight_descriptor
            .as_ref()
            .and_then(|d| d.path.first())
            .cloned()
            .ok_or_else(|| {
                Status::invalid_argument(
                    "do_exchange: first message must carry the ticket in flight_descriptor.path",
                )
            })?;

        // Auth: when a token is configured, the consumer must present a matching
        // one in path[1]. Rejected before any data is served.
        if let Some(expected) = &self.token {
            let provided = first
                .flight_descriptor
                .as_ref()
                .and_then(|d| d.path.get(1))
                .map_or("", String::as_str);
            if !token_matches(provided, expected) {
                return Err(Status::unauthenticated("shuffle token mismatch"));
            }
        }

        // Optional shard selector in path[2] as "shard/nshards": serve only every
        // nshards-th batch starting at shard, so a consumer can pull one bucket over
        // several connections at once (one flow per shard). Absent/malformed ⇒ whole
        // bucket (0/1), keeping the un-sharded path unchanged.
        let (shard, nshards) = first
            .flight_descriptor
            .as_ref()
            .and_then(|d| d.path.get(2))
            .and_then(|s| s.split_once('/'))
            .and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)))
            .filter(|&(s, n)| n >= 1 && s < n)
            .unwrap_or((0, 1));

        // One stream may carry several buckets, named as a comma-separated list in
        // `path[0]`. A hash shuffle cuts every mapper's output into one bucket per reducer,
        // so the bucket count grows as `workers^2` while each bucket shrinks — and a stream
        // per bucket then spends its life in setup rather than in transfer (measured: at a
        // fixed 1.4 GiB, 0.36 MiB buckets move at 3,115 MiB/s against 7,176 at 23 MiB).
        // Serving a *group* of buckets on one stream is what makes the stream count a
        // constant the consumer chooses rather than a function of the cluster's width.
        // A single ticket takes exactly the path it always did.
        let names: Vec<&str> = ticket.split(',').filter(|t| !t.is_empty()).collect();
        let mut buckets: Vec<Arc<Vec<RecordBatch>>> = Vec::with_capacity(names.len());
        let mut first_gauge = None;
        let mut missing: Vec<&str> = Vec::new();
        for name in &names {
            match self.store.get_with_gauge(name).await {
                Ok(Some((batches, gauge))) => {
                    if first_gauge.is_none() {
                        first_gauge = Some(gauge);
                    }
                    buckets.push(batches);
                }
                Ok(None) => missing.push(name),
                // Registered but unreadable: the bucket is lost, and the consumer must hear
                // that rather than "unknown", which a lenient reader treats as empty.
                Err(e) => return Err(lost_bucket_status(&e)),
            }
        }
        // **All or nothing.** A group with any member missing is refused, naming the missing
        // members, rather than streamed with the members that exist. Serving the partial
        // group made the response indistinguishable from a complete one: a stream of two of
        // three required buckets decoded cleanly and the third bucket's rows were gone. The
        // consumer answers this refusal by fetching bucket by bucket, which tells it exactly
        // which source to recover.
        let gauge = match first_gauge {
            Some(gauge) if missing.is_empty() => gauge,
            _ => {
                let absent = if missing.is_empty() {
                    ticket.clone()
                } else {
                    missing.join(",")
                };
                return Err(Status::not_found(format!("unknown ticket: {absent}")));
            }
        };

        // Credits available to the producer. The consumer feeds this by sending
        // grant messages; we start it empty and add the first message's grant. A
        // missing/malformed seed decodes to 0, which would stall the producer
        // forever waiting for a grant that may never come; default to a safe
        // minimum window so the exchange always makes progress.
        let credits = Arc::new(Semaphore::new(0));
        let decoded = decode_credits(&first.app_metadata);
        // 0 means a missing/malformed seed (a well-formed window is always >= 1);
        // fall back to a safe default rather than stalling, but never override a
        // legitimate explicit window — that would break the credit bound.
        let initial = if decoded == 0 {
            crate::DEFAULT_CREDITS
        } else {
            decoded
        };
        credits.add_permits(initial as usize);

        // Pump remaining inbound grant messages into the semaphore. Lives for the
        // duration of the response stream; aborted when the stream is dropped.
        // Each post-seed grant is also a consumer *ack* (it tops up after a
        // consumed batch), so we drop the in-flight gauge per granted credit.
        let credits_for_pump = credits.clone();
        let gauge_for_pump = gauge.clone();
        let pump = tokio::spawn(async move {
            while let Some(msg) = inbound.next().await {
                match msg {
                    Ok(data) => {
                        // Clamp the top-up so outstanding permits can never exceed the
                        // window the exchange was seeded with.
                        //
                        // The crate's headline property is that the producer never buffers
                        // more than `credits` batches ahead of the consumer — and it was
                        // enforced entirely by the *consumer's* arithmetic. A consumer that
                        // over-grants (a bug in a top-up, or a peer that simply chooses to)
                        // made the producer encode and hold the whole partition, so a
                        // misbehaving reducer OOM'd a healthy mapper. Worse, tokio's
                        // `add_permits` panics past `MAX_PERMITS`, so a large enough claimed
                        // grant took the serve task down rather than merely over-buffering.
                        //
                        // Bounding it here makes the property the *producer's* invariant,
                        // which is where a memory bound belongs. Liveness is unaffected: the
                        // consumer grants only after consuming, so the clamp binds only on a
                        // grant that was already more than the window allows.
                        let claimed = decode_credits(&data.app_metadata);
                        let room =
                            initial.saturating_sub(credits_for_pump.available_permits() as u32);
                        let granted = claimed.min(room);
                        if granted > 0 {
                            gauge_for_pump.on_grant_message();
                            for _ in 0..granted {
                                gauge_for_pump.on_ack();
                            }
                            credits_for_pump.add_permits(granted as usize);
                        }
                    }
                    // Consumer hung up; stop pumping. The producer will block on
                    // the next acquire if it still needs credits, and the stream
                    // is torn down by tonic.
                    Err(_) => break,
                }
            }
        });

        let schema = buckets
            .iter()
            .flat_map(|b| b.iter())
            .next()
            .map_or_else(|| Arc::new(Schema::empty()), |b| b.schema());
        // One Flight stream carries one Arrow IPC schema, so a group whose buckets disagree
        // cannot be served on it. The consumer only ever groups buckets of the same shuffle
        // stage, which share a schema by construction, so a mismatch is a routing bug — and
        // it must fail loudly rather than silently reinterpret one bucket under another's
        // schema, which is a wrong answer rather than an error.
        //
        // Pointer-first: every batch of a bucket shares one `SchemaRef`, and so does every
        // bucket of a shuffle stage, so the `Arc` comparison answers this for all of them
        // and the deep comparison runs only when it genuinely cannot. The check is on the
        // per-fetch path over every batch in the group, which is where a deep field-by-field
        // equality per batch would be a real cost rather than a rounding error.
        if let Some(bad) = buckets.iter().flat_map(|b| b.iter()).find(|b| {
            let other = b.schema_ref();
            !Arc::ptr_eq(other, &schema) && other.as_ref() != schema.as_ref()
        }) {
            return Err(Status::invalid_argument(format!(
                "do_exchange: grouped tickets disagree on schema: {} vs {}",
                schema,
                bad.schema()
            )));
        }
        // Serve only this shard's interleaved slice (whole group when nshards == 1).
        //
        // Zero-row batches are dropped: the Flight encoder emits no data message for one, so
        // a bucket made only of them would stream nothing while the consumer waits for a
        // batch that never comes — it blocks for the whole fetch idle timeout and then
        // reports this (perfectly healthy) worker as an unreachable peer. An empty bucket
        // must resolve to "no rows" immediately, which an empty `batch_vec` does: the gated
        // stream simply ends. Publishers avoid empty buckets too, but the server must not
        // depend on their doing so.
        let batch_vec: Vec<_> = if nshards == 1 {
            buckets
                .iter()
                .flat_map(|b| b.iter())
                .filter(|b| b.num_rows() > 0)
                .cloned()
                .collect()
        } else {
            buckets
                .iter()
                .flat_map(|b| b.iter())
                .skip(shard)
                .step_by(nshards)
                .filter(|b| b.num_rows() > 0)
                .cloned()
                .collect()
        };

        let gated = credit_gated(batch_vec, credits, gauge, pump, crate::fetch_idle_timeout());

        // Compress each batch's Arrow buffers on the wire (the consumer auto-decompresses
        // from the codec in the IPC metadata). A cross-node fetch is NIC-bound, so sending
        // fewer bytes is what lifts effective throughput past line rate for the compressible
        // data a real shuffle carries. Falls back to no compression if the codec can't be
        // applied (keeps the transfer correct).
        let mut opts = arrow::ipc::writer::IpcWriteOptions::default();
        if let Some(codec) = crate::compression() {
            if let Ok(compressed) = opts.clone().try_with_compression(Some(codec)) {
                opts = compressed;
            }
        }
        let stream = FlightDataEncoderBuilder::new()
            .with_options(opts)
            .with_schema(schema)
            .build(gated)
            .map_err(|e| match e {
                // A status the source chose -- the credit wait's deadline -- reaches the
                // consumer as itself rather than as an opaque encode failure.
                FlightError::Tonic(status) => *status,
                e => Status::internal(format!("flight encode error: {e}")),
            });

        Ok(Response::new(stream.boxed()))
    }
}

/// The credit-gated source a `DoExchange` serves: one credit is awaited per batch before
/// it flows into the Flight encoder. Acquiring *before* yielding is what bounds the
/// producer to `credits` batches in flight.
///
/// **The wait is bounded by `wait`** (the fetch idle timeout). A consumer whose host dies
/// after acking everything it received leaves no unacked bytes and need not send a RST,
/// so nothing on the connection ever fails: an unbounded `acquire` then parked this task at
/// zero credits for the life of the worker, pinning `batches` -- cloned bucket data, possibly
/// re-read from spill -- and the pump task with it, once per lost peer on a long-lived
/// fleet. The consumer applies the same bound between batches from its side, so a live
/// consumer that has not granted within it has already given up on this stream. On expiry
/// the stream ends with `DeadlineExceeded` and the pump is aborted.
fn credit_gated(
    batches: Vec<RecordBatch>,
    credits: Arc<Semaphore>,
    gauge: Arc<InflightGauge>,
    pump: tokio::task::JoinHandle<()>,
    wait: Duration,
) -> impl Stream<Item = Result<RecordBatch, FlightError>> {
    async_stream::stream! {
        for batch in batches {
            match tokio::time::timeout(wait, credits.acquire()).await {
                Ok(Ok(permit)) => permit.forget(),
                // Semaphore closed (shouldn't happen) -> stop the stream.
                Ok(Err(_)) => break,
                Err(_) => {
                    pump.abort();
                    yield Err(FlightError::Tonic(Box::new(Status::deadline_exceeded(format!(
                        "do_exchange: no credit granted within {wait:?}; the consumer is gone"
                    )))));
                    break;
                }
            }
            // Account this batch as in-flight the instant we hand it to the encoder; the
            // matching on_ack() fires when the consumer's top-up grant arrives. The gauge's
            // high-water mark therefore bounds how far ahead of the consumer the producer ran.
            gauge.on_send();
            yield Ok(batch);
        }
    }
}

/// Decode a little-endian `u32` credit grant from a control message's
/// `app_metadata`. Anything shorter than 4 bytes is treated as zero credits.
pub(crate) fn decode_credits(meta: &[u8]) -> u32 {
    if meta.len() >= 4 {
        u32::from_le_bytes([meta[0], meta[1], meta[2], meta[3]])
    } else {
        0
    }
}

/// Encode a `u32` credit grant as little-endian bytes for `app_metadata`.
pub(crate) fn encode_credits(n: u32) -> Vec<u8> {
    n.to_le_bytes().to_vec()
}

/// The status for a bucket the store registered but can no longer read back.
///
/// `DataLoss`, not `NotFound`: the ticket *was* published, so "unknown" would be false, and
/// a lenient consumer would read it as an empty bucket. The consumer classifies `DataLoss`
/// as retryable, so the reducer tries a replica and then recomputes the mapper.
fn lost_bucket_status(err: &crate::store::SpillReadError) -> Status {
    Status::data_loss(err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int64Array;
    use arrow::datatypes::{DataType, Field};

    fn batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1_i64]))]).unwrap()
    }

    /// A consumer that stops granting -- its host died after acking what it had -- must not
    /// park the producer at zero credits forever. The stream sends what the window allows,
    /// then ends with `DeadlineExceeded` once the wait passes, and the pump is torn down
    /// rather than left reading a connection nothing will ever write to.
    #[tokio::test]
    async fn a_credit_wait_with_no_grant_ends_at_the_deadline() {
        let credits = Arc::new(Semaphore::new(1));
        let gauge = Arc::new(InflightGauge::default());
        let pump = tokio::spawn(futures::future::pending::<()>());
        let pump_probe = pump.abort_handle();
        let gated = credit_gated(
            vec![batch(), batch(), batch()],
            credits,
            gauge.clone(),
            pump,
            Duration::from_millis(50),
        );
        let out: Vec<_> = tokio::time::timeout(Duration::from_secs(10), gated.collect())
            .await
            .expect("the producer hung at zero credits");

        assert_eq!(out.len(), 2, "one granted batch, then the deadline");
        assert!(out[0].is_ok());
        match &out[1] {
            Err(FlightError::Tonic(status)) => {
                assert_eq!(status.code(), tonic::Code::DeadlineExceeded);
            }
            other => panic!("expected DeadlineExceeded, got {other:?}"),
        }
        assert_eq!(gauge.max(), 1, "sent past the window");
        for _ in 0..100 {
            if pump_probe.is_finished() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            pump_probe.is_finished(),
            "the credit pump outlived the stream"
        );
    }

    /// With credits granted the bound never binds: every batch streams and the pump is left
    /// alone, so a healthy exchange is unchanged.
    #[tokio::test]
    async fn granted_credits_stream_every_batch() {
        let credits = Arc::new(Semaphore::new(3));
        let gauge = Arc::new(InflightGauge::default());
        let pump = tokio::spawn(futures::future::pending::<()>());
        let pump_probe = pump.abort_handle();
        let gated = credit_gated(
            vec![batch(), batch(), batch()],
            credits,
            gauge.clone(),
            pump,
            Duration::from_millis(50),
        );
        let out: Vec<_> = gated.collect().await;
        assert_eq!(out.len(), 3);
        assert!(out.iter().all(Result::is_ok));
        assert!(!pump_probe.is_finished());
        pump_probe.abort();
    }
}
