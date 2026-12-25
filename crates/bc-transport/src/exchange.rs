//! The node-level [`ShuffleExchange`]: the ergonomic API the distributed layer
//! calls to publish and fetch shuffle partitions between nodes with
//! credit-bounded streaming.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use arrow::array::RecordBatch;
use arrow_flight::{FlightData, FlightDescriptor};
use futures::stream::{StreamExt, TryStreamExt};

use crate::handler::encode_credits;
use crate::store::PartitionStore;
use crate::ticket::ShuffleTicket;
use crate::{
    FlightClient, FlightServer, ServerHandle, TransportError, TransportResult, DEFAULT_CREDITS,
};

/// How a failed fetch should be handled by the recovery layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchFault {
    /// A transient fault — a dropped connection, an idle/hung peer, a server that's
    /// unavailable or cancelled. The partition can be recomputed and re-fetched, so
    /// the caller should retry rather than fail the query.
    Retryable,
    /// A definite, non-transient failure (a decode error, a protocol violation, an
    /// auth rejection). Retrying will not help — surface it.
    Fatal,
}

/// Classify a transport error so the recovery layer retries only what a retry can
/// fix. A dead/idle peer or an unavailable server is `Retryable` (recompute +
/// re-fetch); everything else is `Fatal`.
#[must_use]
pub fn classify(err: &TransportError) -> FetchFault {
    match err {
        TransportError::Transport(_)
        | TransportError::Unreachable(_)
        | TransportError::IdleTimeout(_)
        | TransportError::MissingTicket(_) => FetchFault::Retryable,
        TransportError::Status(s) if is_retryable_status(s) => FetchFault::Retryable,
        TransportError::Flight(arrow_flight::error::FlightError::Tonic(s))
            if is_retryable_status(s) =>
        {
            FetchFault::Retryable
        }
        _ => FetchFault::Fatal,
    }
}

/// Whether a gRPC status means "the peer/connection is transiently gone".
fn is_retryable_status(s: &tonic::Status) -> bool {
    is_retryable_code(s.code())
        // A broken HTTP/2 connection to a dead/killed peer does not always surface as
        // `Unavailable`: tonic frequently reports it as `Unknown` carrying a
        // "transport error" message. That is exactly the worker-loss case the recovery
        // loop must retry (recompute + re-fetch), not a fatal protocol error.
        || (s.code() == tonic::Code::Unknown && s.message().contains("transport error"))
        // A peer that dies *mid-stream* arrives as `Unknown` with an HTTP/2 message ("h2
        // protocol error: error reading a body from connection") whose source chain ends in
        // an I/O connection loss. Measured on a 3-node cluster, where a killed worker's
        // reducers failed with a FatalShuffleError and recovery never ran; on one host the
        // kill usually lands before the connection, which is why no local test saw it.
        // Keyed on the I/O kind in the source chain, not on message text, so a genuine
        // protocol or decode error -- which carries no such source -- stays fatal.
        || (s.code() == tonic::Code::Unknown && lost_connection(s))
}

/// Whether `err`'s source chain contains an I/O error meaning the peer's connection is gone.
fn lost_connection(err: &(dyn std::error::Error + 'static)) -> bool {
    use std::io::ErrorKind;
    let mut next = Some(err);
    while let Some(e) = next {
        let io = e
            .downcast_ref::<std::io::Error>()
            .or_else(|| e.downcast_ref::<h2::Error>().and_then(h2::Error::get_io));
        if let Some(io) = io {
            // `TimedOut` and the two unreachable kinds are how a host that vanished without a
            // reset reads: the kernel gives up retransmitting (ETIMEDOUT), or a router
            // answers for it (EHOSTUNREACH, ENETUNREACH). A terminated spot node is that
            // case, so leaving them out failed the query on the loss recovery exists for.
            if matches!(
                io.kind(),
                ErrorKind::ConnectionReset
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::ConnectionRefused
                    | ErrorKind::NotConnected
                    | ErrorKind::BrokenPipe
                    | ErrorKind::UnexpectedEof
                    | ErrorKind::TimedOut
                    | ErrorKind::HostUnreachable
                    | ErrorKind::NetworkUnreachable
            ) {
                return true;
            }
        }
        next = e.source();
    }
    false
}

/// gRPC status codes that mean "the peer/connection is transiently gone", or that the
/// bucket on it is lost and must come from a replica or a recompute.
///
/// `DataLoss` is what the server answers when a bucket it registered can no longer be read
/// back (its spill file was truncated, deleted or became unreadable). The peer is healthy
/// but the bucket is gone, which is exactly what the recovery loop exists for. Treating it
/// as fatal would fail a query a recompute can finish. Treating it as `NotFound` would
/// return the query short.
///
/// `DeadlineExceeded` is the producer giving up on a consumer that granted nothing for the
/// idle timeout. A consumer that hears it was paused (a frozen VM, a starved runtime), not
/// wrong, and the bucket is still registered, so asking again succeeds.
fn is_retryable_code(code: tonic::Code) -> bool {
    matches!(
        code,
        tonic::Code::Unavailable
            | tonic::Code::Aborted
            | tonic::Code::Cancelled
            | tonic::Code::DataLoss
            | tonic::Code::DeadlineExceeded
    )
}

/// Node-level handle for the shuffle exchange: the ergonomic API the
/// distributed layer calls to move shuffle partitions between nodes.
///
/// One [`ShuffleExchange`] per worker process. Mappers [`publish`] their output
/// partitions on the local server; reducers [`fetch`] remote partitions from
/// every upstream node with credit-bounded streaming. See the crate-level docs
/// for the full picture.
///
/// [`publish`]: ShuffleExchange::publish
/// [`fetch`]: ShuffleExchange::fetch
pub struct ShuffleExchange {
    store: Arc<PartitionStore>,
    addr: SocketAddr,
    advertised: String,
    _handle: ServerHandle,
}

/// `host:port` as a dialable URI authority, bracketing an IPv6 literal.
///
/// `SocketAddr`'s own `Display` does this; a *host* string does not, and the advertised
/// address is built from one. Without the brackets an IPv6-only cluster advertises
/// `fd00::1:50051`, which is not an authority at all — the last group is indistinguishable
/// from the port — so every cross-node fetch fails at URI parsing rather than at connect,
/// on the deployments (IPv6-only Kubernetes, several on-prem fabrics) that have no IPv4
/// address to fall back to.
///
/// Recognized by the presence of a colon, which no IPv4 address or DNS name contains, and
/// skipped when the caller already bracketed.
pub(crate) fn advertised_authority(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

impl ShuffleExchange {
    /// Start a shuffle exchange on an ephemeral loopback port and begin serving.
    ///
    /// Single-host / test path: binds `127.0.0.1:0` and advertises that loopback
    /// address. For a cross-node cluster use [`Self::bind_advertised`] so reducers
    /// on other hosts get a routable address rather than this node's loopback.
    pub async fn bind_ephemeral() -> TransportResult<Self> {
        Self::bind("127.0.0.1:0").await
    }

    /// Start a shuffle exchange bound to `bind`, advertising the bound address.
    pub async fn bind(bind: &str) -> TransportResult<Self> {
        Self::bind_advertised(bind, None).await
    }

    /// Start a shuffle exchange bound to `bind`, advertising `advertise_host`.
    ///
    /// Cluster path: bind to all interfaces (`0.0.0.0:0`) so peers on other nodes
    /// can connect, but advertise `{advertise_host}:{bound_port}` — the node's
    /// **routable** address (the Ray node IP) — since the bound address is either
    /// loopback (unreachable cross-node) or `0.0.0.0` (not dialable). With
    /// `advertise_host = None` the bound address is advertised verbatim (the
    /// single-host case).
    pub async fn bind_advertised(
        bind: &str,
        advertise_host: Option<&str>,
    ) -> TransportResult<Self> {
        Self::bind_secured(bind, advertise_host, None).await
    }

    /// Like [`Self::bind_advertised`] but requires `token` for incoming fetches.
    pub async fn bind_secured(
        bind: &str,
        advertise_host: Option<&str>,
        token: Option<String>,
    ) -> TransportResult<Self> {
        Self::bind_tls(bind, advertise_host, token, None).await
    }

    /// The full secured bind: a shuffle `token` (application-level auth) plus `tls`
    /// (transport encryption, and mutual authentication when it carries a client CA).
    ///
    /// The two layers are independent and complementary: TLS proves *who the peer is*
    /// and hides the bytes on the wire, while the token authorizes *this shuffle* — a
    /// leaked cert cannot read another cluster's partitions, and a shared token cannot be
    /// sniffed off an encrypted link. A cross-untrusted-network deployment wants both.
    pub async fn bind_tls(
        bind: &str,
        advertise_host: Option<&str>,
        token: Option<String>,
        tls: Option<crate::TlsServerConfig>,
    ) -> TransportResult<Self> {
        // A fresh worker is the only thing that reliably runs after a dead one. Shm
        // buckets live in tmpfs (RAM) and are freed at teardown — which a SIGKILL, an OOM
        // kill, or a spot reclamation never reaches — and each restart advertises a fresh
        // ephemeral port, so the dead directories accumulate instead of being reused.
        // Sweeping the ones whose owning pid is gone is what keeps that from being an
        // unbounded RAM leak on a churning node.
        crate::shared::reap_stale_shm();

        let store = Arc::new(PartitionStore::default());
        // Reuse FlightServer's binding logic but keep our own handle on the
        // store so publish() can register after the server is running.
        let server = FlightServer::with_store_token_tls(store.clone(), token, tls);
        let (addr, handle) = server.serve_on(bind).await?;
        let advertised = match advertise_host {
            Some(host) if !host.is_empty() => advertised_authority(host, addr.port()),
            _ => addr.to_string(),
        };
        Ok(Self {
            store,
            addr,
            advertised,
            _handle: handle,
        })
    }

    /// The local socket address this node's exchange is bound to.
    #[must_use]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// The address reducers should dial to reach this exchange.
    ///
    /// Equals [`Self::addr`] in the single-host case; on a cluster it is the
    /// routable `{node_ip}:{port}` set via [`Self::bind_advertised`].
    #[must_use]
    pub fn advertised_addr(&self) -> &str {
        &self.advertised
    }

    /// Publish (expose) a shuffle output partition under `ticket`.
    ///
    /// Mappers call this once per output partition. The batches are served to
    /// any reducer that [`fetch`]es the ticket. Re-publishing the same ticket
    /// replaces the previous batches.
    ///
    /// Fails with [`TransportError::StoreFull`] when a byte cap is configured, the store is
    /// over it, and the bucket cannot be spilled to disk: the bucket is then not published.
    ///
    /// [`fetch`]: ShuffleExchange::fetch
    pub async fn publish(
        &self,
        ticket: &ShuffleTicket,
        batches: Vec<RecordBatch>,
    ) -> TransportResult<()> {
        self.store
            .register(ticket.to_string(), batches)
            .await
            .map_err(|e| TransportError::StoreFull(e.to_string()))
    }

    /// Read a partition this exchange itself published, without any network hop.
    ///
    /// When a reducer's bucket was produced by a mapper in the *same* process, the
    /// data already sits in this exchange's store; returning it directly avoids
    /// serializing it through a loopback Flight stream. This is the `DIRECT_MEMORY`
    /// transfer mode — the cheapest way to "move" a co-located partition, and the
    /// concrete win over routing every partition through an object store. `None`
    /// if nothing was published under `ticket` here. RecordBatch clones are shallow
    /// (Arc buffer bumps), so this does not copy the underlying data.
    ///
    /// Zero-row batches are dropped so the result is identical to what a network
    /// `fetch` of the same ticket returns: the credit-gated `do_exchange` producer
    /// filters empty batches (the Flight encoder emits no message for one), so if
    /// `local_partition` did *not*, a co-located source would hand the reducer stray
    /// zero-row batches a remote source never would — a divergence between the
    /// DIRECT_MEMORY and network transfer modes for the same published partition.
    ///
    /// `Err` when the ticket was published and spilled but its file can no longer be read:
    /// a `DataLoss` status, the same answer a remote consumer gets, so the co-located path
    /// cannot read a lost bucket as an absent or empty one either.
    pub async fn local_partition(
        &self,
        ticket: &ShuffleTicket,
    ) -> TransportResult<Option<Vec<RecordBatch>>> {
        let found = self.store.get(&ticket.to_string()).await.map_err(|e| {
            TransportError::Status(Box::new(tonic::Status::data_loss(e.to_string())))
        })?;
        Ok(found.map(|b| b.iter().filter(|rb| rb.num_rows() > 0).cloned().collect()))
    }

    /// High-water mark of how many batches the producer had in flight (sent but
    /// not yet acked by the consumer) for `ticket`, or `None` if the ticket was
    /// never published. Used to verify the credit bound; also useful telemetry.
    pub async fn max_inflight(&self, ticket: &ShuffleTicket) -> Option<i64> {
        self.store.gauge(&ticket.to_string()).await.map(|g| g.max())
    }

    /// Total credit-grant control messages the consumer sent for `ticket`, or `None`
    /// if never published. With low-watermark batched refill this is ~`2N/window`
    /// rather than one-per-batch — the control-message traffic the batching cuts.
    pub async fn grant_messages(&self, ticket: &ShuffleTicket) -> Option<i64> {
        self.store
            .gauge(&ticket.to_string())
            .await
            .map(|g| g.grant_messages())
    }

    /// Evict one published partition (its reducers have fetched it), freeing it.
    pub async fn release(&self, ticket: &ShuffleTicket) {
        self.store.remove(&ticket.to_string()).await;
    }

    /// Evict every partition for plan `plan_id` — call at plan teardown so a
    /// reused worker doesn't accumulate finished plans' shuffle outputs.
    pub async fn clear_plan(&self, plan_id: u64) {
        self.store.remove_prefix(&format!("{plan_id}/")).await;
    }

    /// Evict every partition of one ticket stage of `plan_id`.
    ///
    /// For a shuffle whose reduce has finished: its map output is dead, but the query goes on
    /// and would otherwise hold it until [`clear_plan`](Self::clear_plan). A gather that asks
    /// for an evicted bucket is refused, never answered with an empty one.
    pub async fn clear_stage(&self, plan_id: u64, stage: u64) {
        self.store
            .remove_prefix(&format!("{plan_id}/{stage}/"))
            .await;
    }

    /// Evict every published partition on this exchange.
    pub async fn clear(&self) {
        self.store.clear().await;
    }

    /// Number of partitions currently retained (telemetry / leak tests).
    pub async fn partition_count(&self) -> usize {
        self.store.len().await
    }

    /// Bytes this worker's published partitions currently hold in memory.
    ///
    /// The shuffle's resident footprint. It is anonymous memory the kernel cannot reclaim
    /// and that no reservation accounts for, so before this the only way the control plane
    /// could see it was by inferring it from process RSS — which cannot attribute it to the
    /// shuffle, and so cannot tell an operator whether the answer is "publish less" or
    /// "hold less state". Synchronous and lock-free: it is meant to be polled.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.store.retained_bytes()
    }

    /// Yield at least `target` bytes of published shuffle output to disk, returning what
    /// was actually freed.
    ///
    /// The hook a memory pool calls when a reservation it cannot grant would otherwise
    /// fail. Published buckets are the right thing to ask for first: they are finished work
    /// waiting to be collected, so spilling one costs a re-read and blocks nobody.
    ///
    /// Non-blocking. Returns `0` if the store is busy or has nothing resident, which the
    /// caller must treat as "not right now" rather than as an error — the alternative,
    /// blocking on the store's lock from an arbitrary thread, can deadlock the runtime
    /// serving the fetches that would drain it.
    #[must_use]
    pub fn try_spill_at_least(&self, target: usize) -> usize {
        self.store.try_spill_at_least(target)
    }

    /// Fetch a remote partition from `(addr, ticket)` with a credit-bounded
    /// stream using the default window ([`DEFAULT_CREDITS`]).
    ///
    /// See [`Self::fetch_with_credits`] for the flow-control details.
    pub async fn fetch(
        &self,
        addr: &str,
        ticket: &ShuffleTicket,
    ) -> TransportResult<Vec<RecordBatch>> {
        Self::fetch_with_credits(addr, ticket, DEFAULT_CREDITS).await
    }

    /// As [`Self::fetch_with_credits`], presenting `token` to an auth-gated peer.
    pub async fn fetch_secured(
        addr: &str,
        ticket: &ShuffleTicket,
        credits: u32,
        token: Option<&str>,
    ) -> TransportResult<Vec<RecordBatch>> {
        let mut client = FlightClient::connect(addr).await?;
        // The un-pooled path connects fresh per fetch, so its duration is dominated by the
        // handshake rather than by the flow. It feeds no counters, and the starvation clock
        // goes with them.
        Ok(credit_exchange(&mut client, ticket, credits, token)
            .await?
            .batches)
    }

    /// Fetch a remote partition from `(addr, ticket)` over a credit-gated
    /// `DoExchange`, keeping at most `credits` `RecordBatch`es in flight.
    ///
    /// The consumer seeds `credits` and tops up by one for each batch it
    /// consumes, so the producer never buffers more than `credits` batches
    /// ahead. `credits` is clamped to at least 1. The returned batches are
    /// byte-for-byte equivalent (schema + values) to what the producer
    /// published.
    pub async fn fetch_with_credits(
        addr: &str,
        ticket: &ShuffleTicket,
        credits: u32,
    ) -> TransportResult<Vec<RecordBatch>> {
        let mut client = FlightClient::connect(addr).await?;
        Ok(credit_exchange(&mut client, ticket, credits, None)
            .await?
            .batches)
    }
}

/// Whether a transport error is a Flight `NotFound` — i.e. the ticket is not registered on
/// the peer. The low-level exchange turns it into [`TransportError::MissingTicket`], and
/// only a caller that has *chosen* lenient semantics ([`absent_as_empty`]) reads it as an
/// empty partition.
fn is_ticket_not_found(err: &TransportError) -> bool {
    let code = match err {
        TransportError::Status(s) => Some(s.code()),
        TransportError::Flight(arrow_flight::error::FlightError::Tonic(s)) => Some(s.code()),
        _ => None,
    };
    code == Some(tonic::Code::NotFound)
}

/// The server's message on a `NotFound`, which names the missing ticket(s).
fn not_found_detail(err: &TransportError) -> Option<String> {
    match err {
        TransportError::Status(s) => Some(s.message().to_string()),
        TransportError::Flight(arrow_flight::error::FlightError::Tonic(s)) => {
            Some(s.message().to_string())
        }
        _ => None,
    }
}

/// What one stream delivered, and how long its consumer waited for it.
#[derive(Debug, Default)]
pub(crate) struct Delivery {
    pub(crate) batches: Vec<RecordBatch>,
    pub(crate) timing: FetchTiming,
}

/// The clocks one stream feeds to [`crate::peers`].
#[derive(Debug, Default, Clone, Copy)]
pub struct FetchTiming {
    /// Time blocked awaiting a batch *after the first*: the part a wider window can remove.
    pub starved: Duration,
    /// Time from issuing the request to the first batch: a round trip plus the producer's
    /// first encode, which no window shortens.
    pub first_response: Duration,
    /// Decoded bytes of that first batch, which arrived during `first_response` and so are
    /// not part of what the rest of the stream delivered.
    pub first_bytes: u64,
}

/// Run the credit-gated `DoExchange` over an already-connected client.
///
/// The consumer seeds `credits` and tops up by one per consumed batch, so the
/// producer never buffers more than `credits` `RecordBatch`es ahead. Factored out
/// so both the connect-fresh [`ShuffleExchange::fetch_with_credits`] and the
/// channel-pooling [`ClientPool`] share one implementation.
///
/// Lenient: an unpublished ticket resolves to an empty partition (see [`absent_as_empty`]).
/// This is the single-ticket fetch a caller uses when it cannot know whether the producer
/// published at all, such as a streaming relay polling a morsel.
pub(crate) async fn credit_exchange(
    client: &mut FlightClient,
    ticket: &ShuffleTicket,
    credits: u32,
    token: Option<&str>,
) -> TransportResult<Delivery> {
    absent_as_empty(credit_exchange_shard(client, ticket, credits, token, 0, 1).await)
}

/// Read [`TransportError::MissingTicket`] as an empty partition, passing everything else.
///
/// The one place the lenient interpretation lives, so a caller opts into it by name. A
/// consumer that knows the bucket was published -- every shuffle mapper publishes every
/// bucket, empty ones included -- must not call this: for it an absent ticket is lost data,
/// and reading it as empty is a short result.
pub(crate) fn absent_as_empty(out: TransportResult<Delivery>) -> TransportResult<Delivery> {
    match out {
        // An unpublished ticket measures nothing: reporting its round trip as starvation
        // would tell the controller to widen a window that carried no rows.
        Err(TransportError::MissingTicket(_)) => Ok(Delivery::default()),
        other => other,
    }
}

/// As [`credit_exchange`], but fetches only the `shard`-th of `nshards` interleaved
/// slices of the ticket's batches (batch index `i` where `i % nshards == shard`).
/// `nshards == 1` fetches the whole bucket and is byte-identical to the un-sharded
/// path. Used by [`ClientPool::fetch_secured_striped`] to pull one large bucket over
/// several TCP connections at once (one flow per shard), lifting a single-peer transfer
/// past the per-flow NIC cap. The union of all shards is the whole bucket; order within
/// the bucket is not preserved (the reducer re-orders/combines downstream, exactly as it
/// already must across sources).
///
/// Returns the batches alongside the time the consumer spent **blocked awaiting the next
/// batch** — the credit window's own feedback signal. See [`crate::peers`] for why a
/// throughput counter alone cannot tell a controller whether a wider window would help.
pub(crate) async fn credit_exchange_shard(
    client: &mut FlightClient,
    ticket: &ShuffleTicket,
    credits: u32,
    token: Option<&str>,
    shard: u32,
    nshards: u32,
) -> TransportResult<Delivery> {
    credit_exchange_group_shard(client, &ticket.to_string(), credits, token, shard, nshards).await
}

/// The separator joining several tickets into one stream's name on the wire.
///
/// A [`ShuffleTicket`] renders as digits and `/`, so a comma cannot occur inside one and
/// splitting the name again on the server is unambiguous.
pub(crate) const TICKET_SEP: &str = ",";

/// Render a group of tickets as the one stream name the server splits again.
///
/// A single-ticket group renders as that ticket alone, so an un-grouped fetch is
/// wire-identical to what it always was.
#[must_use]
pub fn group_name(tickets: &[ShuffleTicket]) -> String {
    tickets
        .iter()
        .map(ShuffleTicket::to_string)
        .collect::<Vec<_>>()
        .join(TICKET_SEP)
}

/// As [`credit_exchange_shard`], but `name` may be a [`group_name`] naming several buckets
/// served over the one stream.
///
/// A hash shuffle cuts each mapper's output into one bucket per reducer, so the bucket count
/// grows as `workers^2` while every bucket shrinks. One stream per bucket then pays a stream
/// setup — a round trip before the first byte, and a fresh encode pipeline that never fills —
/// for a transfer too small to amortize it, and that cost grows with the cluster. Grouping
/// decouples the two: the consumer chooses how many streams to run and packs the buckets into
/// them, so the stream count is a constant rather than a function of the cluster's width.
pub(crate) async fn credit_exchange_group_shard(
    client: &mut FlightClient,
    name: &str,
    credits: u32,
    token: Option<&str>,
    shard: u32,
    nshards: u32,
) -> TransportResult<Delivery> {
    match credit_exchange_inner(client, name, credits, token, shard, nshards).await {
        // Typed rather than resolved here: whether an absent bucket is "empty" or "lost" is
        // the caller's knowledge, not the wire's. The server names every missing ticket of a
        // group in its message, which is carried through.
        Err(ref e) if is_ticket_not_found(e) => Err(TransportError::MissingTicket(
            not_found_detail(e).unwrap_or_else(|| name.to_string()),
        )),
        other => other,
    }
}

async fn credit_exchange_inner(
    client: &mut FlightClient,
    name: &str,
    credits: u32,
    token: Option<&str>,
    shard: u32,
    nshards: u32,
) -> TransportResult<Delivery> {
    let credits = credits.max(1);
    let ticket_str = name.to_string();

    // A channel carries credit-grant control messages from the consumer loop below
    // into the outbound request stream. Bound it generously; grants are tiny and
    // the producer's appetite is bounded by `credits` anyway.
    let (grant_tx, grant_rx) = tokio::sync::mpsc::channel::<FlightData>(64);

    // First message: name the ticket (path[0]) + the auth token (path[1], empty when
    // unused) and seed the initial credit window. path[2] carries the shard selector
    // `shard/nshards` only when sharding (>1), so an un-sharded fetch is wire-identical.
    let mut path = vec![ticket_str.clone(), token.unwrap_or("").to_string()];
    if nshards > 1 {
        path.push(format!("{shard}/{nshards}"));
    }
    let first = FlightData {
        flight_descriptor: Some(FlightDescriptor {
            r#type: arrow_flight::flight_descriptor::DescriptorType::Path as i32,
            path,
            ..Default::default()
        }),
        app_metadata: encode_credits(credits).into(),
        ..Default::default()
    };
    grant_tx
        .send(first)
        .await
        .map_err(|e| TransportError::Io(format!("send initial grant: {e}")))?;

    // Outbound request stream the producer reads its grants from.
    let request_stream = tokio_stream::wrappers::ReceiverStream::new(grant_rx)
        .map(Ok::<_, arrow_flight::error::FlightError>);

    // Bounded like the waits between batches. The response headers only arrive once the
    // producer has looked the ticket up, so a peer that accepts the connection and then hangs
    // would otherwise block the reducer here, before the loop's own timeout ever starts.
    let idle = crate::fetch_idle_timeout();
    let started = std::time::Instant::now();
    let response = tokio::time::timeout(idle, client.do_exchange(request_stream))
        .await
        .map_err(|_| TransportError::IdleTimeout(idle))??;
    drain_credited(response, grant_tx, credits, started).await
}

/// Read `response` to its end, granting credits back as batches are consumed.
///
/// Separate from the request so the loop's fault handling can be tested against a stream that
/// fails on cue, which a real connection cannot be made to do reliably.
async fn drain_credited<S>(
    mut response: S,
    grant_tx: tokio::sync::mpsc::Sender<FlightData>,
    credits: u32,
    started: std::time::Instant,
) -> TransportResult<Delivery>
where
    S: futures::Stream<Item = Result<RecordBatch, arrow_flight::error::FlightError>> + Unpin,
{
    // Consume the producer's data stream, replenishing credits in *low-watermark
    // batches* rather than one grant per batch. A grant is a control message on the
    // exchange stream (an mpsc send + a wire frame + a producer-side wakeup and
    // semaphore top-up); at one per batch it is a fixed per-batch tax that caps a
    // large shuffle's throughput and burns CPU on both peers. Instead we accumulate
    // consumed slots and send a single grant once `refill_at` (~half the window) have
    // freed, cutting control-message traffic by ~`refill_at`x (exactly HTTP/2's
    // window-update strategy).
    //
    // This never loosens the credit bound: total credits granted only ever *lag*
    // consumption (a grant is deferred, never anticipated), so the producer's
    // in-flight high-water mark stays <= the initial window — batching can only make
    // the effective window tighter, never wider. Liveness holds because we refill
    // after every batch the moment the accumulator crosses the low watermark, and the
    // watermark is <= half the window, so a blocked producer is always released by the
    // slots the consumer is still draining (see the crate's flow-control tests).
    let refill_at = (credits / 2).max(1);
    let mut pending: u32 = 0;
    let mut granting = true;
    let mut out = Delivery::default();
    // `starved` is how long this consumer sat waiting for the producer between batches. It is
    // handed back so the credit controller can ask the only question that decides a window's
    // width: was the wire ever the thing we were waiting on? Near zero means the producer
    // stayed ahead and more credits buy buffering rather than throughput. A large share means
    // the window is below the channel's bandwidth-delay product.
    //
    // The wait for the *first* batch is kept apart. It is a full round trip whatever the
    // window is, and counting it made every one-batch bucket look wholly starved, which grew
    // the window on exactly the shuffles it could not help.
    let mut seen_first = false;
    loop {
        // Idle timeout: a hung/dead peer must not block the reducer forever.
        // The bound is between batches, not on the whole transfer, so a large but
        // healthy partition is never cut off mid-stream. Configurable per process
        // (Carbonite); a timeout is a *retryable* fault (recompute + re-fetch).
        let idle = crate::fetch_idle_timeout();
        let waiting = std::time::Instant::now();
        let next = tokio::time::timeout(idle, response.try_next()).await;
        // Charged whether or not a batch arrives, but *not* on the timeout path: a dead peer's
        // full idle budget is a fault, and folding it in would report the channel as starved
        // for a minute and grow every window in the shuffle in response to a crash.
        let batch = match next {
            Ok(res) => {
                let waited = waiting.elapsed();
                let res = res?;
                if seen_first {
                    out.timing.starved += waited;
                } else {
                    seen_first = true;
                    out.timing.first_response = started.elapsed();
                    out.timing.first_bytes = res.as_ref().map_or(0, bc_arrow::batch_slice_bytes);
                }
                res
            }
            Err(_) => return Err(TransportError::IdleTimeout(idle)),
        };
        let Some(batch) = batch else { break };
        out.batches.push(batch);
        // A slot freed. Grant back in bulk once we've drained the low watermark. Use
        // `send().await` rather than `try_send` so a momentarily-full control
        // channel never *drops* a grant — a dropped grant would stall the credit-gated
        // producer.
        //
        // **A closed channel ends the granting, never the reading.** It closes when the
        // request half of the call is gone, which happens when the producer has finished --
        // and also when the connection to it has died with batches still buffered here. This
        // once stopped reading in both cases and returned what it had as the whole bucket, so
        // a mapper lost mid-stream became a successful reduce with fewer rows. Only the
        // response stream knows which case it is: it ends cleanly, or it yields the error.
        pending += 1;
        if granting && pending >= refill_at {
            let grant = FlightData {
                app_metadata: encode_credits(pending).into(),
                ..Default::default()
            };
            granting = grant_tx.send(grant).await.is_ok();
            pending = 0;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_row_batch() -> RecordBatch {
        use arrow::array::Int64Array;
        use arrow::datatypes::{DataType, Field, Schema};
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1_i64]))]).unwrap()
    }

    /// A producer lost with batches still buffered here must surface as a fault.
    ///
    /// The state a killed mapper leaves: the request half is gone (the grant channel is
    /// closed) while the response still holds decoded batches, then the connection error. The
    /// loop used to stop at the failed grant and return the buffered batches as the bucket.
    #[tokio::test]
    async fn a_closed_grant_channel_never_ends_a_bucket_early() {
        use arrow_flight::error::FlightError;
        let batches = |n: usize| (0..n).map(|_| Ok(one_row_batch())).collect::<Vec<_>>();
        let lost = || {
            Err(FlightError::Tonic(Box::new(tonic::Status::unavailable(
                "peer gone",
            ))))
        };
        for credits in [1, 2, 8] {
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            drop(rx);
            let mut items = batches(5);
            items.push(lost());
            let got = drain_credited(
                futures::stream::iter(items),
                tx,
                credits,
                std::time::Instant::now(),
            )
            .await;
            let err = got.expect_err("a truncated bucket was returned as a whole one");
            assert_eq!(classify(&err), FetchFault::Retryable);

            // The benign half: the producer finished, so every buffered batch is delivered.
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            drop(rx);
            let got = drain_credited(
                futures::stream::iter(batches(5)),
                tx,
                credits,
                std::time::Instant::now(),
            )
            .await
            .unwrap();
            assert_eq!(got.batches.len(), 5, "credits={credits}");
        }
    }

    /// The first batch's wait is a round trip, not starvation, and its bytes are not part of
    /// the delivery rate.
    #[tokio::test]
    async fn the_first_wait_is_a_round_trip_not_starvation() {
        let (tx, _rx) = tokio::sync::mpsc::channel(4);
        let stream = Box::pin(async_stream::stream! {
            tokio::time::sleep(Duration::from_millis(40)).await;
            yield Ok(one_row_batch());
        });
        let got = drain_credited(stream, tx, 4, std::time::Instant::now())
            .await
            .unwrap();
        assert!(got.timing.first_response >= Duration::from_millis(40));
        assert!(
            got.timing.starved < Duration::from_millis(20),
            "{:?}",
            got.timing
        );
        assert_eq!(
            got.timing.first_bytes,
            bc_arrow::batch_slice_bytes(&one_row_batch())
        );
    }

    /// A host that vanishes without a reset is retryable, like one that sends it.
    #[test]
    fn a_vanished_host_is_retryable() {
        use std::io::ErrorKind;
        for kind in [
            ErrorKind::TimedOut,
            ErrorKind::HostUnreachable,
            ErrorKind::NetworkUnreachable,
        ] {
            let mut status = tonic::Status::unknown("error reading a body from connection");
            status.set_source(Arc::new(std::io::Error::from(kind)));
            assert_eq!(
                classify(&TransportError::from(status)),
                FetchFault::Retryable,
                "{kind:?}"
            );
        }
        assert_eq!(
            classify(&TransportError::from(tonic::Status::deadline_exceeded(
                "no credit granted"
            ))),
            FetchFault::Retryable
        );
    }

    #[test]
    fn an_ipv6_advertise_host_is_bracketed() {
        // `fd00::1:50051` is not an authority: the last group is indistinguishable from the
        // port, so every cross-node fetch on an IPv6-only cluster failed at URI parsing.
        assert_eq!(advertised_authority("fd00::1", 50051), "[fd00::1]:50051");
        assert_eq!(advertised_authority("::1", 7), "[::1]:7");
    }

    #[test]
    fn an_ipv4_host_or_a_name_is_left_alone() {
        assert_eq!(advertised_authority("10.0.0.4", 50051), "10.0.0.4:50051");
        assert_eq!(
            advertised_authority("worker-3.svc", 50051),
            "worker-3.svc:50051"
        );
    }

    #[test]
    fn an_already_bracketed_host_is_not_bracketed_twice() {
        assert_eq!(advertised_authority("[fd00::1]", 50051), "[fd00::1]:50051");
    }

    #[tokio::test]
    async fn an_ipv6_bind_advertises_a_dialable_authority() {
        // The whole point: what `bind_tls` produces has to survive being parsed as a URI.
        let Ok(exchange) = ShuffleExchange::bind_advertised("[::1]:0", Some("::1")).await else {
            return; // a host with IPv6 disabled cannot run this; the unit cases still do
        };
        let advertised = exchange.advertised_addr();
        assert!(advertised.starts_with("[::1]:"), "got {advertised}");
        // Parsing it back as a socket address is the same property the URI parser needs:
        // an unbracketed IPv6 literal cannot be split into host and port by either.
        assert!(
            advertised.parse::<SocketAddr>().is_ok(),
            "advertised address must parse as a host:port authority: {advertised}"
        );
    }

    /// A peer whose connection resets mid-stream is retryable, measured end to end.
    ///
    /// A TCP proxy forwards a large `DoGet` until ~2 MiB has passed, then drops the client
    /// socket with `SO_LINGER=0`, which sends a real RST. The client's error is therefore the
    /// genuine tonic -> hyper -> h2 -> io chain a killed worker produces, not a hand-built
    /// status: on a 3-node cluster it read "h2 protocol error: error reading a body from
    /// connection" and was classified fatal, so recovery never ran.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_peer_reset_mid_stream_is_retryable() {
        use arrow::array::Int64Array;
        use arrow::datatypes::{DataType, Field, Schema};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::{TcpListener, TcpStream};

        let schema =
            std::sync::Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            schema,
            vec![std::sync::Arc::new(Int64Array::from_iter_values(
                0..131_072,
            ))],
        )
        .unwrap();
        let server = crate::FlightServer::new();
        server.register("big", vec![batch; 64]).await.unwrap();
        let (upstream, _handle) = server.serve_ephemeral().await.unwrap();

        let proxy = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut client, _) = proxy.accept().await.unwrap();
            client.set_zero_linger().unwrap();
            let mut up = TcpStream::connect(upstream).await.unwrap();
            let (mut cbuf, mut ubuf) = (vec![0u8; 16 << 10], vec![0u8; 64 << 10]);
            let mut forwarded = 0usize;
            loop {
                tokio::select! {
                    n = client.read(&mut cbuf) => {
                        let n = n.unwrap_or(0);
                        if n == 0 { break; }
                        up.write_all(&cbuf[..n]).await.unwrap();
                    }
                    n = up.read(&mut ubuf) => {
                        let n = n.unwrap_or(0);
                        if n == 0 { break; }
                        client.write_all(&ubuf[..n]).await.unwrap();
                        forwarded += n;
                        if forwarded > (2 << 20) { break; }
                    }
                }
            }
            drop(client); // zero linger: RST, not FIN
        });

        let mut client = crate::FlightClient::connect(proxy_addr.to_string())
            .await
            .unwrap();
        let err = client.fetch("big").await.unwrap_err();
        assert_eq!(
            classify(&err),
            FetchFault::Retryable,
            "a mid-stream reset was fatal: {err:?}"
        );
    }

    #[test]
    fn classify_separates_retryable_from_fatal() {
        // A hung/idle peer and an unavailable/cancelled server are retryable: the
        // partition can be recomputed and re-fetched.
        assert_eq!(
            classify(&TransportError::IdleTimeout(
                std::time::Duration::from_secs(1)
            )),
            FetchFault::Retryable
        );
        assert_eq!(
            classify(&TransportError::from(tonic::Status::unavailable("down"))),
            FetchFault::Retryable
        );
        assert_eq!(
            classify(&TransportError::from(tonic::Status::cancelled("gone"))),
            FetchFault::Retryable
        );
        // A broken connection to a killed worker surfaces as `Unknown` carrying a
        // "transport error" message — the worker-loss case the recovery loop retries.
        assert_eq!(
            classify(&TransportError::from(tonic::Status::unknown(
                "transport error"
            ))),
            FetchFault::Retryable
        );

        // A decode/protocol/auth failure is fatal — a retry won't help.
        assert_eq!(
            classify(&TransportError::Io("bad uri".into())),
            FetchFault::Fatal
        );
        assert_eq!(
            classify(&TransportError::from(tonic::Status::permission_denied(
                "no token"
            ))),
            FetchFault::Fatal
        );
        // NotFound (an unpublished empty bucket) is not a fault to retry here.
        assert_eq!(
            classify(&TransportError::from(tonic::Status::not_found("no ticket"))),
            FetchFault::Fatal
        );
        // A peer killed mid-stream: `Unknown` from h2, sourced in a connection reset.
        let mut reset =
            tonic::Status::unknown("h2 protocol error: error reading a body from connection");
        reset.set_source(std::sync::Arc::new(std::io::Error::from(
            std::io::ErrorKind::ConnectionReset,
        )));
        assert_eq!(
            classify(&TransportError::from(reset)),
            FetchFault::Retryable
        );
        // The same message with no connection loss behind it is a protocol error: fatal.
        assert_eq!(
            classify(&TransportError::from(tonic::Status::unknown(
                "h2 protocol error: error reading a body from connection"
            ))),
            FetchFault::Fatal
        );
        // A non-transport `Unknown` (a genuine server-side error) stays fatal.
        assert_eq!(
            classify(&TransportError::from(tonic::Status::unknown(
                "internal model error"
            ))),
            FetchFault::Fatal
        );
    }

    #[test]
    fn configurable_idle_timeout_round_trips() {
        crate::set_transport_timeouts(5_000, 2_000);
        assert_eq!(
            crate::fetch_idle_timeout(),
            std::time::Duration::from_millis(5_000)
        );
        assert_eq!(
            crate::keepalive(),
            Some(std::time::Duration::from_millis(2_000))
        );
        // idle_ms == 0 keeps the current value; keepalive 0 disables.
        crate::set_transport_timeouts(0, 0);
        assert_eq!(
            crate::fetch_idle_timeout(),
            std::time::Duration::from_millis(5_000)
        );
        assert_eq!(crate::keepalive(), None);
        // Restore the default so other tests see a clean global.
        crate::set_transport_timeouts(60_000, 0);
    }
}
