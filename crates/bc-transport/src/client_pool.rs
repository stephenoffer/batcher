//! The consumer-side connection pool: how a reducer dials a peer and how many streams
//! it runs against it.
//!
//! One tonic channel is one HTTP/2 connection is one TCP flow, and a cloud NIC caps a
//! *single* flow well below line rate — so a peer that is fetched from concurrently is
//! served over several connections. Separate from `exchange` because the two answer
//! different questions: `exchange` is what one stream *is* (credit-gated, ticket-named),
//! and this is how many of them a peer gets and over what connections.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use arrow::array::RecordBatch;

use crate::exchange::{
    classify, credit_exchange_group_shard, group_name, Delivery, FetchFault, FetchTiming,
};
use crate::ticket::ShuffleTicket;
use crate::{FlightClient, TlsClientConfig, TransportError, TransportResult};

/// The TLS a peer is dialed with, or `None` for plaintext.
type PeerTls = Option<Arc<TlsClientConfig>>;

/// A lazily-grown set of gRPC channels to one peer, striping concurrent fetches
/// across up to `max` TCP connections.
///
/// One tonic channel is one HTTP/2 connection is one TCP flow. A single flow is
/// capped below a cloud NIC's line rate, so a peer that a reducer fetches from
/// concurrently is served over several connections to reach line rate. The pool
/// grows only under concurrency (each fetch that finds fewer than `max` channels
/// builds one more), so a cold peer keeps a single connection and a hot peer stripes
/// — connection cost stays `O(peers)` in the common case, `O(peers x max)` at worst.
struct PeerChannels {
    /// The peer's connections; grown lazily up to `max`, then round-robined. A tokio
    /// mutex (not std) because a channel is *built* under the lock (an `.await`).
    channels: tokio::sync::Mutex<Vec<tonic::transport::Channel>>,
    /// Round-robin cursor over the built channels.
    next: AtomicUsize,
    /// How many times the pool has been emptied. A fetch remembers the value its channel came
    /// from, so several fetches failing on one dead connection empty the pool once rather than
    /// each discarding the connection the previous one had just rebuilt.
    generation: AtomicU64,
    /// How many connection attempts have failed, and why the last one did.
    failures: AtomicU64,
    last_failure: std::sync::Mutex<String>,
    max: usize,
    addr: String,
    /// What every connection here is dialed with; `None` is plaintext.
    tls: PeerTls,
}

impl PeerChannels {
    fn new(addr: String, tls: PeerTls, max: usize) -> Self {
        Self {
            channels: tokio::sync::Mutex::new(Vec::new()),
            next: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
            failures: AtomicU64::new(0),
            last_failure: std::sync::Mutex::new(String::new()),
            max: max.max(1),
            addr,
            tls,
        }
    }

    /// A channel to the peer: build a fresh connection while the pool is below `max`
    /// (so concurrent fetches each open their own flow), otherwise round-robin an
    /// existing one. Building holds the async lock, so the pool never overshoots `max`.
    ///
    /// **A failed attempt answers every fetch that was queued behind it.** They all want the
    /// same connection to the same peer, and each making its own attempt in turn turned one
    /// dead host into a connect timeout per waiting stream, one after another. A fetch that
    /// arrives after the failure still tries for itself, so a peer that comes back is found.
    ///
    /// Returns the channel with the pool generation it belongs to, for [`Self::reset`].
    async fn acquire(&self) -> TransportResult<(tonic::transport::Channel, u64)> {
        let failures = self.failures.load(Ordering::Acquire);
        let mut chans = self.channels.lock().await;
        let generation = self.generation.load(Ordering::Relaxed);
        if chans.len() < self.max {
            if self.failures.load(Ordering::Acquire) != failures {
                let why = self.last_failure.lock().unwrap_or_else(|e| e.into_inner());
                return Err(TransportError::Unreachable(why.clone()));
            }
            let channel = match FlightClient::build_channel_tls(&self.addr, self.tls.as_deref())
                .await
            {
                Ok(channel) => channel,
                Err(e) => {
                    *self.last_failure.lock().unwrap_or_else(|e| e.into_inner()) = e.to_string();
                    self.failures.fetch_add(1, Ordering::Release);
                    return Err(e);
                }
            };
            chans.push(channel.clone());
            return Ok((channel, generation));
        }
        let i = self.next.fetch_add(1, Ordering::Relaxed) % chans.len();
        Ok((chans[i].clone(), generation))
    }

    /// Drop every connection of `generation` (the peer restarted, so they are all stale); the
    /// next `acquire` rebuilds from scratch. Does nothing if another fetch already did.
    async fn reset(&self, generation: u64) {
        let mut chans = self.channels.lock().await;
        if self.generation.load(Ordering::Relaxed) == generation {
            self.generation.fetch_add(1, Ordering::Relaxed);
            chans.clear();
        }
    }

    /// Whether this peer currently holds no connections.
    async fn is_empty(&self) -> bool {
        self.channels.lock().await.is_empty()
    }

    async fn len(&self) -> usize {
        self.channels.lock().await.len()
    }
}

/// A consumer-side pool that stripes a peer's fetches across a small set of gRPC
/// connections, reused across fetches instead of reconnecting every time.
///
/// tonic channels multiplex many streams over one HTTP/2 connection; a *single* such
/// connection is one TCP flow and a cloud NIC caps a single flow below line rate, so
/// each peer gets a lazily-grown [`PeerChannels`] pool (up to
/// [`connections_per_peer`]) to use the whole link under concurrency. Reconnect cost
/// is still paid per peer, not per partition — `O(peers)` connections for a cold
/// shuffle, `O(peers x connections_per_peer)` for a throughput-bound one — which is
/// what lets the shuffle both scale to a large cluster and saturate the NIC.
///
/// Peers are keyed by address *and* TLS. A port is reused after its worker goes, and a
/// plaintext channel to it would otherwise redial the encrypted server that took its place,
/// sending the bearer token in clear.
///
/// [`connections_per_peer`]: crate::connections_per_peer
#[derive(Default)]
pub struct ClientPool {
    peers: Arc<dashmap::DashMap<(String, PeerTls), Arc<PeerChannels>>>,
    /// The TLS this handle dials with, or `None` to follow the process-wide setting.
    dialing: Option<PeerTls>,
}

impl ClientPool {
    /// An empty pool. Connections are established lazily on first fetch per peer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A handle on this pool's connections that dials with `tls` (`None` is plaintext) whatever
    /// the process-wide setting is, for a peer whose fleet is secured its own way.
    #[must_use]
    pub fn dialing(&self, tls: Option<TlsClientConfig>) -> Self {
        Self {
            peers: self.peers.clone(),
            dialing: Some(tls.map(Arc::new)),
        }
    }

    fn key(&self, addr: &str) -> (String, PeerTls) {
        let tls = self.dialing.clone().unwrap_or_else(crate::client_tls);
        (addr.to_string(), tls)
    }

    /// Number of peer addresses with a live connection pool (telemetry/tests). Counts
    /// *peers*, not connections — striping to one peer stays a single entry here.
    #[must_use]
    pub fn connection_count(&self) -> usize {
        self.peers.len()
    }

    /// Total open connections across all peers (telemetry/tests) — reflects striping.
    pub async fn channel_count(&self) -> usize {
        let peers: Vec<_> = self.peers.iter().map(|e| e.value().clone()).collect();
        let mut total = 0;
        for p in peers {
            total += p.len().await;
        }
        total
    }

    fn peer(&self, addr: &str) -> Arc<PeerChannels> {
        // `entry` briefly holds a shard lock but does no await, so it is safe. A
        // concurrent first-fetch to the same peer resolves to one shared pool.
        let key = self.key(addr);
        let tls = key.1.clone();
        self.peers
            .entry(key)
            .or_insert_with(|| {
                Arc::new(PeerChannels::new(
                    addr.to_string(),
                    tls,
                    crate::connections_per_peer(),
                ))
            })
            .clone()
    }

    /// Fetch `ticket` from `addr` over a credit-gated stream on a *pooled* channel.
    ///
    /// If the cached connections are stale (the peer restarted), the first attempt
    /// fails with a transport/connect error; the peer's pool is then reset and the
    /// fetch is retried once on a fresh connection.
    ///
    /// **Lenient**: an unpublished ticket reads as an empty partition. Use it only where the
    /// caller cannot know whether the producer published; see [`Self::fetch_required`].
    pub async fn fetch_with_credits(
        &self,
        addr: &str,
        ticket: &ShuffleTicket,
        credits: u32,
    ) -> TransportResult<Vec<RecordBatch>> {
        self.fetch_secured(addr, ticket, credits, None).await
    }

    /// As [`Self::fetch_with_credits`], presenting `token` to an auth-gated peer.
    pub async fn fetch_secured(
        &self,
        addr: &str,
        ticket: &ShuffleTicket,
        credits: u32,
        token: Option<&str>,
    ) -> TransportResult<Vec<RecordBatch>> {
        match self.fetch_required(addr, ticket, credits, token).await {
            Err(TransportError::MissingTicket(_)) => Ok(Vec::new()),
            other => other,
        }
    }

    /// Fetch a bucket the caller knows was published: an absent ticket is
    /// [`TransportError::MissingTicket`], never an empty partition.
    ///
    /// For copying a mapper's bucket to a replica, and for reading a stage output through a
    /// handle the producer returned. In both the ticket exists by construction, so absence
    /// means it was lost, and a lenient read would publish or return an empty bucket in its
    /// place.
    pub async fn fetch_required(
        &self,
        addr: &str,
        ticket: &ShuffleTicket,
        credits: u32,
        token: Option<&str>,
    ) -> TransportResult<Vec<RecordBatch>> {
        self.fetch_group(addr, &ticket.to_string(), credits, token)
            .await
    }

    /// One pooled, credit-gated fetch of `name` — a single ticket or a [`group_name`] of
    /// several buckets served over the one stream.
    async fn fetch_group(
        &self,
        addr: &str,
        name: &str,
        credits: u32,
        token: Option<&str>,
    ) -> TransportResult<Vec<RecordBatch>> {
        self.fetch_shard(addr, name, credits, token, 0, 1).await
    }

    /// Fetch the `shard`-th of `nshards` slices of `name`, recording what the stream measured.
    ///
    /// The one path every pooled fetch takes, striped or not, so a stale connection is redialed
    /// and a dead peer forgotten whichever way a bucket was packed. The striped path used to
    /// have its own copy without either: one reset connection reported the whole source lost
    /// and re-ran its mapper.
    async fn fetch_shard(
        &self,
        addr: &str,
        name: &str,
        credits: u32,
        token: Option<&str>,
        shard: u32,
        nshards: u32,
    ) -> TransportResult<Vec<RecordBatch>> {
        // Per shard, not per bucket. Each shard is its own TCP flow, so its bytes over its own
        // duration is the per-stream rate the striping exists to multiply.
        let out = self
            .fetch_once_with_retry(addr, name, credits, token, shard, nshards)
            .await;
        match out {
            Ok((got, elapsed)) => {
                let bytes: u64 = got.batches.iter().map(bc_arrow::batch_slice_bytes).sum();
                crate::record_fetch(addr, bytes, elapsed, got.timing);
                Ok(got.batches)
            }
            Err(e @ TransportError::MissingTicket(_)) => {
                // The peer answered: it is reachable and its round trip moved no rows, so it
                // registers with zero bytes and no starvation rather than being forgotten.
                crate::record_fetch(addr, 0, Duration::ZERO, FetchTiming::default());
                Err(e)
            }
            Err(e) => {
                // Every failure path lands here, including a first `acquire` that could not
                // connect at all — which is the common shape for a peer that has gone away,
                // and the one that still leaves an entry behind. See `forget_unreachable`.
                self.forget_unreachable(addr).await;
                Err(e)
            }
        }
    }

    /// One pooled fetch, redialing once if the cached connections turn out to be stale.
    ///
    /// Returns the delivery with the duration of the attempt that made it, so a redial's
    /// dead-connection timeout is never charged to the peer's bandwidth: a stale channel would
    /// otherwise make a healthy node read as the slowest wire in the fleet.
    async fn fetch_once_with_retry(
        &self,
        addr: &str,
        name: &str,
        credits: u32,
        token: Option<&str>,
        shard: u32,
        nshards: u32,
    ) -> TransportResult<(Delivery, Duration)> {
        let peer = self.peer(addr);
        let (channel, generation) = peer.acquire().await?;
        let attempt = |channel| async move {
            let started = std::time::Instant::now();
            let mut client = FlightClient::from_channel(channel);
            credit_exchange_group_shard(&mut client, name, credits, token, shard, nshards)
                .await
                .map(|got| (got, started.elapsed()))
        };
        match attempt(channel).await {
            Err(e) if is_connection_error(&e) => {
                // Drop the dead connections and redial once.
                crate::record_retry(addr);
                peer.reset(generation).await;
                let (channel, _) = peer.acquire().await?;
                attempt(channel).await
            }
            other => other,
        }
    }

    /// Drop a peer's entry once it has proved unreachable, freeing its connections.
    ///
    /// The map is keyed by advertised address and nothing ever removed from it. A
    /// `ClientPool` is process-lifetime (one pooled consumer per worker, shared by every
    /// session), and a worker advertises an *ephemeral* port — so every peer restart, every
    /// autoscaling replacement, and every actor recycle mints a new key. The old entry
    /// stayed forever holding up to `connections_per_peer` tonic channels, each a live
    /// HTTP/2 connection with its own buffers and file descriptor. On a churning cluster
    /// that is an unbounded leak of both memory and fds in the one process that must
    /// outlive every query.
    ///
    /// Eviction is deliberately tied to *proven* unreachability — a connection error whose
    /// redial also failed — rather than to idleness. A peer that is merely quiet between
    /// queries should keep its warm connections: re-establishing them is the cost this pool
    /// exists to avoid, and dropping them would trade a bounded leak for a per-query
    /// handshake. `reset` alone was not enough because it clears the channel vector and
    /// leaves the key.
    async fn forget_unreachable(&self, addr: &str) {
        // Only if it holds no connections: a concurrent fetch to the same peer may already
        // have rebuilt it, and removing a live entry would drop channels those fetches are
        // streaming on. An entry whose `acquire` never managed to connect is empty by
        // construction, which is exactly the case that used to be left behind.
        //
        // The `Arc` is cloned out and the map guard dropped *before* the await. A dashmap
        // `get` holds that shard's lock, which is a synchronous one, and awaiting under it
        // parks the task while every other thread that wants the same shard — every
        // concurrent `peer()` for this address — blocks on it without yielding. With enough
        // concurrent fetches to one dead peer that consumes the whole runtime and the gather
        // never finishes: an unreachable peer is exactly when many fetches fail at once, so
        // the deadlock is likeliest in the case this function exists for.
        let key = self.key(addr);
        let peer = match self.peers.get(&key) {
            Some(entry) => entry.value().clone(),
            None => return,
        };
        if peer.is_empty().await {
            self.peers.remove(&key);
        }
    }

    /// Fetch one bucket from `addr` split across `stripe` interleaved shards fetched
    /// concurrently, each on its own pooled connection — so a *single* large per-peer
    /// transfer runs as `stripe` parallel TCP flows and clears the per-flow NIC cap.
    ///
    /// This is what makes the striping reach Batcher's real reduce path: it runs one
    /// Flight endpoint per node, so a reducer pulls each node's whole bucket over one
    /// stream; sharding turns that one stream into `stripe` flows. `stripe <= 1` is
    /// exactly [`Self::fetch_secured`]. Each shard runs its **own full `credits` window**,
    /// not `credits/stripe`: a shard is an independent TCP flow with its own congestion
    /// window, and on a high-bandwidth-delay-product (cross-region) link that per-flow
    /// cwnd — not the app credit window — is the throughput ceiling. Splitting one window
    /// across the flows starves each to ~1 credit and forfeits the parallelism entirely
    /// (measured: N full-window flows scale aggregate throughput ~N x over a 100 ms-RTT
    /// link — 1 -> 16 flows = 1.9 -> 22 MiB/s — versus flat with a split window). Total
    /// in-flight is therefore `stripe x credits` batches; `stripe` is bounded upstream by
    /// `connections_per_peer` (and the fan-in), and `credits` by Carbonite's byte budget,
    /// so the product stays within the channel envelope. The shards' union is the whole
    /// bucket; within-bucket order is not preserved (the reducer re-orders or commutatively
    /// combines downstream, as it already must across sources). A shard fault propagates so
    /// the gather's recovery layer recomputes the source.
    pub async fn fetch_secured_striped(
        &self,
        addr: &str,
        ticket: &ShuffleTicket,
        credits: u32,
        token: Option<&str>,
        stripe: u32,
    ) -> TransportResult<Vec<RecordBatch>> {
        self.fetch_secured_group_striped(addr, std::slice::from_ref(ticket), credits, token, stripe)
            .await
    }

    /// Fetch a **group** of buckets from `addr` over `stripe` concurrent streams.
    ///
    /// The two knobs the shuffle actually has are the number of buckets a stream carries and
    /// the number of streams a peer is pulled over, and they are the same knob seen from
    /// either end: grouping packs many small buckets into one stream, striping splits one
    /// large bucket across several. Both exist because a stream's throughput is neither the
    /// link's nor the bucket's — it is what one encode pipeline sustains, so a peer wants a
    /// roughly *constant* number of streams whatever the shuffle's shape. Measured at a fixed
    /// 1.4 GiB across one link: 4 buckets moved at 2,928 MiB/s and 4,096 at 3,115, against
    /// 7,176 in the middle where the stream count happened to land right.
    ///
    /// `tickets` must belong to one shuffle stage, so they share a schema; the server rejects
    /// a group that does not rather than reinterpreting one bucket under another's schema.
    /// The union of the shards is the whole group, and order within it is not preserved (the
    /// reducer re-orders or commutatively combines downstream, as it already must across
    /// sources).
    ///
    /// **Strict**: every ticket in the group must be registered on the peer. The server
    /// refuses a group with any member missing rather than streaming the members it has, and
    /// that refusal arrives here as [`TransportError::MissingTicket`] naming the absent ones.
    /// A grouped response is therefore complete by construction: it cannot carry two of
    /// three required buckets while looking like a valid stream. The gather answers the
    /// refusal by fetching bucket by bucket, which is what attributes the loss to a source.
    pub async fn fetch_secured_group_striped(
        &self,
        addr: &str,
        tickets: &[ShuffleTicket],
        credits: u32,
        token: Option<&str>,
        stripe: u32,
    ) -> TransportResult<Vec<RecordBatch>> {
        if tickets.is_empty() {
            return Ok(Vec::new());
        }
        let name = group_name(tickets);
        if stripe <= 1 {
            return self.fetch_group(addr, &name, credits, token).await;
        }
        let per_shard = credits.max(1);
        let name = &name;
        let fetches = (0..stripe).map(|shard| async move {
            self.fetch_shard(addr, name, per_shard, token, shard, stripe)
                .await
        });
        let shards = futures::future::try_join_all(fetches).await?;
        Ok(shards.into_iter().flatten().collect())
    }
}

/// Whether an error is a transport/connection failure (a dead peer / stale
/// channel) worth redialing — i.e. the retryable class (see [`classify`]).
///
/// A missing or lost bucket is retryable for the *recovery loop* (try a replica, then
/// recompute) but not a connection fault: the peer answered, and redialing it would ask the
/// same question of the same store.
fn is_connection_error(err: &TransportError) -> bool {
    classify(err) == FetchFault::Retryable && !is_lost_bucket(err)
}

/// Whether the peer answered that the bucket is absent (`MissingTicket`) or unreadable
/// (`DataLoss`).
fn is_lost_bucket(err: &TransportError) -> bool {
    let code = match err {
        TransportError::MissingTicket(_) => return true,
        TransportError::Status(s) => s.code(),
        TransportError::Flight(arrow_flight::error::FlightError::Tonic(s)) => s.code(),
        _ => return false,
    };
    code == tonic::Code::DataLoss
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fetches queued behind a failed connection attempt take its answer instead of repeating
    /// it. The lock stands in for the attempt, so the queue is certain to have formed.
    #[tokio::test]
    async fn fetches_queued_behind_a_failed_connect_share_its_failure() {
        // Bound and never accepted from, so a fetch that did dial would connect and succeed.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let peer = Arc::new(PeerChannels::new(addr, None, 4));

        let attempt = peer.channels.lock().await;
        let queued: Vec<_> = (0..4)
            .map(|_| {
                let peer = peer.clone();
                tokio::spawn(async move { peer.acquire().await.map(|_| ()) })
            })
            .collect();
        for _ in 0..100 {
            tokio::task::yield_now().await; // let every task reach the lock
        }
        *peer.last_failure.lock().unwrap() = "no route".to_string();
        peer.failures.fetch_add(1, Ordering::Release);
        drop(attempt);

        for task in queued {
            match task.await.unwrap() {
                Err(TransportError::Unreachable(why)) => assert_eq!(why, "no route"),
                other => panic!("dialed again instead of sharing the failure: {other:?}"),
            }
        }
        // A fetch that arrives afterwards tries for itself.
        assert!(peer.acquire().await.is_ok());
    }

    /// Several fetches failing on one dead connection empty the pool once.
    #[tokio::test]
    async fn a_late_reset_keeps_the_connection_rebuilt_since() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let peer = PeerChannels::new(listener.local_addr().unwrap().to_string(), None, 4);
        let (_, generation) = peer.acquire().await.unwrap();
        peer.reset(generation).await;
        let (_, rebuilt) = peer.acquire().await.unwrap();
        peer.reset(generation).await; // the second fetch that had failed on the old one
        assert_eq!(
            peer.len().await,
            1,
            "the rebuilt connection was thrown away"
        );
        peer.reset(rebuilt).await;
        assert!(peer.is_empty().await);
    }

    /// A plaintext connection to an address is not reused once that address is dialed with TLS.
    #[tokio::test]
    async fn a_plaintext_channel_is_never_reused_for_a_tls_peer() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let pool = ClientPool::new();
        let plain = pool.dialing(None);
        plain.peer(&addr).acquire().await.unwrap();
        assert_eq!(plain.peer(&addr).len().await, 1);

        let trust = |ca: &str| Some(TlsClientConfig::new(ca, "shuffle.test"));
        let first = pool.dialing(trust("ca one")).peer(&addr);
        assert!(first.is_empty().await, "handed the plaintext connection");
        assert!(first.tls.is_some());
        // Rotated certificates are a different peer too, and the same ones are not.
        let rotated = pool.dialing(trust("ca two")).peer(&addr);
        assert!(!Arc::ptr_eq(&first, &rotated));
        assert!(Arc::ptr_eq(
            &first,
            &pool.dialing(trust("ca one")).peer(&addr)
        ));
    }
}
