"""How an actor's Flight server binds and how its fetches dial, decided once on the driver.

A Ray actor sees neither the driver's `config_context` nor its profile, so everything the
operator configured about the shuffle's network (its secret, its certificates, the ports a
firewall leaves open, the address peers can reach) has to be shipped to it. The shuffle fleet
and the streamed pipeline both run Flight servers, and both set them up through here: an actor
that opens a server on its own reads none of those settings and serves plaintext on whatever
port it was given.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from batcher._internal.errors import ConfigError
from batcher._internal.hardware.cpu import available_cpu_count
from batcher._internal.logging import note_suppressed
from batcher._internal.native import engine
from batcher.carbonite.transfer.codec import resolve_codec
from batcher.kyber.cost.fabric import measured_fabric_gbps

if TYPE_CHECKING:
    from batcher.carbonite.transfer import ShuffleSession
    from batcher.carbonite.transfer.tls import ShuffleTlsMaterial
    from batcher.config import Config, DistributedConfig
    from batcher.config.config import ShuffleTlsConfig

__all__ = [
    "FlightEndpoint",
    "FlightTransport",
    "advertise_host",
    "install_tls",
    "parse_port_range",
    "shuffle_port_range",
]


@dataclass(frozen=True, slots=True)
class FlightTransport:
    """The transport tunables a process applies before it serves or fetches.

    Milliseconds, and 0 keeps the process default. See `DistributedConfig` for each.
    """

    idle_timeout_ms: int = 0
    keepalive_ms: int = 0
    connections_per_peer: int = 0
    compression: int = 1

    @classmethod
    def from_config(cls, dc: DistributedConfig) -> FlightTransport:
        """Resolve the tunables on the driver, against the network this node has."""
        return cls(
            idle_timeout_ms=int(dc.flight_idle_timeout_s * 1000),
            keepalive_ms=int((dc.flight_keepalive_s or 0) * 1000),
            connections_per_peer=_connections_per_peer(dc),
            # `auto` decides the codec against the fabric this node actually has. A compressor
            # that cannot keep up with the wire is a ceiling below it, so the right answer on a
            # 400 Gb/s port is usually no compression at all and on a 10 Gb/s VM is the highest
            # ratio available. An explicitly named codec is never overruled by a measurement.
            compression=resolve_codec(
                dc.flight_compression, measured_fabric_gbps(), available_cpu_count()
            ),
        )

    def apply(self, cfg: Config) -> None:
        """Set this process's transport, before its first server or client exists.

        The idle timeout bounds the gap between batches so a dead peer is detected, and the
        keepalive catches a dropped connection promptly.

        The store cap bounds this process's *published* output, the one large footprint
        Carbonite's buffer pool cannot see, since a bucket is held for a reader rather than
        reserved by anyone. Above it the store spills its largest buckets to local disk and
        reads them back on fetch, which is result-preserving. Its spills land on the same
        scratch every other spill path uses (the configured `spill_dir`, else the node's
        measured local volume) rather than a tempdir that may be a small RAM-backed tmpfs.

        Args:
            cfg: The driver's config, as shipped to this process.
        """
        from batcher._internal.site import local_scratch_root
        from batcher.carbonite.policies import shuffle_store_cap

        engine().set_flight_transport_config(
            self.idle_timeout_ms,
            self.keepalive_ms,
            self.connections_per_peer,
            self.compression,
            shuffle_store_cap(cfg),
            # How many concurrent Flight streams a reader runs across its peers, and the
            # decoded bytes they may hold between them.
            cfg.flow_control.gather_streams,
            cfg.flow_control.gather_inflight_bytes,
            cfg.memory.spill_dir or local_scratch_root(),
        )


@dataclass(frozen=True, slots=True)
class FlightEndpoint:
    """Everything a pipeline actor needs to serve morsels and to fetch them from its peers.

    Built on the driver (`from_driver`) and shipped to every actor of the pipeline, a respawned
    one included. The default is an open endpoint on an ephemeral port, for an actor
    constructed directly.
    """

    token: str | None = field(default=None, repr=False)
    config: Config | None = field(default=None, repr=False)
    port_range: tuple[int, int] | None = None
    transport: FlightTransport = FlightTransport()

    @classmethod
    def from_driver(cls) -> FlightEndpoint:
        """The endpoint the active config describes.

        Returns:
            The endpoint, carrying this driver's shuffle secret.

        Raises:
            ConfigError: If `distributed.require_secure_shuffle` is on and TLS is not.
        """
        from batcher.config import active_config
        from batcher.config.validation.distributed import require_secure_shuffle
        from batcher.dist.fleet.auth import shuffle_token

        cfg = active_config()
        token = shuffle_token(cfg.distributed)
        require_secure_shuffle(cfg.distributed, token)
        return cls(
            token,
            cfg,
            shuffle_port_range(cfg.distributed),
            FlightTransport.from_config(cfg.distributed),
        )

    def host(self) -> str:
        """The address this process's server advertises, or would if it had one.

        Also what a reader reports as its own place, so that matching the two finds the reader
        on the node a morsel was published on.

        Returns:
            The host, as `advertise_host` resolves it on this node.
        """
        fabric = self.config is not None and self.config.distributed.prefer_fabric_interface
        return advertise_host(fabric)

    def connect(self) -> ShuffleTlsMaterial | None:
        """Set this process up to fetch from the pipeline's servers.

        Returns:
            The TLS material a server of this process must present, or None for plaintext.
        """
        if self.config is None:
            return None
        self.transport.apply(self.config)
        return install_tls(self.config.distributed.tls)

    def serve(self, credits: int) -> ShuffleSession:
        """Set this process up and open its Flight server.

        Args:
            credits: The session's credit window.

        Returns:
            The session, whose `addr` peers can dial.
        """
        from batcher.carbonite.transfer import ShuffleSession

        tls = self.connect()
        return ShuffleSession(
            credits,
            advertise_host=self.host(),
            token=self.token,
            tls=tls,
            port_range=self.port_range,
        )


def _connections_per_peer(dc) -> int:
    """How many TCP flows a consumer opens to one peer, floored at the node's rail count.

    A striped fetch can only use as many paths as it has flows: four connections on an
    eight-rail node leave half the fabric unused however the routing hashes them, because
    there are not enough flows to hash. The configured value is a floor rather than a
    ceiling here — it was chosen against a NIC count, not against this node's rails — and a
    node with no readable rail map keeps exactly the configured number.
    """
    from batcher._internal.hardware.fabric.rails import rail_summary

    configured = int(dc.flight_connections_per_peer or 0)
    try:
        rails = int(rail_summary().get("loaded_rails", 0))
    except Exception as exc:  # a transport hint must never fail a worker's startup
        note_suppressed("dist", "read the node's rail count", exc)
        return configured
    return max(configured, rails)


def install_tls(cfg: ShuffleTlsConfig | None) -> ShuffleTlsMaterial | None:
    """Read this node's mounted certificates and use them for outbound fetches.

    A misconfigured deployment raises here, as the actor starts, rather than at the first
    cross-node fetch.

    Args:
        cfg: The shuffle's TLS config, shipped from the driver.

    Returns:
        The material this process's own server presents, or None when TLS is off.
    """
    if cfg is None or not cfg.enabled:
        return None
    from batcher.carbonite.transfer.tls import load_shuffle_tls

    material = load_shuffle_tls(cfg)
    engine().set_flight_client_tls(
        material.ca_pem,
        material.server_name,
        material.client_cert_pem,
        material.client_key_pem,
    )
    return material


def advertise_host(prefer_fabric: bool = False) -> str:
    """The address peers should dial to reach a server in this process.

    The node's routable IP, because loopback cannot be dialled from another host.

    `BATCHER_ADVERTISE_HOST` overrides it for a topology where Ray's view of the node is not
    the address peers must dial: a multi-homed host whose shuffle traffic belongs on a second
    NIC, or a NAT'd / VPC-peered network. It is read here, in the actor, rather than shipped
    from the driver, because the right value differs per node. Set it per node (pod spec, node
    env) and each actor advertises its own address.

    Args:
        prefer_fabric: Advertise this node's own fabric interface when it has one. The same
            fix expressed once for the cluster: a node with no IPoIB address keeps its Ray
            address, so a partly configured fleet degrades one node at a time.

    Returns:
        The host to advertise.
    """
    import ray

    from batcher._internal.hardware.fabric import fabric_interface_address

    host = os.environ.get("BATCHER_ADVERTISE_HOST") or ""
    if not host and prefer_fabric:
        host = fabric_interface_address()
    return host or ray.util.get_node_ip_address()


def shuffle_port_range(dc: DistributedConfig) -> tuple[int, int] | None:
    """The ports the shuffle's servers may bind, or None for an ephemeral one.

    Decided on the driver and shipped, so every server binds inside the range the operator
    opened in their firewall. `BATCHER_SHUFFLE_PORT_RANGE` overrides the config, matching the
    token.

    Args:
        dc: The driver's distributed config.

    Returns:
        The inclusive `(low, high)` range, or None.
    """
    configured = tuple(dc.shuffle_port_range) if dc.shuffle_port_range else None
    return parse_port_range(os.environ.get("BATCHER_SHUFFLE_PORT_RANGE")) or configured


def parse_port_range(raw: str | None) -> tuple[int, int] | None:
    """Parse a ``"40000-40100"`` port range, or None when unset.

    A malformed value is a deployment mistake that would otherwise degrade silently to an
    ephemeral port outside the operator's firewall rule — where the shuffle then hangs
    unreachable rather than failing. Raise instead."""
    if not raw or not raw.strip():
        return None
    lo, _, hi = raw.strip().partition("-")
    try:
        port_range = (int(lo), int(hi))
    except ValueError as e:
        raise ConfigError(
            f"BATCHER_SHUFFLE_PORT_RANGE must look like '40000-40100', got {raw!r}"
        ) from e
    if not (0 < port_range[0] <= port_range[1] <= 65535):
        raise ConfigError(
            f"BATCHER_SHUFFLE_PORT_RANGE must be an ascending range within 1-65535, got {raw!r}"
        )
    return port_range
