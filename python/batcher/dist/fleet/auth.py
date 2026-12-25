"""The secret a shuffle fleet's Flight servers demand, decided on the driver.

Every `_FlightWorker` binds its Flight server on all interfaces, and a ticket is five small
integers, so a server that checks no token serves any partition to anything that can reach
its port. A configured `distributed.shuffle_token` (or `BATCHER_SHUFFLE_TOKEN`) is the
operator's own secret. Without one, this driver process draws a random one the first time it
asks and uses it for every fleet it spawns after.

One secret per driver process rather than one per fleet, because a fleet's output is not only
read by that fleet. A stage's result left on the workers (`FlightMaterializedSource`) is read
by the next stage, which may run on a different fleet, in plain Ray tasks, or on the driver
itself, and every one of those readers must present the holder's secret. A configured token
already has that shape, shared by every fleet of a deployment; the generated one keeps it and
narrows it to one driver process.

The secret never goes on `Config`, so no printable view of the config can carry it, and
nothing here logs it.
"""

from __future__ import annotations

import os
import secrets
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from batcher.config import DistributedConfig, ShuffleTlsConfig

__all__ = ["secured_as_configured", "shuffle_security", "shuffle_token"]

_generated: str | None = None
_lock = threading.Lock()


def shuffle_token(dc: DistributedConfig) -> str:
    """The secret every server of this driver's fleets demands and every reader presents.

    A configured `env:`/`file:` (or key-store) reference is resolved here, on the driver, so
    an operator can mount the token as a secret file. It resolves on the driver rather than
    per worker because every peer must present the same secret: resolving per node would
    silently split the fleet if one node's mount differed.

    Args:
        dc: The driver's distributed config.

    Returns:
        `BATCHER_SHUFFLE_TOKEN`, else `distributed.shuffle_token`, else this process's
        generated secret. Never empty.
    """
    from batcher.io.credentials import resolve_secret

    configured = resolve_secret(
        os.environ.get("BATCHER_SHUFFLE_TOKEN") or dc.shuffle_token or "", what="shuffle_token"
    )
    return configured or _generated_token()


def _generated_token() -> str:
    """This process's random shuffle secret, drawn once (256 bits from `secrets`)."""
    global _generated
    with _lock:
        if _generated is None:
            _generated = secrets.token_urlsafe(32)
        return _generated


def shuffle_security() -> tuple[str, ShuffleTlsConfig]:
    """The secret and the certificates the active config gives a shuffle server."""
    from batcher.config import active_config

    dc = active_config().distributed
    return shuffle_token(dc), dc.tls


def secured_as_configured(security: tuple[str, ShuffleTlsConfig], replaceable: bool) -> bool:
    """Whether a warm fleet started with `security` is secured as this query's config asks.

    A worker's token and certificates are fixed when it starts, and `require_secure_shuffle`
    was asked only then. So a fleet left warm by an unsecured query went on to serve, in
    plaintext, the next one that required encryption.

    Args:
        security: What `shuffle_security` answered when the fleet was spawned.
        replaceable: Whether the caller may tear the fleet down, no other query using it.

    Returns:
        True to borrow the fleet, False to replace it.

    Raises:
        ConfigError: If the fleet differs and cannot be replaced, or if this config refuses to
            run an unsecured shuffle and describes one.
    """
    from batcher._internal.errors import ConfigError
    from batcher.config import active_config
    from batcher.config.validation.distributed import require_secure_shuffle

    wanted = shuffle_security()
    require_secure_shuffle(active_config().distributed, wanted[0])
    if security == wanted or replaceable:
        return security == wanted
    raise ConfigError(
        "this query's shuffle token or TLS settings differ from those of the warm shuffle fleet, "
        "which another query is still using. Run them one after the other, or set "
        "distributed.reuse_session_fleet=False."
    )
