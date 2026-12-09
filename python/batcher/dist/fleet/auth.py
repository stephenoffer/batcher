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
    from batcher.config import DistributedConfig

__all__ = ["shuffle_token"]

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
