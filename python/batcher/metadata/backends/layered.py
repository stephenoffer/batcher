"""Layered backend — a fast in-process cache over a durable shared store.

Reads hit the local cache first and fall through to the shared store (object
storage / Redis) on a miss; writes go through to *both*, so this driver sees its own
updates instantly while every other driver sees them durably. `refresh()` drops the
cache so the next read re-pulls the shared store — the cross-driver freshness hook
the optimizer calls between runs to pick up statistics other drivers have learned.
This keeps the common read path off the network without giving up cluster sharing.
"""

from __future__ import annotations

from collections.abc import Iterator

from batcher.metadata.backends.in_process import InProcessBackend
from batcher.metadata.store import Key, MetadataBackend, check_backend

__all__ = ["LayeredBackend"]


def _durable_from_uri(uri: str | None) -> MetadataBackend:
    """Build the durable shared store from a uri scheme (`redis://` → Redis, else
    object storage)."""
    if uri and uri.startswith(("redis://", "rediss://", "unix://")):
        from batcher.metadata.backends.redis import RedisBackend

        return RedisBackend(uri)
    from batcher.metadata.backends.object_storage import ObjectStorageBackend

    return ObjectStorageBackend(uri)


class LayeredBackend:
    """A `MetadataBackend` caching a durable shared backend behind a local dict."""

    def __init__(self, shared: MetadataBackend, cache: MetadataBackend | None = None) -> None:
        """Layer a local cache over a durable shared store.

        Args:
            shared: The durable, cluster-visible backend. Checked here rather than on
                first read: this class delegates every call, so a non-backend passed in
                surfaces as an `AttributeError` from inside an unrelated query.
            cache: The local cache. Defaults to a fresh `InProcessBackend`.

        Raises:
            ConfigError: If either argument does not implement `MetadataBackend`.
        """
        self._shared = check_backend(shared, role="shared store")
        self._cache = (
            check_backend(cache, role="cache") if cache is not None else InProcessBackend()
        )

    def __repr__(self) -> str:
        """Name both layers, since "which store am I actually reading" is the whole question."""
        return f"LayeredBackend(shared={self._shared!r}, cache={self._cache!r})"

    @classmethod
    def from_uri(cls, uri: str | None) -> LayeredBackend:
        """Build a layered cache over the shared store the `uri` scheme selects.

        Args:
            uri: A ``redis://`` URL for the Redis store, otherwise an fsspec object
                storage root.

        Returns:
            A `LayeredBackend` over the selected durable store.

        Raises:
            ConfigError: If `uri` is missing — neither shared store has a default,
                because guessing one would silently make cross-driver learning local.
        """
        return cls(_durable_from_uri(uri))

    def get(self, table: str, key: Key) -> bytes | None:
        cached = self._cache.get(table, key)
        if cached is not None:
            return cached
        value = self._shared.get(table, key)
        if value is not None:
            self._cache.put(table, key, value)
        return value

    def put(self, table: str, key: Key, value: bytes) -> None:
        self._shared.put(table, key, value)  # durable first, so a crash never loses it
        self._cache.put(table, key, value)

    def scan(self, table: str, prefix: Key = ()) -> Iterator[tuple[Key, bytes]]:
        # The shared store is authoritative for a scan (it sees every driver's writes);
        # warm the cache with what we read so subsequent point gets stay local.
        for key, value in self._shared.scan(table, prefix):
            self._cache.put(table, key, value)
            yield key, value

    def read_only_scan(self, table: str, prefix: Key = ()) -> Iterator[tuple[Key, bytes]]:
        """`scan` without warming the cache, for a reader that queries must not notice.

        A slow scan that wrote back what it read could undo an update made while it ran.
        """
        return self._shared.scan(table, prefix)

    def batch_put(self, table: str, items: list[tuple[Key, bytes]]) -> None:
        self._shared.batch_put(table, items)
        self._cache.batch_put(table, items)

    def delete(self, table: str, keys: list[Key]) -> None:
        """Drop `keys` from both layers; a layer that cannot delete keeps them.

        Optional beyond the four `MetadataBackend` methods, and forwarded because the hub
        prunes its unbounded feedback table through exactly this. Without it a layered store
        — the shape a cluster uses, and therefore the one that accumulates fastest — was the
        one configuration in which the feedback table grew forever and every driver paid to
        read all of it before its first plan.

        The cache is cleared of the keys even when the shared store cannot delete them, so
        the two layers never disagree about a key this process believes is gone.
        """
        for layer in (self._shared, self._cache):
            drop = getattr(layer, "delete", None)
            if drop is not None:
                drop(table, keys)

    def refresh(self) -> None:
        """Drop the local cache's contents so the next read re-pulls the shared store.

        Called between runs so this driver picks up statistics other drivers have written
        since the cache was warmed (cross-driver freshness).

        The cache is *emptied*, not replaced. Rebinding to a fresh `InProcessBackend` would
        silently discard a caller-supplied cache on the first refresh, so a deployment layered
        over a bounded or shared cache would get the default dict from then on, with nothing
        to indicate the substitution. A cache that offers no `clear` is the one case that needs
        a replacement.
        """
        clear = getattr(self._cache, "clear", None)
        if callable(clear):
            clear()
        else:  # pragma: no cover - a custom cache with no way to empty it
            self._cache = InProcessBackend()
