"""Where Carbonite's out-of-core bytes go: resolving a scratch directory and its store.

Two callers need the same answer to "which local volume should this write to, and how
should the tiered store over it be configured": the distributed spill path
(`dist.spill`) and the result cache's disk tier (`carbonite.cache_disk`). `dist` may
import `carbonite`, but not the reverse, so the shared answer lives here — the lowest
layer both can see — rather than being pasted into each.

The directory choice is not a detail. On a GPU or container node a system tempdir is an
overlay on the container root, commonly under 100 GB and shared with the image and every
other tenant, while the several terabytes of local NVMe the node ships with are mounted
under a provider-specific name. Writing to the tempdir there fails with `ENOSPC` beside
unused storage, and the failure reads as an undersized query rather than a misplaced
directory.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid

from batcher._internal.paths import owner_is_gone, owner_tag
from batcher.carbonite.spill.store import TieredSpillStore
from batcher.config import active_config

__all__ = ["make_store", "owned_dir", "scratch_dir"]


def scratch_dir(spill_dir: str | None, prefix: str) -> tuple[str, bool]:
    """Resolve the local scratch directory to write under, and whether we own it.

    An explicit `spill_dir` is caller-owned and never removed. Otherwise, if the config
    sets `MemoryConfig.spill_dir`, a unique subdirectory is created *under* that root —
    so striping onto fast or large disks is honored and a later `rmtree` can only ever
    remove our own subdirectory, never a shared root. With neither, this falls back to
    the node's measured local scratch volume, and to a system tempdir only when there is
    none.

    Args:
        spill_dir: An explicit directory to use, or `None` to resolve one.
        prefix: Prefix for the created directory's name, so a stray one is attributable.

    Returns:
        The directory to write under, and whether the caller owns it (may remove it).
    """
    from batcher._internal.site import local_scratch_root

    if spill_dir is not None:
        return spill_dir, False
    root = active_config().memory.spill_dir or local_scratch_root() or tempfile.gettempdir()
    return owned_dir(root, prefix), True


def owned_dir(root: str, prefix: str) -> str:
    """Create a directory under `root` named for this process, clearing exited owners' first.

    Args:
        root: The scratch root, created if it does not exist on this node.
        prefix: Prefix for the directory's name, and the only names the sweep considers.

    Returns:
        The new directory, which the caller owns and removes.
    """
    os.makedirs(root, exist_ok=True)
    _sweep_orphans(root, prefix)
    return tempfile.mkdtemp(prefix=f"{prefix}{owner_tag()}-", dir=root)


#: `(root, prefix)` pairs this process has already swept, so a sweep costs one directory
#: listing per root rather than one per breaker.
_SWEPT: set[tuple[str, str]] = set()


def _sweep_orphans(root: str, prefix: str) -> None:
    """Remove scratch directories under `root` left by processes that no longer exist.

    `rmtree` in a `finally` and an `atexit` hook cover every ordinary end, and neither runs
    on `SIGKILL` -- which is how the OOM killer ends the process most likely to be spilling.
    Its scratch then outlives it on the spill volume, so the next query has less room and is
    likelier to be killed in turn. The engine's own grace stores sweep the same way
    (`bc-runtime` `DiskSpillStore`).

    Only a name `owned_dir` creates is ever considered, and only when `owner_is_gone` answers
    for its owner, so a sibling still spilling -- on this machine or, under a shared mount, on
    another -- is never touched. Best-effort throughout: cleanup must never fail a query.

    Args:
        root: The scratch root the new directory is about to be created under.
        prefix: The name prefix of the directories to consider.
    """
    key = (os.path.abspath(root), prefix)
    if key in _SWEPT:
        return
    _SWEPT.add(key)
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        owner = name.removeprefix(prefix).rpartition("-")[0]
        if name.startswith(prefix) and owner_is_gone(owner):
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)


def make_store(work_dir: str) -> TieredSpillStore:
    """A tiered spill store rooted at `work_dir`, configured from the active `Config`.

    Local NVMe by default, overflowing to `MemoryConfig.spill_remote_uri` once the local
    budget is exhausted — so a write survives a full local disk. Batches are compressed
    with the configured codec.

    The remote tier gets a prefix of its own under that URI. Bucket files are named by number,
    so two queries spilling to the same URI overwrote each other's `bucket_0`, and one's
    cleanup deleted the other's rows. The directory's own name says whose files they are; the
    random part separates two machines, whose pids repeat.

    Args:
        work_dir: The local directory the store's local tier writes under.

    Returns:
        The configured store.
    """
    mem = active_config().memory
    remote = mem.spill_remote_uri
    if remote:
        name = os.path.basename(os.path.normpath(work_dir))
        remote = f"{remote.rstrip('/')}/{name}-{uuid.uuid4().hex}"
    return TieredSpillStore(
        work_dir,
        remote_uri=remote,
        local_budget_bytes=mem.spill_local_budget_bytes,
        compression=mem.spill_compression,
    )
