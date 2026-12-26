"""Incremental file discovery — the Auto Loader analog (Databricks ``cloudFiles``).

:class:`IncrementalFileSource` watches a directory and, on each discovery pass,
yields the batches of files it has *not* seen before — exactly-once incremental
ingestion of a growing directory of files (logs, exports, CDC dumps, …).

How it works:

* it LISTs the directory with :func:`resolve_filesystem` (so local and cloud
  paths work unchanged);
* a durable :class:`~batcher.io.formats.streaming.seen_store.SeenStore` (stdlib SQLite, no extra
  dependency) dedups across passes and process restarts;
* new files are read by delegating to the registered file reader for ``format``
  (looked up in the ``SOURCES`` registry), so any file format Batcher supports
  (Parquet, CSV, JSON, …) is ingestible incrementally with no extra dependency.

``iter_batches()`` performs **one** discovery pass and yields the new files'
batches; a streaming driver calls it repeatedly to keep ingesting. The schema is
the schema of the chosen file format (sampled from the first available file).

**A discovered file is not a processed file.** Discovery used to mark a file seen the
moment it was *listed* — before a single row of it had been read, let alone written to a
sink or committed. A query that died mid-epoch therefore came back to a store that already
claimed those files, skipped them forever, and silently dropped the data; and because the
source exposed no `seek`, no checkpoint could recover it. The durable store now records
only what has been **published**: discovery holds new files as *pending*, and `confirm()`
promotes them once the epoch that read them is committed. A crash leaves them unconfirmed,
so the next pass finds them again and the sink's per-epoch transaction makes the replay
idempotent — data loss traded for a replay that cannot double-write.

**The position is exact, to the row.** It names the files finished since the last
acknowledgement and the file part-way through, with how many of its rows were handed out,
and a file is marked finished *before* its last batch is yielded. It used to be marked after,
which Python runs only when the consumer asks for the next batch, so an epoch carrying a
file's tail committed a position that did not mention the file, and a stop during the
trigger wait came back to read the whole file again under new batch ids. Each file also
carries the ``(size, mtime)`` it was read at, so a restart that would reread a replaced file
refuses instead of writing different rows under an old batch id.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator
from typing import Any

import pyarrow as pa

from batcher._internal.errors import IOError, PlanError
from batcher.io._concurrent import listed_sizes, read_each_file
from batcher.io.base._transient import with_read_retry
from batcher.io.filesystem import resolve_filesystem
from batcher.io.formats.base import SOURCES
from batcher.io.formats.streaming.seen_store import SeenStore
from batcher.io.splits import FileSplit, Split
from batcher.plan.types import one_batch

__all__ = ["IncrementalFileSource"]

#: How many listed files a capped pass may leave waiting for the passes after it. A trigger cap
#: used to throw the rest of the listing away, so draining a backlog listed the whole directory
#: once per trigger. Bounded, so a large backlog is still listed again from time to time.
_MAX_WAITING = 10_000

_DEFAULT_SUFFIX = {"parquet": ".parquet", "csv": ".csv", "json": ".json"}


def _derived_state_dir(path: str, format: str) -> str:
    """The default durable seen-file directory for watching `path` as `format`.

    `state_dir` had no default, and the argument is keyword-only and required, so the
    two-argument call this source's own public reader documents —
    ``bt.read.files_incremental("s3://bucket/incoming/", "parquet")`` — raised
    ``TypeError: __init__() missing 1 required keyword-only argument: 'state_dir'``.
    Nothing caught it because the docstring's example carries ``# doctest: +SKIP`` (it
    names a bucket that does not exist), so the one executable check of the entry point
    never ran it. The reader's own docstring meanwhile listed ``state_dir=`` among the
    optional ``opts``.

    A default is safe here only because it is *derived* rather than shared: the digest
    covers the watched path and the file format, so two queries watching the same
    directory the same way resume the same store — which is the intent, an Auto Loader
    stream that survives a restart — while two watching different directories never
    collide. It is deliberately not a temp directory: a seen-file store that a reboot
    clears would silently re-ingest the whole directory, which is the exactly-once
    property this source exists to provide.

    Args:
        path: The watched directory or glob.
        format: The registered file format being read.

    Returns:
        An absolute path under ``$BATCHER_HOME`` (or ``~/.batcher``).
    """
    import hashlib

    from batcher._internal.paths import batcher_home

    digest = hashlib.sha256(f"{os.path.abspath(path)}\x1f{format}".encode()).hexdigest()[:16]
    return str(batcher_home() / "streaming" / "files_incremental" / digest)


@SOURCES.register("files_incremental")
class IncrementalFileSource:
    """A directory watched for new files, ingested exactly once per file.

    Args:
        path: The directory (or glob) to watch. Local or any ``resolve_filesystem``
            scheme (``s3://``, ``gs://``, …).
        format: The registered file format of the files (``"parquet"``,
            ``"csv"``, ``"json"``, …) — its reader is used to read each new file.
        state_dir: Directory holding the durable seen-file store. Created if
            missing; the store file lives at ``<state_dir>/<format>_seen.sqlite``.
            Defaults to a stable per-user directory derived from `path` and `format`
            (see `_derived_state_dir`), so the documented two-argument call works and
            a restarted query resumes where it left off instead of re-ingesting the
            whole directory.
        suffix: File suffix to list (default derived from ``format``).
        max_files_per_trigger: Cap on the new files one discovery pass admits, so a
            large backlog drains across many bounded micro-batches (Spark
            ``maxFilesPerTrigger``). ``None`` admits every new file.
        max_bytes_per_trigger: Cap on the total *size* one pass admits (Spark
            ``maxBytesPerTrigger``). Composes with `max_files_per_trigger`; whichever
            bound trips first wins. A single file larger than the budget is still
            admitted alone.
        reader_options: Everything else, forwarded verbatim to the file reader for each
            new file — a CSV ``delimiter``, a declared ``schema``, ``storage_options``
            for the store the files live in, and the two tolerance flags (``on_error``,
            ``on_bad_lines``). A continuous ingest is exactly where these matter most:
            the files arrive from a producer nobody is watching, so a stream that cannot
            be told to tolerate one malformed record stops on it and stays stopped.

    Laziness: ``iter_batches`` runs one discovery pass per call (a streaming
    driver loops). ``row_count`` is ``None`` — the directory is unbounded over
    time. Splits are one :class:`FileSplit` per *new* file.
    """

    bounded = False  # the directory grows over time — an unbounded stream
    #: A pass's new files are independent work units, so a micro-batch can be fanned
    #: across the cluster one file per worker (see `dist.streaming.microbatch`).
    partitionable = True
    #: A pass ends when the directory holds nothing new, and the durable seen-store means
    #: the next one returns only what arrived since. Asking again is how the stream keeps
    #: flowing — never a replay. See `io.source.continues_across_passes`.
    continues_across_passes = True

    __slots__ = (
        "_completed",
        "_completed_set",
        "_current",
        "_format",
        "_fs",
        "_ids",
        "_legacy",
        "_max_bytes",
        "_max_files",
        "_path",
        "_pending",
        "_reader_options",
        "_replay",
        "_resume",
        "_schema_cache",
        "_state_dir",
        "_store_obj",
        "_suffix",
        "_waiting",
    )

    def __init__(
        self,
        path: str,
        format: str,
        *,
        state_dir: str | None = None,
        suffix: str | None = None,
        max_files_per_trigger: int | None = None,
        max_bytes_per_trigger: int | None = None,
        **reader_options: Any,
    ) -> None:
        self._path = path
        self._format = format
        self._state_dir = state_dir if state_dir is not None else _derived_state_dir(path, format)
        self._suffix = suffix if suffix is not None else _DEFAULT_SUFFIX.get(format, "")
        # Backpressure (Spark `maxFilesPerTrigger` / Auto Loader `cloudFiles.maxFilesPerTrigger`):
        # cap the new files a single discovery pass admits so a large backlog is drained across
        # many bounded micro-batches instead of one giant epoch that blows memory. The rest stay
        # undiscovered — neither pending nor seen — so the next pass finds them again.
        if max_files_per_trigger is not None and max_files_per_trigger < 1:
            from batcher._internal.errors import PlanError

            raise PlanError(f"max_files_per_trigger must be >= 1, got {max_files_per_trigger}")
        self._max_files = max_files_per_trigger
        # The same backpressure by *size* (Spark `maxBytesPerTrigger` / Auto Loader
        # `cloudFiles.maxBytesPerTrigger`). A file count is a poor proxy for the memory a
        # micro-batch will need: ten thousand 4 KiB JSON files and three 8 GiB Parquet files
        # are both "a backlog", and only one of them fits. Capping both means a pass admits
        # at most `max_files_per_trigger` files *and* at most `max_bytes_per_trigger` of
        # them, whichever bound trips first. A single file over the budget is still admitted
        # alone — refusing it would stall the stream permanently on one large arrival.
        if max_bytes_per_trigger is not None and max_bytes_per_trigger < 1:
            from batcher._internal.errors import PlanError

            raise PlanError(f"max_bytes_per_trigger must be >= 1, got {max_bytes_per_trigger}")
        self._max_bytes = max_bytes_per_trigger
        # The store the reads go to, so the listing asks it too: built from the path alone,
        # a `filesystem=` or `storage_options=` for a private bucket or another endpoint
        # reached every read and no listing.
        self._fs = resolve_filesystem(
            path,
            filesystem=reader_options.get("filesystem"),
            storage_options=reader_options.get("storage_options"),
        )
        self._schema_cache: pa.Schema | None = None
        # Files handed out by `discover()` whose epoch has not been published yet. They
        # are withheld from later passes (so one run does not re-read them) but are *not*
        # in the durable store, so a crash before the commit re-offers them.
        self._pending: list[str] = []
        # Files a capped pass listed and did not admit, served before the next listing.
        self._waiting: list[str] = []
        # The subset of `_pending` whose every row has been emitted — what `confirm()`
        # promotes to the durable store. The set mirrors the list purely for membership:
        # `complete()` is called once per file per epoch, and the linear `not in` scan it
        # used made draining a large backlog quadratic in the backlog.
        self._completed: list[str] = []
        self._completed_set: set[str] = set()
        # The file being read and how many of its rows have been handed out; None between
        # files. This is the half of the position `_completed` cannot express.
        self._current: tuple[str, int] | None = None
        # Set by `seek`: the file to reopen first and the rows of it already committed.
        self._resume: tuple[str, int] | None = None
        # Set by `replay`: the uncommitted epoch's files, in order, each with the row it
        # stopped at (None for "to the end"). Served before anything is discovered.
        self._replay: list[tuple[str, int | None]] = []
        # The ``(size, mtime)`` each file in flight was discovered at, for the position.
        self._ids: dict[str, tuple[int, float]] = {}
        # Whether `seek` loaded a position written before the row cursor existed.
        self._legacy = False
        self._store_obj: SeenStore | None = None
        # Validated once, here, by building a reader against the format's own option spec.
        # A streaming query is started and then left alone, so a typo that first raises on
        # the fifth file at three in the morning is a materially worse error than the same
        # typo raising at `start()`.
        self._reader_options = dict(reader_options)
        self._reject_unknown_options()

    def _reject_unknown_options(self) -> None:
        """Fail at construction on an option the file reader will not accept.

        The reader is built against a path that need not exist: every format resolves its
        keywords in `__init__` and touches the filesystem only when read, so this validates
        the vocabulary without listing the directory (which on a watched prefix may still be
        empty).
        """
        if not self._reader_options:
            return
        SOURCES.get(self._format)(self._path, **self._reader_options)

    def _reader(self, path: str):
        """The file reader for one discovered file, carrying the caller's options.

        One place, because the three call sites — schema inference, the read, and the
        distributed split — must agree. They did not: none of them forwarded anything, so a
        `delimiter=` or `storage_options=` accepted by the public entry point reached no
        reader at all.
        """
        return SOURCES.get(self._format)(path, **self._reader_options)

    # ---- discovery --------------------------------------------------------
    def _store(self) -> SeenStore:
        """The durable seen-store, opened once and kept for the life of the source.

        This used to open a fresh SQLite connection — preceded by a `mkdirs` — on every
        `discover()` *and* every `confirm()`. A streaming query calls both once per trigger,
        so a 200ms cadence paid four filesystem round-trips a second before listing a single
        file, and the driver's idle poll (which re-lists while waiting for new files) paid
        them again. The connection is cheap to hold and the store is single-writer by design.
        """
        if self._store_obj is None:
            # Made through the state directory's own filesystem, not the watched path's,
            # which a `filesystem=` subtree or `storage_options=` endpoint points elsewhere.
            resolve_filesystem(self._state_dir).mkdirs(self._state_dir, exist_ok=True)
            path = os.path.join(self._state_dir, f"{self._format}_seen.sqlite")
            self._store_obj = SeenStore(path)
        return self._store_obj

    def close(self) -> None:
        """Release the seen-store connection and the files in flight. Idempotent.

        A file not acknowledged by now was not published, so another run of the same dataset
        has to be offered it: withheld as pending, it was missed with no error.
        """
        self._forget_in_flight()
        if self._store_obj is not None:
            store, self._store_obj = self._store_obj, None
            store.close()

    def _list_candidates(self) -> list[str]:
        """List the directory. Every listed file is a candidate; the store decides.

        This used to keep only the names sorting **after** the greatest already-seen name,
        on the theory that files arrive under monotonically increasing names. When they do
        not, that filter is silent, permanent data loss: a file whose name sorts earlier
        than one already processed is never offered to `unseen()` and so is never ingested,
        with no error and nothing in the store to show it was skipped. The names real
        writers produce are exactly the wrong shape for it — Spark and Flink emit
        ``part-00000-<uuid>.parquet``, so after the first file roughly half of every later
        arrival sorted below the maximum and vanished.

        Dropping the filter costs almost nothing now that `unseen` is an index probe over
        the candidates rather than a scan of the whole table: the listing itself is
        unchanged, and the probe is O(candidates), not O(files ever seen).
        """
        return self._list() or []

    def _list(self) -> list[str] | None:
        """The listing of the watched path, or None when it proves the path empty or absent.

        Only that proof is idle. A listing that *fails* says nothing about what is there: a
        denial raises, so an `available_now` job fails instead of finishing as if it had
        drained everything, and a throttle or a dropped connection gets the retry a file read
        gets, where it used to end the stream. The empty answer is taken before the retry
        classifier sees it, because its message carries the path, and a path that happens
        to contain a word like ``timeout`` would otherwise be retried on every idle poll.
        """

        def once() -> list[str] | None:
            try:
                return self._fs.expand(self._path, suffix=self._suffix)
            except IOError:  # the backend's "nothing matched" or "does not exist"
                return None

        return with_read_retry(once)

    def discover(self) -> list[str]:
        """Return the new (unseen, not-yet-pending) files for the current pass.

        Records them as *pending* — withheld from subsequent passes in this run, but not
        yet durable. `confirm()` makes them durable once their epoch is published; until
        then a restart re-offers them (see the module docstring).
        """
        new_files = self._admit_waiting()
        if not new_files:
            held = set(self._pending)
            found = [f for f in self._store().unseen(self._list_candidates()) if f not in held]
            new_files = self._admit(found)
            sizes = listed_sizes(self._fs, new_files)
            if sizes is None:
                sizes = read_each_file(self._fs, new_files, _safe_size)
            self._ids.update(
                (f, (size, _safe_mtime(f))) for f, size in zip(new_files, sizes, strict=True)
            )
        self._pending.extend(new_files)
        if self._legacy and new_files:
            self._legacy = False
            warnings.warn(
                f"this checkpoint was written before the incremental file source recorded "
                f"its position to the row, so {new_files[0]} is read from its first row and "
                "may already be partly or wholly in the sink. See 'Restarting an "
                "incremental file stream' in the streaming guide to reconcile it.",
                stacklevel=2,
            )
        return new_files

    def _admit(self, files: list[str]) -> list[str]:
        """The head of `files` the trigger caps allow; the rest waits for a later pass.

        Listings come back sorted, so a backlog drains in a stable, oldest-name-first order.
        """
        admitted = files if self._max_files is None else files[: self._max_files]
        if self._max_bytes is not None:
            admitted = self._within_byte_budget(admitted)
        self._waiting = files[len(admitted) :][:_MAX_WAITING]
        return admitted

    def _admit_waiting(self) -> list[str]:
        """The next files of a backlog already listed, or nothing once it is spent.

        Each is asked for its size again: it may have been rewritten since the listing, and
        its position has to name the file about to be read. One that is gone is skipped, as
        the listing this stands in for would not have offered it.
        """
        while self._waiting:
            files = self._admit(self._waiting)
            sizes = read_each_file(self._fs, files, _safe_size)
            live = {f: n for f, n in zip(files, sizes, strict=True) if n or self._fs.exists(f)}
            if live:
                self._ids.update((f, (size, _safe_mtime(f))) for f, size in live.items())
                return list(live)
        return []

    def _within_byte_budget(self, files: list[str]) -> list[str]:
        """The head of `files` whose total size fits `max_bytes_per_trigger`.

        The first file is always admitted, even when it alone exceeds the budget: a stream
        that refuses to make progress on a large arrival is stalled rather than throttled,
        and the next pass would refuse it again forever.
        """
        admitted: list[str] = []
        used = 0
        # A listing that cannot size every file leaves a request each, made only until the
        # budget is spent.
        sizes = listed_sizes(self._fs, files) or (_safe_size(self._fs, f) for f in files)
        for path, size in zip(files, sizes, strict=False):
            if admitted and used + size > self._max_bytes:
                break
            admitted.append(path)
            used += size
        return admitted

    def complete(self, files: list[str]) -> None:
        """Mark `files` fully read — eligible to be confirmed once their epoch publishes.

        A file is only safe to remember when *every* row of it has been emitted. Confirming
        at discovery (or part-way through a large file) is what loses data: the store would
        claim rows the sink never saw.
        """
        for f in files:
            if f not in self._completed_set:
                self._completed_set.add(f)
                self._completed.append(f)

    def confirm(self) -> None:
        """Durably mark the fully-read files as seen — their epoch is now published."""
        if not self._completed:
            return
        store = self._store()
        store.mark_many([(f, *self._identity(f)) for f in self._completed])
        done = self._completed_set
        self._pending = [f for f in self._pending if f not in done]
        for f in done:
            self._ids.pop(f, None)
        self._completed = []
        self._completed_set = set()

    def _identity(self, path: str) -> tuple[int, float]:
        """The ``(size, mtime)`` `path` was discovered at, or as it stands now."""
        found = self._ids.get(path)
        return found if found is not None else (_safe_size(self._fs, path), _safe_mtime(path))

    def snapshot_position(self) -> dict:
        """Where the read stands, to the row, for the engine to write ahead.

        Returns:
            ``{"v": 2, "done": [...], "current": ...}``: each file finished since the last
            acknowledgement, and the file part-way through with how many of its rows were
            handed out, every file with the ``(size, mtime)`` it was read at.
        """
        current = None
        if self._current is not None:
            path, rows = self._current
            current = {"path": path, "id": list(self._identity(path)), "rows": rows}
        done = [{"path": f, "id": list(self._identity(f))} for f in self._completed]
        return {"v": 2, "done": done, "current": current}

    def seek(self, position: dict) -> None:
        """Resume from the position of the last *committed* epoch.

        Its finished files reached the sink, so they are acknowledged again (the previous
        run may have died between its commit and its acknowledgement), and its part-read
        file is reopened past the rows already committed. Anything the previous run merely
        discovered stays unacknowledged and is found again.

        Args:
            position: A position `snapshot_position` returned, or the ``{"pending": [...]}``
                kind written before the row cursor existed. That kind is loaded as it always
                was, with a warning, since it cannot say which file was part-read.
        """
        self._forget_in_flight()
        self._legacy = position.get("v") != 2
        if self._legacy:
            self._completed = [str(f) for f in position.get("pending", [])]
        else:
            done = position.get("done", [])
            self._ids.update((d["path"], tuple(d["id"])) for d in done)
            self._completed = [d["path"] for d in done]
            current = position.get("current")
            if current is not None:
                self._verify(current["path"], current["id"])
                self._resume = (current["path"], int(current["rows"]))
                self._pending.append(current["path"])
        self._completed_set = set(self._completed)
        self.confirm()

    def _forget_in_flight(self) -> None:
        """Drop every file handed out or waiting, so the next pass finds them again."""
        self._pending, self._waiting = [], []
        self._completed, self._completed_set = [], set()
        self._current, self._resume, self._replay = None, None, []

    def replay(self, position: dict) -> None:
        """Serve an uncommitted epoch's recorded files first, so its replay reads them again.

        Recovery re-runs the epoch it found write-ahead logged and not committed, under the
        same batch id, and a sink that already wrote that id skips it. Discovering instead
        could put a file that arrived since, and sorts earlier, under the old id, so the
        sink would drop its rows and the original file's rows would be read again later.

        Args:
            position: What `snapshot_position` returned once the epoch was staged.
        """
        if position.get("v") != 2:
            return  # a legacy position records too little to replay
        current = position.get("current")
        span = [(d["path"], d["id"], None) for d in position.get("done", [])]
        if current is not None:
            span.append((current["path"], current["id"], int(current["rows"])))
        for path, recorded, _ in span:
            self._verify(path, recorded)
            if path not in self._pending:
                self._pending.append(path)
        self._replay = [(path, end) for path, _, end in span]

    def _verify(self, path: str, recorded: list) -> None:
        """Refuse to resume a file that is not the one the checkpoint read."""
        found = (_safe_size(self._fs, path), _safe_mtime(path))
        if found != tuple(recorded):
            raise IOError(
                f"{path} changed or was removed after a checkpoint recorded reading it "
                f"(size and mtime {tuple(recorded)}, now {found}); a restart can only "
                "resume the file it read. Restore the file, or start from a new checkpoint."
            )
        self._ids[path] = found

    # ---- Source protocol --------------------------------------------------
    def schema(self) -> pa.Schema:
        """The file format's schema, sampled from the first available file.

        An empty directory is reported as the "no files yet" condition it is. Some
        filesystems raise from `expand` when nothing matches and some return an empty list;
        only the first was handled, so the other spelling reached `files[0]` and surfaced as
        a bare `IndexError` with no mention of the path or the suffix.

        A directory that does not exist is a *different* condition and says so. Both
        spellings of "nothing matched" used to collapse onto "no files yet", which tells a
        user with a typo in their path to keep waiting for files that will never arrive --
        the one reading where the message sends them the wrong way.
        """
        if self._schema_cache is None:
            files = self._expand_for_schema()
            if not files:
                raise IOError(
                    f"cannot infer schema: no {self._suffix} files yet under {self._path!r}"
                )
            self._schema_cache = self._reader(files[0]).schema()
        return self._schema_cache

    def _expand_for_schema(self) -> list[str]:
        """The discovery listing, with a missing path told apart from an empty one."""
        files = self._list()
        if files is None and not self._fs.exists(self._path):
            raise IOError(f"cannot infer schema: path {self._path!r} does not exist")
        return files or []

    def read(self, projection: list[str] | None = None) -> list[pa.RecordBatch]:
        return list(self.iter_batches(projection))

    def iter_batches(self, projection: list[str] | None = None) -> Iterator[pa.RecordBatch]:
        """Run one discovery pass; yield the new files' batches via the file reader.

        A replayed epoch comes first, as one batch, then the file `seek` left part-read,
        then whatever discovery finds. The position is brought up to date before each
        yield, since the engine write-aheads it the moment a batch is staged.
        """
        span, self._replay = self._replay, []
        if span:
            replayed = self._read_span(span, projection)
            if replayed is not None:
                yield replayed
        resume, self._resume = self._resume, None
        files = [resume] if resume is not None else []
        yielded = False
        while True:
            files += [(f, 0) for f in self.discover()]
            for path, skip in files:
                for batch in self._read_file(path, skip, projection):
                    yielded = True
                    yield batch
            # Reaching here means the consumer drained the pass: under the streaming engine
            # every batch yielded has been published and committed (both precede the next
            # pull), and a direct reader has all the rows in hand. Either way the pass is
            # durable. A crash part-way never gets here, so the files stay replayable.
            self.confirm()
            # A drain reads a pass without rows as the end, and files that held none are not.
            if yielded or not files:
                return
            files = []

    def row_count(self) -> int | None:
        return None  # the watched directory grows over time.

    def identity(self) -> str:
        return f"files_incremental:{self._format}:{self._path}"

    def governed_name(self) -> str:
        """The watched directory, which is the table a policy is written about.

        `identity` prefixes the format, so parsing the table off it yielded
        ``parquet:/data/orders`` -- a name nobody writes a policy about. The directory is
        durable and knowable before the first file lands in it, which is exactly what a
        policy needs.

        Returns:
            The table name a policy is keyed on, or ``""`` when there is none.
        """
        return self._path

    def splits(self, target_size: int | None = None) -> list[Split]:  # noqa: ARG002
        """One :class:`FileSplit` per new file (locator-only, picklable).

        The distributed streaming path fans these across the cluster, one worker per file,
        and publishes the whole pass as a single transaction — so the epoch's files are
        confirmed together or not at all.
        """
        span, self._replay = self._replay, []
        part_read = self._resume or next(((p, e) for p, e in span if e is not None), None)
        if part_read is not None:
            raise PlanError(
                f"this checkpoint stopped part-way through {part_read[0]} (row "
                f"{part_read[1]}), and a distributed run reads whole files, so it would "
                "write that file's committed rows again. Resume it single-node until the "
                "file is finished, then switch."
            )
        files = [path for path, _ in span] or self.discover()
        # The options ride the split for the reason `FileSplit` carries them everywhere
        # else: a worker rebuilds the reader from the split alone, so anything left out
        # reverts to its default on the cluster and nowhere else.
        return [FileSplit(self._format, path, dict(self._reader_options)) for path in files]

    def _read_file(
        self, path: str, skip: int, projection: list[str] | None
    ) -> Iterator[pa.RecordBatch]:
        """Yield `path`'s batches after its first `skip` rows, looking one batch ahead.

        The look-ahead is what lets the position call a file finished in the epoch that
        carries its last batch rather than in the one after.
        """
        batches = _rows_between(self._reader(path).iter_batches(projection), skip, None)
        rows, batch = skip, next(batches, None)
        if batch is None:
            self._finish(path)
        while batch is not None:
            following = next(batches, None)
            rows += batch.num_rows
            if following is None:
                self._finish(path)
            else:
                self._current = (path, rows)
            yield batch
            batch = following

    def _read_span(
        self, span: list[tuple[str, int | None]], projection: list[str] | None
    ) -> pa.RecordBatch | None:
        """The rows a recorded epoch read, as the one batch that epoch staged.

        Bounded by the recorded row counts rather than by the reader's batches, so the
        replay matches even if those would now fall differently.
        """
        tables = []
        for path, end in span:
            skip = 0
            if self._resume is not None and self._resume[0] == path:
                skip, self._resume = self._resume[1], None
            batches = _rows_between(self._reader(path).iter_batches(projection), skip, end)
            tables.extend(pa.Table.from_batches([b]) for b in batches)
            if end is None:
                self._finish(path)
            else:
                self._current = self._resume = (path, end)
        if not tables:
            return None
        return one_batch(pa.concat_tables(tables, promote_options="default"))

    def _finish(self, path: str) -> None:
        self._current = None
        self.complete([path])


def _rows_between(
    batches: Iterator[pa.RecordBatch], skip: int, end: int | None
) -> Iterator[pa.RecordBatch]:
    """`batches` cut to their rows ``[skip, end)`` (``end`` None: to the last), empty dropped.

    Slicing is zero-copy, and a reader that cannot seek (compressed CSV, JSON lines) is still
    exact: it decodes the skipped rows again and they are dropped here.
    """
    seen = 0
    for batch in batches:
        lo, seen = seen, seen + batch.num_rows
        if end is not None and lo >= end:
            return
        start = max(skip - lo, 0)
        stop = batch.num_rows if end is None else min(end - lo, batch.num_rows)
        if stop > start:
            yield (
                batch if (start, stop) == (0, batch.num_rows) else batch.slice(start, stop - start)
            )


def _safe_size(fs: object, path: str) -> int:
    try:
        return int(fs.size(path))  # type: ignore[attr-defined]
    except (OSError, ValueError, AttributeError):
        return 0


def _safe_mtime(path: str) -> float:
    """Best-effort modification time; 0.0 when the filesystem can't report one."""
    try:
        return float(os.path.getmtime(path))
    except (OSError, ValueError):
        return 0.0
