"""Filesystem resolution for IO sources and sinks — one cloud-agnostic backend.

Every file listing, glob, open, size, mkdir, and delete in Batcher goes through a
single `pyarrow.fs`-backed façade, so the *same* code path serves local disk, NFS /
on-prem mounts, S3 (incl. on-prem S3 like MinIO / Ceph via ``endpoint_override``),
GCS, Azure, and HDFS. The scheme is parsed from the path; `pyarrow.fs.FileSystem
.from_uri` constructs the right backend (reading credentials/region/endpoint from the
URI query string or the standard environment), and anything `pyarrow.fs` does not
support natively falls back to an fsspec backend wrapped behind the *same*
`pyarrow.fs` interface — so there is exactly one filesystem abstraction to reason
about. The façade exposes only what the IO bases need; the handles `open` returns are
accepted by every pyarrow reader.

On-prem / self-hosted object stores work without code changes — point at your
endpoint, e.g.
``read("s3://bucket/data/*.parquet?endpoint_override=https://minio.internal:9000")``
or set ``AWS_ENDPOINT_URL`` (and HDFS via ``hdfs://namenode:8020/path``).

The same is true of the object stores outside the three hyperscalers. Alibaba OSS, Tencent
COS, Huawei OBS, Oracle OCI, OpenStack Swift and lakeFS are reached through the fsspec
fallback, and they take their credentials as ``storage_options`` — the same dict fsspec,
delta-rs, Polars and pandas accept — rather than through the URI query, because that is what
an fsspec backend's constructor reads.
"""

from __future__ import annotations

import functools
import os
import posixpath
from typing import Any

import pyarrow as pa
import pyarrow.fs as pafs

from batcher._internal.errors import IOError
from batcher.config.env import env_int, truthy

# The `FileSystem` protocol and its `pyarrow.fs` adapter live in a sibling module (the
# interface, separate from this module's job of choosing a backend for a URI); re-exported
# here because every caller and test imports them by this path.
from batcher.io._backend import FileSystem, _ArrowFileSystem, _scheme, split_query

# The local-SSD read-through cache lives in a sibling module (its own responsibility);
# re-exported here since the filesystem is its only caller and tests import it by this path.
from batcher.io._file_cache import (
    FileBytesCache,
    adopt_file_cache,
    file_cache_setting,
    get_file_cache,
)

__all__ = [
    "FileBytesCache",
    "FileSystem",
    "LocalFileSystem",
    "adopt_file_cache",
    "canonical_path",
    "file_cache_setting",
    "get_file_cache",
    "local_path",
    "prune_empty_dirs",
    "require_success_marker",
    "resolve_filesystem",
]

# Object stores where a single PUT is already atomic (no partial-read visibility),
# so a write goes straight to the destination — a temp-then-rename would only add a
# full-object server-side copy with no atomicity gain. Everything else (local, NFS,
# HDFS) gets temp-write-then-rename so a crash never leaves a truncated file.
#
# Deliberately not only the three hyperscalers. The non-AWS object stores below are reached
# through fsspec rather than natively, and an fsspec-backed store left out of this set gets
# `atomic_rename=True` — so every write becomes temp-write-then-rename, which on an object
# store is a full server-side copy of the object and is not atomic either. The cost is paid
# per output file, on exactly the deployments least able to absorb it.
_OBJECT_STORE_SCHEMES = frozenset(
    {
        "s3",
        "s3a",
        "s3n",
        "gs",
        "gcs",
        "abfs",
        "abfss",
        "adl",
        "az",
        "azure",
        "wasb",
        "wasbs",
        "oss",  # Alibaba Cloud OSS
        "cos",  # Tencent Cloud COS
        "cosn",  # Tencent Cloud COS, the Hadoop spelling
        "obs",  # Huawei Cloud OBS
        "oci",  # Oracle Cloud Infrastructure Object Storage
        "swift",  # OpenStack Swift, and the on-prem stores that speak it
        "lakefs",
    }
)
# Cloud scheme aliases → the canonical scheme `from_uri` / fsspec understand. `s3n` is the
# oldest Hadoop spelling and still appears in inherited manifests and job configs; without the
# alias it took the fsspec path, which is correct but slower and needs a driver installed.
_SCHEME_ALIASES = {
    "s3a": "s3",
    "s3n": "s3",
    "gcs": "gs",
    "abfss": "abfs",
    "wasbs": "wasb",
    "cosn": "cos",
}


#: IO threads per usable core, and the band the result is clamped into. An IO thread spends
#: almost all of its life blocked on a socket, so the right count tracks how much the *link*
#: can carry rather than how much the CPU can compute — which is why it is deliberately an
#: oversubscription of cores and not a share of them. The floor keeps the previous behavior on
#: a small container; the ceiling stops a 192-core GPU node from opening connections faster
#: than any object store will accept them.
_IO_THREADS_PER_CORE = 4
_IO_THREADS_FLOOR = 32
_IO_THREADS_CEILING = 256


@functools.cache
def ensure_io_threads() -> None:
    """Lift pyarrow's IO thread pool above its 8-thread default, once per process.

    A wide object-store read is otherwise throttled to ~8 concurrent GETs, so a
    many-small-files scan can't saturate the link. Idempotent/cached; a no-op if the pool
    is already wider. `BATCHER_IO_THREADS` overrides the target.

    The target scales with the cores this process may use rather than sitting at a constant.
    A dense GPU node reads from object storage over a link two orders of magnitude faster than
    the small VM the old constant was chosen on, and 32 concurrent GETs leave most of it idle
    — while the same 32 on a four-core container are more connections than it can service.
    Both are the same mistake, made in opposite directions by one number."""
    from batcher._internal.hardware import available_cpu_count

    override = env_int("BATCHER_IO_THREADS", -1)
    if override >= 0:
        target = max(8, override)
    else:
        scaled = _IO_THREADS_PER_CORE * available_cpu_count()
        target = max(_IO_THREADS_FLOOR, min(_IO_THREADS_CEILING, scaled))
    if pa.io_thread_count() < target:
        pa.set_io_thread_count(target)
    cap_arrow_cpu_threads()


def cap_arrow_cpu_threads() -> None:
    """Cap pyarrow's CPU thread pool to the cores this process may actually use.

    pyarrow sizes its compute/decode pool to `os.cpu_count()` (host cores), so under a
    cgroup CPU quota (a Kubernetes/Ray pod) its kernels over-subscribe cores the container
    never gets, thrashing the scheduler. Only ever *lowers* the count. Result-invariant."""
    from batcher._internal.hardware import available_cpu_count

    usable = available_cpu_count()
    if pa.cpu_count() > usable:
        pa.set_cpu_count(usable)


class LocalFileSystem(_ArrowFileSystem):
    """The local filesystem (``pyarrow.fs.LocalFileSystem``), kept as a named type for
    callers/tests that construct it directly."""

    __slots__ = ()

    def __init__(self) -> None:
        super().__init__(pafs.LocalFileSystem(), "", atomic_rename=True)


def local_path(path: str) -> str:
    """Strip any ``file:`` scheme from `path`, leaving the plain filesystem path.

    Args:
        path: A local path, with or without a ``file:`` scheme.

    Returns:
        The path a local filesystem API can open.

    Examples:
        .. doctest::

            >>> from batcher.io.filesystem import local_path
            >>> local_path("file:///tmp/x"), local_path("file:/tmp/x"), local_path("/tmp/x")
            ('/tmp/x', '/tmp/x', '/tmp/x')
    """
    return path[len(_local_prefix(path)) :]


def _local_prefix(path: str) -> str:
    """The ``file:`` prefix to strip for a local path (``""`` for a bare path).

    Both RFC 8089 spellings count. ``file:///tmp/x`` carries an empty authority;
    ``file:/tmp/x`` omits the authority entirely, and that second form is not an
    exotic one — it is what ``java.net.URI`` normalizes to, so it is what Hadoop's
    `Path`, a Spark listing, and every Java-stack log and manifest print. Recognizing
    only ``file://`` meant pasting a path out of a Spark job rejected it, from inside
    pyarrow (``Expected a local filesystem path, got a URI``) rather than from here.

    A prefix is claimed only when a ``/`` follows, so a *relative* path that merely
    contains a colon is still read as the filename it is.
    """
    if path.startswith("file://"):
        return "file://"
    return "file:" if path.startswith("file:/") else ""


def resolve_filesystem(
    path: str,
    *,
    filesystem: Any = None,
    storage_options: dict[str, str] | None = None,
) -> FileSystem:
    """Return the `pyarrow.fs`-backed façade for `path`, dispatching on its scheme.

    Local and ``file://`` paths use the local filesystem; ``s3``/``gs``/``hdfs``/
    ``abfs``/… are constructed by `pyarrow.fs.FileSystem.from_uri` (credentials,
    region, and on-prem ``endpoint_override`` come from the URI query string or the
    environment); an unknown scheme falls back to an fsspec backend wrapped behind the
    same `pyarrow.fs` interface, so third-party backends work with no code change.

    `filesystem` accepts an already-constructed filesystem — a `pyarrow.fs.FileSystem`,
    a `pyarrow.fs.PyFileSystem`, or an **fsspec** filesystem instance — and uses it
    verbatim. This is the "bring your own filesystem" path: a user who has already built
    an `S3FileSystem` with a custom retry strategy, or holds an authenticated fsspec
    handle, hands it in rather than re-expressing it as a URI. It wins over
    `storage_options`.

    `storage_options` is the portable credential dict every other engine speaks (fsspec,
    delta-rs, Polars, pandas): keys like ``key``/``secret``/``endpoint_url`` for S3,
    ``token`` for GCS, ``account_name``/``account_key`` for Azure. It is applied to the
    native backend, so a boto/gcsfs/adlfs-style config works without threading each value
    into the URI. Unlike a live `filesystem` object it is a plain dict, so it survives to a
    distributed worker unchanged — which is why the file sources thread *this*, not the
    handle, onto their splits.
    """
    if filesystem is not None:
        return _wrap_user_filesystem(path, filesystem)
    scheme = _scheme(path)
    if scheme in ("", "file") and not storage_options:
        prefix = _local_prefix(path)
        return _ArrowFileSystem(pafs.LocalFileSystem(), prefix, atomic_rename=True)
    # Cache the resolved object-store filesystem per (scheme, authority, query-options): every
    # `from_uri` re-walks the credential chain (an IMDS round-trip on S3) and opens a fresh
    # connection pool, and the scan path resolves a filesystem *per split / footer / open* —
    # precisely the many-small-files tax. The FS is stateless/thread-safe and identical for
    # every object key in the same bucket + config, so it is safe to memoize (the native store
    # cache does the same). The object *path* is dropped from the key so all keys share one FS.
    base, query = split_query(path)
    if not query and scheme in ("http", "https"):
        # A web URL has no wildcards: its query is part of the address whatever it looks like.
        base, _, rest = path.partition("?")
        query = f"?{rest}" if rest else ""
    authority = base.split("://", 1)[1].split("/", 1)[0] if "://" in base else ""
    reduced = f"{scheme}://{authority}{query}"
    # A dict is unhashable and would defeat the lru_cache, so it is folded into a hashable
    # tuple rather than dropping the cache — a scan still resolves the FS once, not per
    # split. Sorted so option order never splits the cache.
    options = tuple(sorted(storage_options.items())) if storage_options else ()
    # Secret references are resolved before the memo, so it is keyed on what they hold now.
    # Keyed on the reference, a rotated token was never re-read: a long-lived worker went on
    # using the expired one until it restarted.
    return _resolve_uri_fs(reduced, tuple(_resolved_options(options)))


def _wrap_user_filesystem(path: str, filesystem: Any) -> FileSystem:
    """Wrap a user-provided filesystem in the façade, so the rest of IO is unchanged.

    Accepts a native `pyarrow.fs.FileSystem`/`PyFileSystem` directly, and an fsspec
    filesystem instance via pyarrow's `FSSpecHandler`. The prefix is derived the same way
    the string paths' is — object stores strip the scheme, so the caller keeps passing full
    URIs and the façade maps them to in-store paths.
    """
    if isinstance(filesystem, pafs.FileSystem):
        fs = filesystem
    else:
        # Duck-typed fsspec: anything with `_strip_protocol` is an fsspec AbstractFileSystem.
        try:
            from pyarrow.fs import FSSpecHandler, PyFileSystem
        except ImportError as exc:  # pragma: no cover - pyarrow always ships these
            raise IOError("wrapping an fsspec filesystem needs pyarrow's FSSpecHandler") from exc
        if not hasattr(filesystem, "_strip_protocol"):
            raise IOError(
                "filesystem= must be a pyarrow.fs.FileSystem or an fsspec filesystem "
                f"instance, got {type(filesystem).__name__}"
            )
        fs = PyFileSystem(FSSpecHandler(filesystem))
    scheme = _scheme(path)
    prefix = f"{scheme}://" if scheme not in ("", "file") else _local_prefix(path)
    is_object_store = _SCHEME_ALIASES.get(scheme, scheme) in _OBJECT_STORE_SCHEMES
    return _ArrowFileSystem(
        fs, prefix, atomic_rename=not is_object_store, cacheable=is_object_store
    )


def _resolved_options(options: tuple[tuple[str, object], ...]) -> list[tuple[str, object]]:
    """Resolve any ``env:``/``file:``/``cmd:`` references in a `storage_options` set.

    Resolution happens on the machine building the filesystem, which on a distributed read is
    the worker. That keeps a secret key out of the `storage_options` dict that rides the split
    — only the reference travels — the same discipline the crypto-key and connector-credential
    paths already use.

    A non-string value passes through untouched. `storage_options` is the fsspec vocabulary and
    it is not all strings: `anon=False`, `use_ssl=True` and `default_block_size=0` are ordinary
    entries, and coercing a falsey one to `""` — which is what resolving every value did — turned
    them into something the backend reads differently or not at all.
    """
    from batcher.io.credentials import resolve_secret

    return [
        (k, (resolve_secret(v, what=f"storage option {k}") or "") if isinstance(v, str) else v)
        for k, v in options
    ]


# Concurrent remote reads Batcher issues before pyarrow's own IO pool becomes the ceiling.
#
# Matches `io._concurrent._CONCURRENCY`, which is the width the blob and footer readers
# actually fan out to; there is no point asking pyarrow for more threads than the engine ever
# has requests in flight, and no point asking for fewer than it does.
_ARROW_IO_THREADS = 64


def _raise_arrow_io_threads() -> None:
    """Lift pyarrow's global IO thread pool to [`_ARROW_IO_THREADS`], once, on first remote use.

    **pyarrow defaults this pool to 8 threads, and it is the ceiling on every remote read the
    engine makes** — `io._concurrent.read_each_file` fans 64 blob reads across a
    `ThreadPoolExecutor`, and all 64 then queue behind 8 threads inside
    `S3FileSystem.open_input_file`. The engine's own concurrency knob therefore did nothing:
    raising `BATCHER_FOOTER_CONCURRENCY` from 64 to 1024 moved a 1,000-image S3 read by less
    than 5 %, because the requests were never the bound.

    Measured on the benchmark's `profile-pictures` corpus, 1,000 JPEGs read from S3 through
    `read.images(...).collect()`:

    | pyarrow IO threads | 8 (default) | 64 | 256 |
    |---|---:|---:|---:|
    | ms | 1,467 | **603** | 596 |

    2.4x, and it takes the same read from behind Daft's native object-store client (694 ms) to
    ahead of it. 64 captures essentially all of it, which is what makes the number the engine's
    own fan-out width rather than a tuned constant.

    Three things about *how* it is applied, each deliberate:

    * **On first remote resolution, not at import.** The pool is process-global and shared with
      everything else in the interpreter, so a local-only session — or a process that merely
      imports `batcher` — is left exactly as it was.
    * **Only upwards.** A caller who has already asked for more keeps it; this raises a default
      that is wrong for a server, it does not impose a policy.
    * **Never over an explicit `ARROW_IO_THREADS`.** That variable is pyarrow's own way to set
      the pool, so a deployment that has tuned it has said what it wants.
    """
    if os.environ.get("ARROW_IO_THREADS"):
        return
    try:
        if pa.io_thread_count() < _ARROW_IO_THREADS:
            pa.set_io_thread_count(_ARROW_IO_THREADS)
    except Exception:  # pragma: no cover - a pyarrow build without a settable pool
        pass


@functools.lru_cache(maxsize=128)
def _resolve_uri_fs(uri: str, options: tuple[tuple[str, object], ...] = ()) -> FileSystem:
    """Build (once, cached) the `pyarrow.fs` façade for an object-store `uri` reduced to
    `scheme://authority?query` (see `resolve_filesystem`).

    `options` is the caller's `storage_options`, sorted into a hashable tuple with any secret
    references already resolved. It
    reaches the two backends by different routes and that difference is the point: a native
    pyarrow backend is configured through the URI query, while an fsspec backend takes
    **keyword arguments** and would read a folded query as part of the object key. Folding for
    both is what silently dropped every credential on every fsspec-backed scheme — Alibaba
    OSS, Tencent COS, Huawei OBS, Swift, lakeFS, and any in-house backend — so a read with
    correct keys failed as though it had none."""
    # Every object-store filesystem in the process comes through here, exactly once per
    # (scheme, authority, options), so this is where the engine first commits to remote I/O —
    # and the one place to lift pyarrow's 8-thread ceiling on it. See `_raise_arrow_io_threads`.
    _raise_arrow_io_threads()
    scheme = _scheme(uri)
    # Canonicalize BEFORE `from_uri`, not after. `s3a://` (the Hadoop spelling) and
    # `gcs://` name backends pyarrow implements natively but does not answer to under
    # those aliases, so asking it first and aliasing only in the failure path meant every
    # Hadoop-ecosystem URI silently took the slower fsspec route — correct results, quietly
    # worse, with nothing to indicate it.
    canonical_uri = uri
    canonical_scheme = _SCHEME_ALIASES.get(scheme, scheme)
    if canonical_scheme != scheme:
        canonical_uri = f"{canonical_scheme}{uri[len(scheme) :]}"
    native_uri = _with_query(canonical_uri, list(options))
    try:
        fs, in_path = pafs.FileSystem.from_uri(native_uri)
    except (ValueError, OSError, pa.ArrowInvalid, pa.ArrowNotImplementedError) as e:
        # "Scheme not implemented natively" (→ fsspec) vs "implemented, but you passed an
        # option it does not take". Both arrive as ArrowInvalid; falling back on the second
        # is harmful, because the fsspec path keeps the query string (`strip_query=False`,
        # for presigned URLs) so a rejected `?anonymous=true` becomes part of the KEY —
        # surfacing a config mistake as `NoSuchKey` on a path nobody asked for.
        if "query parameter" in str(e):
            # `from_uri` takes a narrow option set, but the `S3FileSystem` *constructor*
            # takes the ones an on-prem store actually needs — explicit keys, `anonymous`,
            # `force_virtual_addressing` (path- vs virtual-hosted style), timeouts, a proxy.
            # Build it directly rather than refusing: refusing left Ceph-behind-a-proxy and
            # path-style-only deployments with no in-URI escape hatch at all.
            if canonical_scheme == "s3":
                return _s3_with_options(native_uri, scheme=scheme)
            raise IOError(f"unsupported option in {scheme}:// URI: {e}") from e
        # A scheme pyarrow.fs doesn't implement natively → fsspec fallback. The *original*
        # URI, without the options folded in: fsspec takes them as keyword arguments, and a
        # folded query would become part of the object key it asks for.
        return _fsspec_backed(scheme, uri, dict(options))
    if canonical_scheme == "s3" and _rebuildable(native_uri):
        # Rebuilt with the retry budget this engine's fan-out needs (`from_uri` takes none),
        # in the region `from_uri` just looked up for the bucket.
        return _s3_with_options(native_uri, scheme=scheme, region=fs.region, ambient=not options)
    path = uri
    # The prefix is `scheme://authority`; compute it from the path with any `?query`
    # (config like endpoint_override) removed, since pyarrow's in_path excludes both.
    # `from_uri` also strips a trailing slash from `in_path` (``…/dir/`` → ``…/dir``),
    # so subtracting `len(in_path)` from the *un*-trimmed base mis-slices the prefix by
    # the slash (``s3://`` → ``s3://r``) and every later `_p()` drops a real character.
    # Strip the trailing slash off `base` before the suffix math so the two align.
    base = path.split("?", 1)[0]
    trimmed = base.rstrip("/")
    if in_path and trimmed.endswith(in_path):
        # The common shape: the backend's path is a suffix of the URI.
        prefix, root = trimmed[: len(trimmed) - len(in_path)], ""
    else:
        # Azure: `in_path` (``container/key``) is not a suffix of
        # ``abfs://container@account…/key``, so no suffix arithmetic can recover it — the
        # old `len()` subtraction sliced mid-hostname and sent every read, list, and WRITE
        # to a wrong container/key. Split at the authority and let the backend say what it
        # prepends. `rstrip` because `from_uri` reports a bare authority as ``container/``
        # and the URL path already starts with "/".
        prefix, urlpath = _split_authority(trimmed)
        root = (in_path[: len(in_path) - len(urlpath)] if urlpath else in_path).rstrip("/")
    canonical = _SCHEME_ALIASES.get(scheme, scheme)
    is_object_store = canonical in _OBJECT_STORE_SCHEMES
    return _ArrowFileSystem(
        fs,
        prefix,
        atomic_rename=not is_object_store,
        cacheable=is_object_store,
        root=root,
        ambient_credentials=not options and "?" not in uri,
    )


def _with_query(uri: str, options: list[tuple[str, object]]) -> str:
    """Fold `storage_options` into a URI's query string, for the backends configured that way.

    `pyarrow.fs.FileSystem.from_uri` and the `S3FileSystem` builder both read their
    configuration out of the query, so this is how a dict-carried option and a URI-carried one
    become the same thing. Values are percent-encoded: a secret key routinely contains `&`,
    `+` or `/`, and an unencoded one truncates the query at the first separator — which
    presents as an authentication failure with a perfectly correct key.
    """
    if not options:
        return uri
    from urllib.parse import quote

    extra = "&".join(f"{k}={quote(str(v), safe='')}" for k, v in options)
    return f"{uri}{'&' if '?' in uri else '?'}{extra}"


def _split_authority(uri: str) -> tuple[str, str]:
    """Split ``scheme://authority/path`` into its ``scheme://authority`` and ``/path``.

    Returns the whole URI and ``""`` when there is no path component, so the caller's
    suffix arithmetic degenerates safely rather than slicing into the authority."""
    marker = uri.find("://")
    if marker < 0:
        return uri, ""
    slash = uri.find("/", marker + 3)
    return (uri, "") if slash < 0 else (uri[:slash], uri[slash:])


def canonical_path(path: str) -> str:
    """Return the one spelling of `path` that every equivalent spelling maps to.

    The same object has many URIs. ``s3a://`` is the Hadoop spelling of ``s3://``,
    ``S3://`` differs only in case, ``bucket//key`` and ``bucket/./key`` and
    ``bucket/tmp/../key`` all name ``bucket/key``, and a trailing slash names the same
    directory as no trailing slash. Anything that keys on the *string* — a governance
    policy, a cache entry, a residency rule — treats those as different objects unless
    something folds them together first.

    That is a correctness problem for a cache and a security problem for a policy: a
    rule written about ``s3://vault/pii.parquet`` does not fire on a read of
    ``s3a://vault/pii.parquet``, so the alias is a bypass. This is the single function
    that decides the answer, so the reader and the policy cannot disagree about it.

    Only the scheme and the path shape are normalized. The authority — bucket, account,
    container, and any ``user@host`` — is left byte-for-byte alone: case *is* significant
    in an S3 key and in an ABFS container, and folding it would merge two real objects.

    Examples:
        .. doctest::

            >>> from batcher.io.filesystem import canonical_path
            >>> canonical_path("s3a://vault/pii.parquet")
            's3://vault/pii.parquet'
            >>> canonical_path("S3://vault//a/./b/../pii.parquet")
            's3://vault/a/pii.parquet'
            >>> canonical_path("/data/customers/")
            '/data/customers'

    Args:
        path: A local path or a URI, in any accepted spelling.

    Returns:
        The canonical spelling. A non-string, or a string with no scheme and no path
        shape to fold, is returned unchanged.
    """
    if not isinstance(path, str) or not path:
        return path
    scheme, sep, _ = path.partition("://")
    if not sep:
        # A local path. `normpath` folds `//`, `.` and `..`, and drops a trailing
        # slash — but it also rewrites "" to "." and "" is what an ungovernable
        # source is named, so preserve the empty answer rather than inventing a name.
        return os.path.normpath(path) if path else path
    lowered = scheme.lower()
    canonical_scheme = _SCHEME_ALIASES.get(lowered, lowered)
    rest = path[len(scheme) :]
    authority, tail = _split_authority(f"{canonical_scheme}{rest}")
    if not tail:
        return authority
    # posixpath, not os.path: an object-store key is always `/`-separated regardless of
    # the platform the query runs on, so the local separator must not leak into a name a
    # policy is matched against. The leading run of slashes is collapsed first because
    # POSIX leaves a *two*-slash prefix implementation-defined and `normpath` preserves
    # it — so `s3://b//key` would survive as a second spelling of `s3://b/key`.
    folded = posixpath.normpath("/" + tail.lstrip("/"))
    return authority if folded == "/" else f"{authority}{folded}"


#: Query options `S3FileSystem.__init__` accepts, with the coercion each needs. Anything
#: outside this set is rejected by name so a typo is not silently ignored by the builder.
_S3_BOOL_OPTS = ("anonymous", "force_virtual_addressing", "background_writes")
_S3_INT_OPTS = ("connect_timeout", "request_timeout")

#: Attempts a throttled S3 request gets before the read fails. pyarrow's default is three,
#: chosen against a client opening a handful of connections; this engine opens as many as the
#: machine can drive — up to 256 concurrent GETs on a dense node — and a store's answer to that
#: is `503 SlowDown`, which is not a failure but a request to wait. Three attempts turns a
#: throttle into a failed query on exactly the scans worth running on such a machine.
#:
#: Raised rather than made unbounded: a store that is genuinely down should still fail the
#: query rather than retry it for minutes. `retry_max_attempts` in the URI overrides it, in
#: both directions.
_S3_DEFAULT_RETRY_ATTEMPTS = 8
_S3_STR_OPTS = (
    "access_key",
    "secret_key",
    "session_token",
    "role_arn",
    "session_name",
    "external_id",
    "region",
    "scheme",
    "endpoint_override",
)


def _rebuildable(uri: str) -> bool:
    """Whether `_s3_with_options` can express everything `from_uri` read for `uri`.

    An endpoint from the environment, or an option only `from_uri` knows, stays with the
    filesystem it already built: losing either would address a different store.
    """
    from urllib.parse import parse_qsl, urlsplit

    known = (*_S3_BOOL_OPTS, *_S3_INT_OPTS, *_S3_STR_OPTS)
    if os.environ.get("AWS_ENDPOINT_URL") or os.environ.get("AWS_ENDPOINT_URL_S3"):
        return False
    return all(key in known for key, _ in parse_qsl(urlsplit(uri).query))


def _s3_with_options(
    uri: str, *, scheme: str = "s3", region: str | None = None, ambient: bool = False
) -> FileSystem:
    """An `S3FileSystem` built from the URI query, for options `from_uri` will not take.

    The on-prem escape hatch: MinIO and Ceph RGW commonly need path-style addressing
    (``force_virtual_addressing=false``), a plain-HTTP endpoint, explicit keys, or a
    longer timeout — none of which `from_uri` accepts. An unknown option is an error
    naming the option, because `S3FileSystem` would otherwise ignore it silently and the
    user would debug a connection that quietly used none of their settings.

    Every filesystem built here also gets a retry budget sized for the fan-out this engine
    actually opens (`_S3_DEFAULT_RETRY_ATTEMPTS`), overridable with ``retry_max_attempts``.

    `scheme` is how the caller spells it (`s3a` paths stay `s3a` paths), and `region` is used
    when the URI names none. `ambient` says the caller passed no options, so
    with no query either the filesystem rests on the environment's credentials alone."""
    from urllib.parse import parse_qsl, urlsplit

    parts = urlsplit(uri)
    opts: dict[str, object] = {"region": region} if region else {}
    attempts = _S3_DEFAULT_RETRY_ATTEMPTS
    for key, value in parse_qsl(parts.query):
        if key == "retry_max_attempts":
            attempts = max(1, int(value))
        elif key in _S3_BOOL_OPTS:
            opts[key] = truthy(value)
        elif key in _S3_INT_OPTS:
            opts[key] = int(value)
        elif key in _S3_STR_OPTS:
            opts[key] = value
        else:
            raise IOError(
                f"unknown s3:// option {key!r}. Supported: retry_max_attempts, "
                f"{', '.join(sorted(_S3_BOOL_OPTS + _S3_INT_OPTS + _S3_STR_OPTS))}"
            )
    opts["retry_strategy"] = pafs.AwsStandardS3RetryStrategy(max_attempts=attempts)
    try:
        fs = pafs.S3FileSystem(**opts)
    except (ValueError, OSError, pa.ArrowInvalid) as exc:
        raise IOError(f"cannot open s3:// storage with the given options: {exc}") from exc
    # A directly-constructed S3FileSystem addresses objects as `bucket/key`, so the mapping
    # is the plain `s3://` prefix strip — the same shape `from_uri` produces.
    return _ArrowFileSystem(
        fs,
        f"{scheme}://",
        atomic_rename=False,
        cacheable=True,
        ambient_credentials=ambient and not parts.query,
    )


def _fsspec_backed(scheme: str, path: str, options: dict[str, str] | None = None) -> FileSystem:
    """Wrap an fsspec backend behind the `pyarrow.fs` interface (the escape hatch for
    schemes pyarrow does not implement natively).

    `options` is the caller's `storage_options`, passed through as fsspec keyword arguments.
    That is the vocabulary fsspec, delta-rs, Polars and pandas all already speak — `key`,
    `secret`, `endpoint_url`, `token`, `account_name` — so a credential set that works with
    any of them works here unchanged, which is the whole point of the dict form.
    """
    try:
        import fsspec
        from pyarrow.fs import FSSpecHandler, PyFileSystem
    except ImportError as exc:
        raise IOError(
            f"reading {scheme}:// paths needs the cloud extra: pip install 'batcher-engine[cloud]'"
        ) from exc
    protocol = _SCHEME_ALIASES.get(scheme, scheme)
    try:
        fsspec_fs = fsspec.filesystem(protocol, **(options or {}))
    except TypeError as exc:
        # An option this backend does not take. Named rather than swallowed, because fsspec
        # rejects it by signature and the alternative is a connection that quietly used none
        # of the caller's settings.
        raise IOError(
            f"{scheme}:// storage does not accept one of the given storage_options: {exc}"
        ) from exc
    except ImportError as exc:
        # fsspec knows the protocol but its driver package is absent. Name the driver, not
        # the `[cloud]` extra — that extra carries s3fs/gcsfs/adlfs, and a scheme outside
        # those (an in-house or third-party backend) is not fixed by installing it.
        raise IOError(
            f"reading {scheme}:// paths needs the fsspec driver for '{protocol}': {exc}"
        ) from exc
    except (ValueError, OSError) as exc:
        # Two very different failures share these types, and conflating them sends the user
        # the wrong way. Only "Protocol not known" means the scheme is unimplemented —
        # `wasb://`/`wasbs://` (legacy Azure Blob) land there. Everything else is a backend
        # that exists but could not be constructed: adlfs raising ValueError because no
        # Azure credentials were supplied, or the HDFS driver raising OSError because it
        # cannot load libjvm. Reporting either of those as "unsupported scheme" would send
        # someone hunting for a missing feature instead of fixing their credentials or JVM,
        # so pass the backend's own message through untouched.
        if "protocol not known" not in str(exc).lower():
            raise IOError(f"cannot open {scheme}:// storage: {exc}") from exc
        hint = (
            " — for legacy Azure Blob URIs use the current abfs:// / abfss:// spelling"
            if protocol in ("wasb", "wasbs")
            else ""
        )
        raise IOError(f"unsupported storage scheme {scheme}://: {exc}{hint}") from exc
    fs = PyFileSystem(FSSpecHandler(fsspec_fs))
    # The in-filesystem path is whatever fsspec's `_strip_protocol` produces — object
    # stores strip the scheme ("bucket/key"), but HTTP(S) keep the whole URL. Derive
    # the prefix from that so listing/globbing line up with the paths fsspec returns,
    # and keep the query (presigned-URL signatures live there) by not stripping it.
    stripped = fsspec_fs._strip_protocol(path)
    prefix = path[: len(path) - len(stripped)] if path.endswith(stripped) else ""
    return _ArrowFileSystem(
        fs, prefix, atomic_rename=protocol not in _OBJECT_STORE_SCHEMES, strip_query=False
    )


def prune_empty_dirs(fs: FileSystem, root: str) -> None:
    """Remove directories under `root` that a rewrite emptied, deepest first.

    Rewriting a table from one partitioning to another deletes the stale data files but
    leaves their ``dt=x`` directories standing, so the tree then advertises two partition
    schemes at once and nothing reading the layout can say what the table is partitioned
    by. `root` itself is never a candidate — the output directory must survive its own
    rewrite even if the result is empty.

    Args:
        fs: The filesystem to prune on.
        root: The output root whose *children* are examined.

    Examples:
        .. doctest::

            >>> import tempfile, os
            >>> from batcher.io.filesystem import prune_empty_dirs, resolve_filesystem
            >>> root = tempfile.mkdtemp()
            >>> os.makedirs(os.path.join(root, "dt=x"))
            >>> prune_empty_dirs(resolve_filesystem(root), root)
            >>> os.listdir(root)
            []
    """
    import contextlib

    # Best-effort: the data is already durable by the time this runs, so a filesystem that
    # refuses to list or delete a directory (a read-only mount, a store with no directory
    # concept) must not turn a finished write into a failure.
    with contextlib.suppress(Exception):
        for child in fs.list_dirs(root):
            prune_empty_dirs(fs, child)
            fs.remove_empty_dir(child)


def require_success_marker(path: str) -> None:
    """Raise unless `path` is a single file or a directory marked as completely written.

    Every data file is published atomically, so none is ever half-written — but a run that
    died at 90% leaves a directory of *valid* files that reads back cleanly and silently
    short. That is the one failure per-file atomicity cannot cover, which is why
    `FileSink.commit` publishes a ``_SUCCESS`` marker only after every shard's manifest has
    been merged. This is the half that reads it.

    Checked on the path rather than inside a reader, so it composes with whichever reader
    the format and layout resolve to.

    Args:
        path: The location about to be read.

    Raises:
        IOError: If `path` is a directory with no ``_SUCCESS`` marker.

    Examples:
        .. doctest::

            >>> import tempfile
            >>> from batcher.io.filesystem import require_success_marker
            >>> require_success_marker(tempfile.mkdtemp() + "/never-written.parquet")
    """
    fs = resolve_filesystem(path)
    if not fs.is_dir(path):
        return  # a single file is complete or absent; there is nothing to mark
    if fs.exists(f"{path.rstrip('/')}/_SUCCESS"):
        return
    raise IOError(
        f"{path!r} has no _SUCCESS marker, so the write that produced it did not finish "
        "(or was not written by a job that marks completion). Reading it would return "
        "however many files exist, silently short. Re-run the producing job, or drop "
        "require_success=True to read it as-is."
    )
