"""Camera frames for the steps of a demonstration, decoded from the episode's video files.

A demonstration keeps its images in video, one file per camera, so a training step needs one
frame out of the middle of each. Decoding a file once per step is what makes that slow. Here
the steps of a batch are grouped by file and read in time order, so neighbouring steps share
one pass through the video.

The decode is a Python loop over PyAV, outside the engine, for the reason
`batcher.ml.decode.video` gives: the engine only carries a video codec when it is built with
one. FFmpeg does the work and releases the GIL, so segments decode in parallel.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa

from batcher._internal.errors import FormatError, PlanError
from batcher._internal.hardware import available_cpu_count
from batcher._internal.optional import require
from batcher.io.filesystem import resolve_filesystem
from batcher.io.formats.ml.tensor import as_tensor_column, tensor_type

if TYPE_CHECKING:
    from batcher.api.dataset.frame import Dataset

__all__ = ["decode_frames"]

#: Seconds between two wanted frames past which seeking beats decoding what lies between.
_SEEK_GAP = 1.0
#: Frames a seek has to save before it is worth making inside an open file.
_SEEK_FRAMES = 8
#: Frames one task decodes, so that a file many steps share still spreads over the cores.
_SEGMENT = 32


def decode_frames(
    ds: Dataset,
    cameras: str | Sequence[str],
    *,
    size: tuple[int, int],
    window: int | None = None,
    tolerance: float | None = None,
    batch_size: int = 64,
    decode_concurrency: int | None = None,
    storage_options: dict[str, str] | None = None,
) -> Dataset:
    """Replace each camera's ``{path, timestamp}`` with the decoded frame at that moment.

    Takes the camera columns `bt.read.lerobot` returns. Each becomes a ``(height, width, 3)``
    uint8 RGB tensor. A camera that `delta_windows` turned into a list of moments becomes
    one ``(window, height, width, 3)`` tensor, which is a policy's image history.

    The frame is the one nearest the timestamp. A step whose nearest frame is further away than
    `tolerance` is an error rather than a wrong image, because a video that has drifted from its
    states trains a policy on mismatched pairs without any other sign.

    Decoding is cheapest when steps of one episode arrive together. Shuffle episodes, or use the
    loader's shuffle buffer after this step, rather than shuffling every row before it.

    Args:
        ds: The steps, one row each.
        cameras: The camera column, or several.
        size: The ``(height, width)`` each frame is resized to.
        window: How many moments each row holds, for a camera that is a list of them. Needed there
            because the length of a list is not part of its type.
        tolerance: The furthest, in seconds, a frame may be from its timestamp. ``None`` allows
            half the gap between two frames of that video.
        batch_size: Steps decoded at a time, by each of the workers `map_batches` runs. A batch
            holds every camera's pixels, so this bounds memory.
        decode_concurrency: Segments decoded at once. ``None`` uses every available core.
        storage_options: Credentials for videos on an object store.

    Returns:
        The dataset with each camera column holding pixels. A null camera stays null.

    Raises:
        PlanError: If a camera is not a column of ``{path, timestamp}``, `size` is not positive, or
            `window` is missing for a camera that is a list. Also while running, if a list does not
            hold `window` moments, or a moment has no path or no timestamp.
        FormatError: While running, if a video has no frame close enough to a timestamp, or cannot
            say when its frames are shown.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.robotics import decode_frames
            >>> steps = bt.read.lerobot("s3://bucket/pusht")  # doctest: +SKIP
            >>> images = decode_frames(  # doctest: +SKIP
            ...     steps, "observation.images.top", size=(224, 224)
            ... )
    """
    names = [cameras] if isinstance(cameras, str) else list(cameras)
    height, width = (int(v) for v in size)
    if not names or height < 1 or width < 1 or batch_size < 1:
        raise PlanError("decode_frames() needs a camera, a positive size and a positive batch_size")
    schema = ds.schema
    for name in names:
        if name not in schema.names or not _is_camera(schema.field(name).type):
            raise PlanError(f"{name!r} is not a camera column of {{path, timestamp}}")
    shapes = {}
    for name in names:
        listed = not pa.types.is_struct(schema.field(name).type)
        if listed and (window is None or window < 1):
            raise PlanError(f"{name!r} holds a list of moments; pass window= with how many")
        shapes[name] = (window, height, width, 3) if listed else (height, width, 3)
    fields = [
        pa.field(f.name, tensor_type(pa.uint8(), shapes[f.name])) if f.name in shapes else f
        for f in schema
    ]

    def decode(batch: pa.RecordBatch) -> pa.RecordBatch:
        # Counted here, because on a cluster this is not the machine that built the plan.
        workers = decode_concurrency or available_cpu_count()
        columns = {
            name: _decode_column(batch.column(name), shape, tolerance, workers, storage_options)
            for name, shape in shapes.items()
        }
        arrays = [columns.get(n, batch.column(i)) for i, n in enumerate(batch.schema.names)]
        return pa.RecordBatch.from_arrays(arrays, names=batch.schema.names)

    return ds.map_batches(
        decode,
        batch_size=batch_size,
        preserves_columns=[c for c in schema.names if c not in names],
        output_columns=pa.schema(fields, schema.metadata),
    )


def _is_camera(kind: pa.DataType) -> bool:
    if pa.types.is_list(kind) or pa.types.is_large_list(kind) or pa.types.is_fixed_size_list(kind):
        kind = kind.value_type
    return pa.types.is_struct(kind) and {f.name for f in kind} >= {"path", "timestamp"}


def _decode_column(
    column: pa.Array,
    shape: tuple[int, ...],
    tolerance: float | None,
    workers: int,
    storage: dict[str, str] | None,
) -> pa.Array:
    """The pixels for one camera column, one tensor per row."""
    present = np.asarray(column.is_valid())
    if not pa.types.is_struct(column.type):
        window = shape[0]
        lengths = set(column.value_lengths().drop_null().to_pylist())
        if lengths - {window}:
            raise PlanError(f"window={window}, but rows hold {sorted(lengths)} moments")
        moments = column.flatten()
        # A window with a hole in it has no complete tensor, so the row is null.
        whole = np.asarray(moments.is_valid()).reshape(-1, window).all(axis=1)
        moments = moments.take(pa.array(np.flatnonzero(np.repeat(whole, window))))
        present[present] = whole
    else:
        moments = column.drop_null()
    paths = moments.field("path")
    times = np.asarray(moments.field("timestamp").cast(pa.float64()), dtype=np.float64)
    if paths.null_count or np.isnan(times).any():
        raise PlanError("a camera has a frame with no path or no timestamp")

    per_row = int(np.prod(shape))
    out = np.zeros((len(column), per_row), dtype=np.uint8)
    decoded = np.empty((len(moments), *shape[-3:]), dtype=np.uint8)
    jobs = list(_segments(np.asarray(paths.to_pylist(), dtype=object), times))

    def run(job: tuple[str, np.ndarray]) -> None:
        path, rows = job
        _decode_segment(path, times[rows], decoded, rows, tolerance, storage)

    if len(jobs) == 1 or workers == 1:
        for job in jobs:
            run(job)
    else:
        with ThreadPoolExecutor(min(workers, max(len(jobs), 1))) as pool:
            list(pool.map(run, jobs))
    out[present] = decoded.reshape(-1, per_row)
    storage_array = pa.FixedSizeListArray.from_arrays(
        pa.array(out.reshape(-1)), per_row, mask=pa.array(~present)
    )
    return as_tensor_column(storage_array, shape)


def _segments(paths: np.ndarray, times: np.ndarray) -> Iterator[tuple[str, np.ndarray]]:
    """Runs of rows to decode in one pass: one file, in time order, with no long gap."""
    by_file: dict[str, list[int]] = {}
    for row, path in enumerate(paths):
        by_file.setdefault(path, []).append(row)
    for path, found in by_file.items():
        rows = np.asarray(found)
        rows = rows[np.argsort(times[rows], kind="stable")]
        for near in np.split(rows, np.flatnonzero(np.diff(times[rows]) > _SEEK_GAP) + 1):
            for start in range(0, len(near), _SEGMENT):
                yield path, near[start : start + _SEGMENT]


def _decode_segment(
    path: str,
    wanted: np.ndarray,
    out: np.ndarray,
    rows: np.ndarray,
    tolerance: float | None,
    storage: dict[str, str] | None,
) -> None:
    """Write the frame nearest each of `wanted`, which ascend, to `out` at `rows`."""
    av = require("av", feature="Video decode", provides="PyAV", extra="video")
    height, width = out.shape[1:3]
    fs = resolve_filesystem(path, storage_options=storage)

    @contextmanager
    def opened() -> Iterator[Any]:
        with fs.open(path, "rb") as fh, av.open(fh) as container:
            yield container

    with opened() as container:
        if container.format.name == "mpeg":
            # Several pictures can share one timestamp there, so the nearest is not well defined.
            raise FormatError(f"{path}: an MPEG program stream does not time every frame")
        stream = container.streams.video[0]
        rate = float(stream.average_rate or stream.guessed_rate or 25)
        allowed = 0.5 / rate if tolerance is None else tolerance

        def place(at: int, frame: Any, moment: float) -> None:
            gap = abs(moment - wanted[at])
            # Timestamps are often stored as 32-bit floats, so allow for their rounding.
            if gap > allowed + 1e-6 + 1e-6 * abs(moment):
                raise FormatError(
                    f"{path}: the frame nearest {wanted[at]:.4f} s is {gap:.4f} s away, "
                    f"more than the {allowed:.4f} s allowed"
                )
            small = frame.reformat(width=width, height=height, format="rgb24")
            out[rows[at]] = small.to_ndarray()

        near, keyframes = _SEEK_FRAMES / rate, None
        at = 0
        while at < len(wanted):
            before, before_time, placed = None, 0.0, at
            for frame, now in _frames_from(container, stream, wanted[at], opened):
                while at < len(wanted) and wanted[at] <= now:
                    closer = before is not None and wanted[at] - before_time <= now - wanted[at]
                    place(at, *((before, before_time) if closer else (frame, now)))
                    at += 1
                if at == len(wanted):
                    return
                # Steps in order never get past the first test, so they pay for no lookup.
                if at > placed and wanted[at] - now > near:
                    if keyframes is None:
                        # Not before the first seek, which is when Matroska loads its index.
                        keyframes = _keyframes(stream)
                    ahead = keyframes[: np.searchsorted(keyframes, wanted[at], side="right")]
                    if len(ahead) and ahead[-1] - now > near:
                        break
                placed = at
                before, before_time = frame, now
            else:
                if before is None:
                    raise FormatError(f"{path}: no frame with a timestamp at or after a keyframe")
                for rest in range(at, len(wanted)):
                    place(rest, before, before_time)
                return


def _keyframes(stream: Any) -> np.ndarray:
    """When each keyframe falls, in seconds, or nothing if the file or PyAV does not say."""
    first = stream.start_time or 0
    entries = getattr(stream, "index_entries", None) or ()
    ticks = [e.timestamp for e in entries if e.is_keyframe]
    return (np.asarray(ticks, dtype=np.float64) - first) * float(stream.time_base)


def _frames_from(
    container: Any, stream: Any, moment: float, opened: Callable[[], Any]
) -> Iterator[tuple[Any, float]]:
    """Every frame and its time, starting at or before `moment`.

    A backward seek is meant to land there and does not always: in an HEVC file it can stop at
    the keyframe after, and in a transport stream at the end of the file. So the first frame is
    checked, and the seek repeated from further back. Landing between keyframes is worse, since the
    frames up to the next one decode without complaint from pictures that were never read. Those
    are dropped.
    Some containers cannot seek to their own start, so the last resort is to open the file again.
    """
    base, first = float(stream.time_base), stream.start_time or 0
    back = 0.0
    while moment - back > 0:
        container.seek(first + int((moment - back) / base), stream=stream, backward=True)
        started = False
        for frame, now in _timed(container, stream):
            if not started and not frame.key_frame:
                continue
            if not started and now > moment + 1e-6 * (1.0 + moment):
                break
            started = True
            yield frame, now
        if started:
            return
        back = back * 2 or 1.0
    if not back:
        yield from _from_start(container, stream)
        return
    with opened() as again:
        stream = again.streams.video[0]
        yield from _from_start(again, stream)


def _from_start(container: Any, stream: Any) -> Iterator[tuple[Any, float]]:
    """The whole file, less what a recording that began between keyframes cannot show.

    MPEG-4 Part 2 and its relatives decode those pictures into garbage. H.264 and HEVC drop them,
    and may refresh a picture gradually without ever marking a keyframe, so only they are not held
    to starting at one.
    """
    frames = _timed(container, stream)
    if stream.codec_context.name in ("h264", "hevc"):
        return frames
    return itertools.dropwhile(lambda pair: not pair[0].key_frame, frames)


def _timed(container: Any, stream: Any) -> Iterator[tuple[Any, float]]:
    base, first = float(stream.time_base), stream.start_time or 0
    for frame in container.decode(stream):
        if frame.pts is not None:
            yield frame, (frame.pts - first) * base
