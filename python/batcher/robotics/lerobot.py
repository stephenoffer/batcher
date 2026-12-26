"""Read a LeRobot dataset, the Hugging Face layout robot demonstrations are published in.

A dataset is a directory: `meta/info.json` describing the features, one row per timestep in
Parquet under `data/`, the task descriptions, and one video file per camera. Version 2 keeps
an episode per file. Version 3 packs many episodes into each file and records where each one
starts. Both read to the same relation here, one row per timestep.
"""

from __future__ import annotations

import glob
import json
import string
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from batcher._internal.errors import PlanError, SchemaError
from batcher.io.filesystem import resolve_filesystem
from batcher.plan.expr_ir import Expr, col, lit
from batcher.plan.functions.collection import struct
from batcher.plan.functions.string.building import concat

if TYPE_CHECKING:
    from batcher.api.dataset.frame import Dataset

__all__ = ["read_lerobot"]


def read_lerobot(
    root: str,
    *,
    episodes: Sequence[int] | None = None,
    tasks: bool = True,
    videos: bool = True,
    **options: Any,
) -> Dataset:
    """Read a LeRobot dataset, versions 2 and 3, as one row per timestep.

    The columns are the dataset's own features, such as ``observation.state``, ``action``,
    ``episode_index``, ``frame_index`` and ``timestamp``. ``task`` holds the instruction the
    episode was recorded under. Each camera is a struct of ``path``, its video file, and
    ``timestamp``, the frame's position in that file in seconds. No video is opened, so a
    query over states and actions never pays for the cameras.

    Rows are not promised in any order. Sort by ``index`` for the recorded one.

    Args:
        root: The dataset's directory, local or on an object store.
        episodes: Read only these episodes. ``None`` reads all of them.
        tasks: Add the ``task`` column.
        videos: Add a struct column for each video feature.
        options: Passed to the Parquet reader of the timesteps, such as ``columns``. Name the
            columns an added column is computed from too: ``task_index`` for ``task``, and
            ``episode_index`` and ``timestamp`` for a camera.

    Returns:
        A lazy `Dataset`, one row per timestep.

    Raises:
        SchemaError: If `root` is not a LeRobot dataset, or its version is not supported.

    Examples:
        .. doctest::

            >>> import batcher as bt  # doctest: +SKIP
            >>> from batcher.robotics import action_chunks
            >>> steps = bt.read.lerobot("s3://demos/pusht", episodes=range(50))  # doctest: +SKIP
            >>> train = action_chunks(steps, horizon=16)  # doctest: +SKIP
    """
    from batcher.api.io_namespace import read
    from batcher.api.session import from_pydict

    root = str(root).rstrip("/")
    storage = options.get("storage_options")
    info = _info(root, storage)
    version = str(info.get("codebase_version", ""))
    packed = version.startswith("v3")
    if not packed and not version.startswith("v2"):
        raise SchemaError(f"{root} is LeRobot version {version!r}; versions 2 and 3 are supported")
    wanted = None if episodes is None else sorted({int(e) for e in episodes})
    if wanted is not None and not wanted:
        raise PlanError("episodes is empty; pass None to read every episode")

    # Episodes share files in version 3, so choosing some needs the column even when the caller
    # did not ask for it.
    chosen = options.get("columns")
    hidden = packed and wanted is not None and chosen is not None and "episode_index" not in chosen
    if hidden:
        options["columns"] = [*chosen, "episode_index"]
    if packed or wanted is None:
        steps = read.parquet(f"{glob.escape(root)}/data/*/*.parquet", **options)
    else:
        # An episode is a file here, so the ones not asked for are never listed or opened.
        names = [info["data_path"].format(**_episode_fields(e, info)) for e in wanted]
        files = [glob.escape(f"{root}/{name}") for name in names]
        steps = read.parquet(files, **options)
    if wanted is not None and "episode_index" in steps.columns:
        steps = steps.filter(col("episode_index").is_in(wanted))
    if hidden:
        steps = steps.select(*chosen)

    if tasks and "task_index" in steps.columns and "task" not in steps.columns:
        names = from_pydict(_tasks(root, packed, storage))
        keep = steps.columns
        steps = steps.join(names, on="task_index", how="left").select(*keep, "task")
    cameras = [k for k, f in info["features"].items() if f.get("dtype") == "video"]
    if videos and cameras and {"episode_index", "timestamp"} <= set(steps.columns):
        layout = None
        if packed:
            shared = {} if storage is None else {"storage_options": storage}
            layout = read.parquet(f"{glob.escape(root)}/meta/episodes/*/*.parquet", **shared)
        steps = _with_cameras(steps, root, info, cameras, layout)
    return steps


def _info(root: str, storage: dict[str, str] | None) -> dict[str, Any]:
    fs = resolve_filesystem(root, storage_options=storage)
    try:
        with fs.open(f"{root}/meta/info.json") as fh:
            return json.loads(fh.read())
    except FileNotFoundError as exc:
        raise SchemaError(
            f"{root} is not a LeRobot dataset: no such file as {root}/meta/info.json. "
            "Pass the folder that holds `meta`, `data` and `videos`."
        ) from exc


def _tasks(root: str, packed: bool, storage: dict[str, str] | None) -> dict[str, list]:
    """The task table. It names what a robot was told to do, so it is short by nature."""
    fs = resolve_filesystem(root, storage_options=storage)
    if packed:
        with fs.open(f"{root}/meta/tasks.parquet") as fh:
            table = pq.read_table(fh)
        # Written from a pandas frame indexed by the task text, whose index column keeps
        # whatever name pandas gave it.
        text = next(n for n in table.column_names if n != "task_index")
        return {
            "task_index": table.column("task_index").to_pylist(),
            "task": table.column(text).to_pylist(),
        }
    with fs.open(f"{root}/meta/tasks.jsonl") as fh:
        rows = [json.loads(line) for line in fh.read().splitlines() if line.strip()]
    return {"task_index": [r["task_index"] for r in rows], "task": [r["task"] for r in rows]}


def _episode_fields(episode: int, info: dict[str, Any]) -> dict[str, int]:
    return {"episode_index": episode, "episode_chunk": episode // info["chunks_size"]}


def _with_cameras(
    steps: Dataset, root: str, info: dict[str, Any], cameras: list[str], layout: Dataset | None
) -> Dataset:
    """Add each camera's `{path, timestamp}` struct. `layout` is version 3's episode table."""
    keep = steps.columns
    if layout is not None:
        # Episodes share a file, so a frame's place in it is the episode's start plus its own.
        found = {
            f"__{part}{i}": col(f"videos/{key}/{name}")
            for i, key in enumerate(cameras)
            for part, name in (
                ("chunk", "chunk_index"),
                ("file", "file_index"),
                ("start", "from_timestamp"),
            )
        }
        steps = steps.join(layout.select("episode_index", **found), on="episode_index", how="left")
    columns = {}
    for i, key in enumerate(cameras):
        fields: dict[str, Expr] = {
            "video_key": lit(key),
            "episode_index": col("episode_index"),
            "episode_chunk": (col("episode_index") // lit(info["chunks_size"])),
        }
        at = col("timestamp").cast("float64")
        if layout is not None:
            fields |= {"chunk_index": col(f"__chunk{i}"), "file_index": col(f"__file{i}")}
            at = col(f"__start{i}") + at
        path = concat(lit(f"{root}/"), _formatted(info["video_path"], fields))
        columns[key] = struct(path=path, timestamp=at)
    return steps.with_columns(**columns).select(*keep, *(c for c in cameras if c not in keep))


def _formatted(template: str, fields: dict[str, Expr]) -> Expr:
    """A path template such as ``chunk-{chunk_index:03d}`` as an expression over columns."""
    parts: list[Expr] = []
    for text, name, spec, _ in string.Formatter().parse(template):
        if text:
            parts.append(lit(text))
        if name is None:
            continue
        if name not in fields:
            raise SchemaError(f"the video path {template!r} uses an unknown field {name!r}")
        value = fields[name]
        width = (spec or "").rstrip("d").lstrip("0")
        if name != "video_key":
            value = value.cast("string")
        parts.append(value.str.zfill(int(width)) if width else value)
    return concat(*parts)
