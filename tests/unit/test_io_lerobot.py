"""Reading LeRobot datasets, in the version 2 layout and the version 3 one.

The two layouts hold the same demonstrations, one file per episode against many episodes per
file, so the strongest check available is that they read to the same relation. The fixtures
copy the published layout, including version 3's task table, whose text sits in the index
column of a pandas frame.
"""

from __future__ import annotations

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher._internal.errors import PlanError, SchemaError
from batcher.robotics import action_chunks

pytestmark = pytest.mark.unit

_LENGTHS = [3, 1, 4, 2]
_TASKS = ["pick the cube", "open the drawer"]
_FPS = 10
_CAMERAS = ["observation.images.top", "observation.images.wrist"]


def _steps(episode: int) -> pa.Table:
    n = _LENGTHS[episode]
    first = sum(_LENGTHS[:episode])
    return pa.table(
        {
            "observation.state": pa.array(
                [[float(first + i), 0.5] for i in range(n)], pa.list_(pa.float32(), 2)
            ),
            "action": pa.array([[float(i), 1.0] for i in range(n)], pa.list_(pa.float32(), 2)),
            "timestamp": pa.array([i / _FPS for i in range(n)], pa.float32()),
            "frame_index": pa.array(range(n), pa.int64()),
            "episode_index": pa.array([episode] * n, pa.int64()),
            "index": pa.array(range(first, first + n), pa.int64()),
            "task_index": pa.array([episode % 2] * n, pa.int64()),
        }
    )


def _info(version: str, data: str, video: str) -> dict:
    video_feature = {"dtype": "video", "shape": [4, 4, 3]}
    return {
        "codebase_version": version,
        "fps": _FPS,
        "chunks_size": 2,
        "data_path": data,
        "video_path": video,
        "features": {
            **dict.fromkeys(_CAMERAS, video_feature),
            "action": {"dtype": "float32", "shape": [2]},
        },
    }


def _write(path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


@pytest.fixture
def v2(tmp_path) -> str:
    root = tmp_path / "v2"
    (root / "meta").mkdir(parents=True)
    info = _info(
        "v2.1",
        "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    )
    (root / "meta/info.json").write_text(json.dumps(info))
    lines = [json.dumps({"task_index": i, "task": t}) for i, t in enumerate(_TASKS)]
    (root / "meta/tasks.jsonl").write_text("\n".join(lines) + "\n")
    for e in range(len(_LENGTHS)):
        _write(root / f"data/chunk-{e // 2:03d}/episode_{e:06d}.parquet", _steps(e))
    return str(root)


@pytest.fixture
def v3(tmp_path) -> str:
    root = tmp_path / "v3"
    (root / "meta").mkdir(parents=True)
    info = _info(
        "v3.0",
        "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    )
    (root / "meta/info.json").write_text(json.dumps(info))
    pd.DataFrame({"task_index": range(2)}, index=_TASKS).to_parquet(root / "meta/tasks.parquet")
    _write(root / "data/chunk-000/file-000.parquet", pa.concat_tables([_steps(0), _steps(1)]))
    _write(root / "data/chunk-000/file-001.parquet", pa.concat_tables([_steps(2), _steps(3)]))
    episodes = {"episode_index": [0, 1, 2, 3], "length": _LENGTHS}
    for key in _CAMERAS:
        # Episodes 0 to 2 share the first file; 3 starts the thousandth, past the padding.
        episodes[f"videos/{key}/chunk_index"] = [0, 0, 0, 1000]
        episodes[f"videos/{key}/file_index"] = [0, 0, 0, 7]
        episodes[f"videos/{key}/from_timestamp"] = [0.0, 0.3, 0.4, 0.0]
    _write(root / "meta/episodes/chunk-000/file-000.parquet", pa.table(episodes))
    return str(root)


def _rows(ds: bt.Dataset) -> list[dict]:
    return ds.sort("index").collect().to_pylist()


def test_both_layouts_read_to_the_same_steps(v2, v3) -> None:
    old = _rows(bt.read.lerobot(v2, videos=False))
    new = _rows(bt.read.lerobot(v3, videos=False))
    assert old == new
    assert [r["index"] for r in old] == list(range(sum(_LENGTHS)))
    assert [r["task"] for r in old] == [
        _TASKS[e % 2] for e, n in enumerate(_LENGTHS) for _ in range(n)
    ]


def test_the_features_keep_their_order_and_the_added_columns_follow(v3) -> None:
    ds = bt.read.lerobot(v3)
    assert ds.columns == [*_steps(0).column_names, "task", *_CAMERAS]


@pytest.mark.parametrize("episodes", [[2], [3, 0], range(1, 3)])
def test_an_episode_selection_reads_those_episodes(v2, v3, episodes) -> None:
    for root in (v2, v3):
        rows = _rows(bt.read.lerobot(root, episodes=episodes))
        assert {r["episode_index"] for r in rows} == set(episodes)
        assert len(rows) == sum(_LENGTHS[e] for e in episodes)


def test_a_version_2_frame_is_timed_within_its_own_episode_file(v2) -> None:
    last = _rows(bt.read.lerobot(v2))[-1]["observation.images.wrist"]
    assert last["path"] == (f"{v2}/videos/chunk-001/observation.images.wrist/episode_000003.mp4")
    assert last["timestamp"] == pytest.approx(0.1)


def test_a_version_3_frame_is_offset_into_the_shared_file(v3) -> None:
    rows = _rows(bt.read.lerobot(v3))
    # Index 5 is the second step of episode 2, which starts 0.4 s into the file.
    frame = rows[5]["observation.images.top"]
    assert frame["path"] == f"{v3}/videos/observation.images.top/chunk-000/file-000.mp4"
    assert frame["timestamp"] == pytest.approx(0.5)
    assert rows[-1]["observation.images.top"]["path"].endswith("/chunk-1000/file-007.mp4")


def test_a_projection_skips_what_it_cannot_compute(v3) -> None:
    ds = bt.read.lerobot(v3, columns=["index", "action"])
    assert ds.columns == ["index", "action"]


def test_chunks_cut_from_a_dataset_stay_inside_their_episode(v3) -> None:
    out = _rows(action_chunks(bt.read.lerobot(v3), 3))
    assert [a[0] for a in out[2]["action"]] == [2.0, 2.0, 2.0]
    assert out[2]["action_is_pad"] == [False, True, True]


def test_a_directory_that_is_not_a_dataset_says_so(tmp_path) -> None:
    with pytest.raises(SchemaError, match=r"meta/info\.json"):
        bt.read.lerobot(str(tmp_path))


def test_an_unsupported_version_is_refused(v2, tmp_path) -> None:
    info = tmp_path / "v2/meta/info.json"
    info.write_text(info.read_text().replace("v2.1", "v1.6"))
    with pytest.raises(SchemaError, match=r"v1\.6"):
        bt.read.lerobot(v2)


def test_an_empty_selection_is_refused_rather_than_read_as_everything(v3) -> None:
    with pytest.raises(PlanError, match="episodes is empty"):
        bt.read.lerobot(v3, episodes=[])


def test_choosing_episodes_holds_when_their_column_is_not_read(v2, v3):
    for root in (v2, v3):
        out = bt.read.lerobot(root, episodes=[0, 3], columns=["action"])
        assert out.columns == ["action"]
        assert out.count() == _LENGTHS[0] + _LENGTHS[3]


def test_a_root_may_hold_characters_a_pattern_would_use(v2, v3, tmp_path):
    import shutil

    for version, root in (("v2", v2), ("v3", v3)):
        odd = tmp_path / f"run[1]{{x}}-{version}"
        shutil.copytree(root, odd)
        got = bt.read.lerobot(str(odd)).sort("index").to_pydict()
        want = bt.read.lerobot(root).sort("index").to_pydict()
        assert got["action"] == want["action"]
        # A sibling the root would match if it were read as a pattern.
        shutil.copytree(root, tmp_path / f"run1{{x}}-{version}", dirs_exist_ok=True)
        some = bt.read.lerobot(str(odd), episodes=[0, 2])
        assert some.count() == _LENGTHS[0] + _LENGTHS[2]
        paths = [c["path"] for c in got[_CAMERAS[0]]]
        assert paths == [c["path"].replace(root, str(odd)) for c in want[_CAMERAS[0]]]
