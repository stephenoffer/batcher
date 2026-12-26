"""`batcher.robotics` and the box and camera functions, against independent references.

The alignment and window functions are compositions of joins and windows, so DuckDB computes
the same relation from hand-written SQL. The geometry has no SQL equivalent: poses are held
to a NumPy matrix implementation, and box overlap to a count of points inside both boxes.
"""

from __future__ import annotations

import math

import duckdb
import numpy as np
import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same
from batcher import PlanError, col
from batcher.robotics import (
    absolute_trajectory_error,
    action_chunks,
    delta_windows,
    interpolate_poses,
    path_length,
    relative_pose_error,
    synchronize,
)

pytestmark = pytest.mark.differential

POSE = ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]


def _steps(seed: int = 0, episodes: int = 40) -> pa.Table:
    """Episodes of uneven length, shuffled, with null values that are not padding."""
    rng = np.random.default_rng(seed)
    rows = [
        (e, f, None if rng.random() < 0.1 else float(rng.integers(0, 1000)))
        for e in range(episodes)
        for f in range(int(rng.integers(1, 30)))
    ]
    rng.shuffle(rows)
    e, f, a = zip(*rows, strict=True)
    return pa.table(
        {
            "episode_index": pa.array([int(v) for v in e]),
            "frame_index": pa.array([int(v) for v in f]),
            "action": pa.array(
                [None if v is None or v != v else float(v) for v in a], pa.float64()
            ),
        }
    )


# ---- windows -----------------------------------------------------------------


@pytest.mark.parametrize("pad", ["edge", "null", "drop"])
def test_delta_windows_match_a_self_join(pad) -> None:
    steps = _steps()
    offsets = [-2, 0, 1, 5]
    # Clamping the offset to the episode's own range is what edge padding means.
    inside = "s.frame_index + o BETWEEN 0 AND n.last"
    clamped = (
        "least(greatest(s.frame_index + o, 0), n.last)" if pad == "edge" else "s.frame_index + o"
    )
    expected = duckdb.sql(
        f"""
        WITH n AS (SELECT episode_index, max(frame_index) AS last FROM steps GROUP BY 1),
        o AS (SELECT unnest({offsets}) AS o),
        aim AS (
          SELECT s.episode_index, s.frame_index, o, {clamped} AS target, NOT ({inside}) AS pad
          FROM steps s JOIN n USING (episode_index) CROSS JOIN o
        ),
        w AS (
          SELECT aim.*, t.action
          FROM aim LEFT JOIN steps t
            ON t.episode_index = aim.episode_index AND t.frame_index = aim.target
        )
        SELECT episode_index, frame_index, list(action ORDER BY o) AS action,
               list(pad ORDER BY o) AS action_is_pad
        FROM w GROUP BY 1, 2 {"HAVING NOT bool_or(pad)" if pad == "drop" else ""}
        """
    ).to_arrow_table()
    got = delta_windows(bt.from_arrow(steps), {"action": offsets}, pad=pad).collect()
    if pad != "edge":
        expected = expected.drop_columns(["action_is_pad"])
    assert got.num_rows > 0
    key = [("episode_index", "ascending"), ("frame_index", "ascending")]
    assert got.sort_by(key).to_pydict() == expected.sort_by(key).to_pydict()


def test_a_null_action_is_not_mistaken_for_padding() -> None:
    steps = bt.from_pydict(
        {"episode_index": [0, 0, 0], "frame_index": [0, 1, 2], "action": [1.0, None, None]}
    )
    out = action_chunks(steps, 2).sort("frame_index").to_pydict()
    assert out["action"] == [[1.0, None], [None, None], [None, None]]
    assert out["action_is_pad"] == [[False, False], [False, False], [False, True]]


def test_vector_actions_keep_their_shape() -> None:
    steps = bt.from_pydict(
        {"episode_index": [0, 0], "frame_index": [0, 1], "action": [[1.0, 2.0], [3.0, 4.0]]}
    )
    out = action_chunks(steps, 3).sort("frame_index").to_pydict()["action"]
    assert out == [[[1.0, 2.0], [3.0, 4.0], [3.0, 4.0]], [[3.0, 4.0]] * 3]


@pytest.mark.parametrize("horizon", [0, -1])
def test_a_chunk_needs_a_horizon(horizon) -> None:
    with pytest.raises(PlanError, match="horizon"):
        action_chunks(bt.from_arrow(_steps()), horizon)


# ---- alignment ---------------------------------------------------------------


def _streams(seed: int = 1) -> tuple[pa.Table, pa.Table]:
    rng = np.random.default_rng(seed)
    # Even reference times and odd stream times, so no reading is ever equally near two.
    camera = pa.table(
        {"run": rng.integers(0, 3, 300), "t": rng.choice(10_000, 300, replace=False) * 2}
    )
    imu = pa.table(
        {
            "run": rng.integers(0, 4, 900),
            "t": rng.choice(10_000, 900, replace=False) * 2 + 1,
            "gyro": rng.random(900),
        }
    )
    return camera, imu


@pytest.mark.parametrize("tolerance", [None, 25])
@pytest.mark.parametrize("drop", [False, True])
def test_synchronize_takes_the_nearest_reading(tolerance, drop) -> None:
    camera, imu = _streams()
    # Two stream readings can sit at equal distance either side; ask only for the distance.
    within = f"AND abs(i.t - c.t) <= {tolerance}" if tolerance else ""
    expected = duckdb.sql(
        f"""
        SELECT c.run, c.t, min(abs(i.t - c.t)) AS gap
        FROM camera c {"JOIN" if drop else "LEFT JOIN"} imu i ON i.run = c.run {within}
        GROUP BY 1, 2
        """
    )
    got = synchronize(
        bt.from_arrow(camera),
        {"imu": bt.from_arrow(imu)},
        on="t",
        by="run",
        tolerance=tolerance,
        drop_incomplete=drop,
    )
    assert got.columns == ["run", "t", "imu_t", "imu_gyro"]
    gaps = got.select("run", "t", gap=(col("imu_t") - col("t")).abs()).collect()
    assert_same(gaps, expected)
    # The values travelled with the timestamp they were matched on.
    pairs = got.filter(col("imu_t").is_not_null()).select(
        "run", t=col("imu_t"), gyro=col("imu_gyro")
    )
    known = {(r, t): g for r, t, g in zip(*imu.to_pydict().values(), strict=True)}
    for row in pairs.collect().to_pylist():
        assert known[row["run"], row["t"]] == row["gyro"]


def test_synchronize_refuses_to_overwrite_a_column() -> None:
    camera = bt.from_pydict({"t": [0], "imu_t": [1]})
    with pytest.raises(PlanError, match="imu_t"):
        synchronize(camera, {"imu": bt.from_pydict({"t": [0]})}, on="t")


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a.T
    bx, by, bz, bw = b.T
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=1,
    )


def _rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], 1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], 1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1),
        ],
        axis=1,
    )


def _poses(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    return np.hstack([rng.normal(size=(n, 3)) * 10, q / np.linalg.norm(q, axis=1, keepdims=True)])


def _matrices(poses: np.ndarray) -> np.ndarray:
    m = np.tile(np.eye(4), (len(poses), 1, 1))
    m[:, :3, :3] = _rotmat(poses[:, 3:])
    m[:, :3, 3] = poses[:, :3]
    return m


def _angle(rotations: np.ndarray) -> np.ndarray:
    trace = np.trace(rotations, axis1=1, axis2=2)
    return np.arccos(np.clip((trace - 1) / 2, -1, 1))


def test_interpolated_poses_match_numpy_and_never_extrapolate() -> None:
    at = np.arange(20) * 100
    track = _poses(20, 3)
    poses = bt.from_pydict(
        {"t": at.tolist(), **{c: track[:, i].tolist() for i, c in enumerate(POSE)}}
    )
    asked = np.array([-1, 0, 1, 50, 99, 100, 777, 1899, 1900, 1901])
    out = interpolate_poses(bt.from_pydict({"t": asked.tolist()}), poses, on="t").sort("t")
    got = np.array(list(zip(*[out.to_pydict()[c] for c in POSE], strict=True)), dtype=float)
    outside = (asked < 0) | (asked > 1900)
    assert np.isnan(got[outside]).all()

    before = np.clip(asked // 100, 0, 18)
    f = (asked / 100 - before)[:, None]
    a, b = track[before], track[before + 1].copy()
    dot = (a[:, 3:] * b[:, 3:]).sum(1, keepdims=True)
    b[:, 3:] *= np.where(dot < 0, -1, 1)
    theta = np.arccos(np.clip(np.abs(dot), -1, 1))
    q = (np.sin((1 - f) * theta) * a[:, 3:] + np.sin(f * theta) * b[:, 3:]) / np.sin(theta)
    want = np.hstack([a[:, :3] * (1 - f) + b[:, :3] * f, q])
    sign = np.sign((want[:, 3:] * got[:, 3:]).sum(1, keepdims=True))
    got[:, 3:] *= sign
    np.testing.assert_allclose(got[~outside], want[~outside], atol=1e-9)


# ---- trajectory scores -------------------------------------------------------


def _runs() -> tuple[bt.Dataset, np.ndarray, np.ndarray]:
    truth, est = _poses(60, 5), _poses(60, 6)
    columns = {f"g{c}": truth[:, i].tolist() for i, c in enumerate(POSE)}
    columns |= {f"e{c}": est[:, i].tolist() for i, c in enumerate(POSE)}
    ds = bt.from_pydict({"run": [i // 20 for i in range(60)], "i": list(range(60)), **columns})
    return ds, est, truth


def _rms(v: np.ndarray) -> float:
    return float(np.sqrt((v**2).mean()))


def test_absolute_error_matches_numpy() -> None:
    ds, est, truth = _runs()
    out = absolute_trajectory_error(ds, [f"e{c}" for c in POSE], [f"g{c}" for c in POSE], by="run")
    got = out.sort("run").to_pydict()
    for run in range(3):
        rows = slice(run * 20, run * 20 + 20)
        moved = np.linalg.norm(est[rows, :3] - truth[rows, :3], axis=1)
        turned = _angle(np.swapaxes(_rotmat(truth[rows, 3:]), 1, 2) @ _rotmat(est[rows, 3:]))
        assert got["poses"][run] == 20
        assert got["translation_rmse"][run] == pytest.approx(_rms(moved))
        assert got["translation_max"][run] == pytest.approx(moved.max())
        assert got["rotation_rmse"][run] == pytest.approx(_rms(turned), abs=1e-7)
        assert got["rotation_max"][run] == pytest.approx(turned.max(), abs=1e-6)


@pytest.mark.parametrize("step", [1, 3])
def test_relative_error_matches_numpy(step) -> None:
    ds, est, truth = _runs()
    out = relative_pose_error(
        ds, [f"e{c}" for c in POSE], [f"g{c}" for c in POSE], order_by="i", step=step, by="run"
    )
    got = out.sort("run").to_pydict()
    for run in range(3):
        e, g = (_matrices(p[run * 20 : run * 20 + 20]) for p in (est, truth))
        em = np.linalg.inv(e[:-step]) @ e[step:]
        gm = np.linalg.inv(g[:-step]) @ g[step:]
        error = np.linalg.inv(gm) @ em
        assert got["poses"][run] == 20 - step
        assert got["translation_rmse"][run] == pytest.approx(
            _rms(np.linalg.norm(error[:, :3, 3], axis=1))
        )
        assert got["rotation_max"][run] == pytest.approx(_angle(error[:, :3, :3]).max(), abs=1e-6)


def test_path_length_matches_numpy_and_a_single_position_goes_nowhere() -> None:
    ds, est, _ = _runs()
    lone = bt.from_pydict({"run": [9], "i": [0], "etx": [1.0], "ety": [2.0], "etz": [3.0]})
    both = ds.select("run", "i", "etx", "ety", "etz").union(lone)
    got = path_length(both, ["etx", "ety", "etz"], order_by="i", by="run").sort("run").to_pydict()
    assert got["run"] == [0, 1, 2, 9]
    for run in range(3):
        p = est[run * 20 : run * 20 + 20, :3]
        assert got["length"][run] == pytest.approx(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        assert got["displacement"][run] == pytest.approx(np.linalg.norm(p[-1] - p[0]))
    assert (got["length"][3], got["displacement"][3]) == (0.0, 0.0)


# ---- boxes -------------------------------------------------------------------


def test_box_overlap_matches_counted_points() -> None:
    """Points spread evenly over the first box, counted inside the second, give the overlap."""
    rng = np.random.default_rng(0)
    n = 60
    a = np.column_stack([rng.normal(size=(n, 3)), rng.uniform(1, 5, (n, 3)), rng.uniform(-4, 4, n)])
    b = np.column_stack(
        [a[:, :3] + rng.normal(size=(n, 3)) * 0.8, rng.uniform(1, 5, (n, 3)), rng.uniform(-4, 4, n)]
    )
    ds = bt.from_pydict(
        {f"{s}{i}": m[:, i].tolist() for s, m in (("a", a), ("b", b)) for i in range(7)}
    )
    box_a, box_b = (tuple(f"{s}{i}" for i in range(7)) for s in "ab")
    out = ds.select(
        iou=bt.box_3d_iou(box_a, box_b),
        back=bt.box_3d_iou(box_b, box_a),
        bev=bt.box_3d_iou_bev(box_a, box_b),
    ).to_pydict()

    axis = (np.arange(40) + 0.5) / 40 - 0.5
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    seen = 0
    for i in range(n):
        local = grid * a[i, 3:6]
        c, s = math.cos(a[i, 6]), math.sin(a[i, 6])
        world = (
            np.column_stack(
                [local[:, 0] * c - local[:, 1] * s, local[:, 0] * s + local[:, 1] * c, local[:, 2]]
            )
            + a[i, :3]
        )
        points = bt.from_pydict({k: world[:, j].tolist() for j, k in enumerate("xyz")})
        hits = points.filter(bt.box_3d_contains(tuple(b[i].tolist()), ("x", "y", "z"))).count()
        volume_a, volume_b = a[i, 3:6].prod(), b[i, 3:6].prod()
        shared = hits / len(grid) * volume_a
        assert out["iou"][i] == pytest.approx(shared / (volume_a + volume_b - shared), abs=0.02)
        assert out["back"][i] == pytest.approx(out["iou"][i], abs=1e-12)
        assert out["bev"][i] >= out["iou"][i] - 1e-12
        seen += out["iou"][i] > 0.05
    assert seen > 20, "too few boxes overlap for this to test anything"


def test_a_box_with_no_extent_or_a_null_field_has_no_overlap() -> None:
    ds = bt.from_pydict({"w": [2.0, 0.0, -1.0, None]})
    box = (0.0, 0.0, 0.0, 2.0, "w", 2.0, 0.0)
    good = (0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0)
    assert ds.select(v=bt.box_3d_iou(box, good)).to_pydict() == {"v": [1.0, None, None, None]}


# ---- camera ------------------------------------------------------------------


def test_projection_inverts_and_distortion_matches_the_published_model() -> None:
    rng = np.random.default_rng(2)
    x, y, z = rng.uniform(-1, 1, 50), rng.uniform(-1, 1, 50), rng.uniform(2, 20, 50)
    ds = bt.from_pydict({"x": x.tolist(), "y": y.tolist(), "z": z.tolist()})
    camera = (800.0, 810.0, 640.0, 360.0)
    pixels = ds.with_columns(**bt.camera_project(("x", "y", "z"), camera))
    back = pixels.select(**bt.camera_unproject(("u", "v"), "depth", camera, prefix="b")).to_pydict()
    np.testing.assert_allclose([back["bx"], back["by"], back["bz"]], [x, y, z], atol=1e-12)

    k1, k2, p1, p2, k3 = coefficients = (-0.3, 0.1, 0.001, -0.002, 0.01)
    out = ds.select(**bt.camera_project(("x", "y", "z"), camera, coefficients)).to_pydict()
    a, b = x / z, y / z
    r2 = a**2 + b**2
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    u = 800.0 * (a * radial + 2 * p1 * a * b + p2 * (r2 + 2 * a**2)) + 640.0
    v = 810.0 * (b * radial + p1 * (r2 + 2 * b**2) + 2 * p2 * a * b) + 360.0
    np.testing.assert_allclose([out["u"], out["v"]], [u, v], rtol=1e-12)


def _rotations():
    """Random rotations plus the ones where a formula divides by nothing."""
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    edge = [[0, 0, 0], [math.pi, 0, 0], [0, -math.pi, 0], [1e-9, 0, 0], [0, 0, math.pi - 1e-7]]
    return rotation.concatenate([rotation.random(300, rng=3), rotation.from_rotvec(edge)])


def _columns_of(values: np.ndarray, names: list[str]) -> bt.Dataset:
    return bt.from_pydict({n: values[:, i].tolist() for i, n in enumerate(names)})


def _matrix(ds: bt.Dataset, exprs: dict) -> np.ndarray:
    return np.array(list(ds.select(**exprs).to_pydict().values()), dtype=float).T


def _same_rotation(got: np.ndarray, want: np.ndarray) -> None:
    signs = np.sign((got * want).sum(axis=1, keepdims=True))
    np.testing.assert_allclose(got * signs, want, atol=1e-7)


QUAT = ("qx", "qy", "qz", "qw")


@pytest.mark.parametrize("scale", [1.0, -3.0])
def test_rotation_vectors_match_scipy_in_both_directions(scale):
    want = _rotations()
    # A negated or unnormalized quaternion is the same rotation.
    vectors = _matrix(_columns_of(want.as_quat() * scale, list(QUAT)), bt.quat_to_rotvec(QUAT))
    lengths = np.linalg.norm(vectors, axis=1)
    np.testing.assert_allclose(lengths, want.magnitude(), atol=1e-12)
    # Compared as rotations: at exactly pi, v and -v are both right.
    np.testing.assert_allclose(
        type(want).from_rotvec(vectors).as_matrix(), want.as_matrix(), atol=1e-9
    )
    names = ["rx", "ry", "rz"]
    back = _matrix(_columns_of(want.as_rotvec(), names), bt.quat_from_rotvec(*names))
    _same_rotation(back, want.as_quat())


def test_rot6d_is_the_first_two_matrix_rows_and_comes_back():
    want = _rotations()
    six = _matrix(_columns_of(want.as_quat(), list(QUAT)), bt.quat_to_rot6d(QUAT))
    np.testing.assert_allclose(six, want.as_matrix()[:, :2].reshape(-1, 6), atol=1e-12)
    names = [f"r{i}" for i in range(6)]
    _same_rotation(
        _matrix(_columns_of(six, names), bt.quat_from_rot6d(tuple(names))), want.as_quat()
    )


def test_a_raw_rot6d_prediction_is_orthonormalized_first_row_first():
    raw = np.random.default_rng(5).normal(size=(200, 6))
    rows = []
    for a, b in zip(raw[:, :3], raw[:, 3:], strict=True):
        x = a / np.linalg.norm(a)
        y = b - (x @ b) * x
        y /= np.linalg.norm(y)
        rows.append([x, y, np.cross(x, y)])
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    names = [f"r{i}" for i in range(6)]
    got = _matrix(_columns_of(raw, names), bt.quat_from_rot6d(tuple(names)))
    _same_rotation(got, rotation.from_matrix(np.array(rows)).as_quat())


def test_values_that_name_no_rotation_are_null():
    zero = bt.from_pydict({c: [0.0] for c in QUAT})
    assert zero.select(**bt.quat_to_rotvec(QUAT)).to_pydict() == {
        "rx": [None],
        "ry": [None],
        "rz": [None],
    }
    names = tuple(f"r{i}" for i in range(6))
    bad = bt.from_pydict(
        dict(
            zip(
                names,
                [[0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [1.0, 2.0], [0.0, 0.0], [0.0, 0.0]],
                strict=True,
            )
        )
    )
    assert bad.select(**bt.quat_from_rot6d(names)).to_pydict() == {c: [None, None] for c in QUAT}


@pytest.mark.parametrize("fn", ["lag", "lead"])
@pytest.mark.parametrize("kind", ["BIGINT", "DOUBLE", "TIMESTAMP", "DECIMAL(9,2)", "VARCHAR"])
def test_a_shift_matches_duckdb_on_every_kind_of_value(fn, kind):
    rng = np.random.default_rng(11)
    n = 90_000  # Past the size at which partitions are spread over cores.
    base = pa.table(
        {"g": rng.integers(0, 700, n), "i": np.arange(n), "v": rng.integers(0, 9999, n)}
    )
    con = duckdb.connect()
    con.register("base", base)
    # A time needs an epoch; everything else casts from the integer.
    cast = "make_timestamp(v * 1000000)" if kind == "TIMESTAMP" else f"v::{kind}"
    table = con.execute(
        f"SELECT g, i, CASE WHEN v % 9 <> 0 THEN {cast} END AS v FROM base ORDER BY hash(i)"
    ).to_arrow_table()
    con.register("t", table)
    offsets = [1, 3, 500, -2]
    got = bt.from_arrow(table).with_columns(
        **{
            f"o{k}": getattr(bt, fn)("v", o).over(partition_by="g", order_by="i")
            for k, o in enumerate(offsets)
        }
    )
    sql = ", ".join(
        f"{fn}(v, {o}) OVER (PARTITION BY g ORDER BY i) AS o{k}" for k, o in enumerate(offsets)
    )
    want = con.sql(f"SELECT *, {sql} FROM t")
    assert got.schema.field("o0").type == got.schema.field("v").type
    assert_same(got.collect(), want)


@pytest.mark.parametrize(
    ("fn", "args"),
    [
        (bt.quat_to_rotvec, 4),
        (bt.quat_to_rot6d, 4),
        (bt.quat_from_rot6d, 6),
        (lambda v, **kw: bt.quat_from_rotvec(*v, **kw), 3),
    ],
    ids=["to_rotvec", "to_rot6d", "from_rot6d", "from_rotvec"],
)
def test_a_null_component_nulls_the_whole_rotation(fn, args):
    """Half a rotation reads as a different one, so no output may survive a missing input."""
    names = tuple(f"c{i}" for i in range(args))
    values = [0.5, -0.25, 0.75, 0.1, 0.9, -0.3][:args]
    # Row 0 is whole; row k + 1 is missing component k. The second set is zero elsewhere.
    for given in (values, [0.0] * args):
        rows = [given, *([None if i == k else v for i, v in enumerate(given)] for k in range(args))]
        ds = bt.from_pydict({n: [r[i] for r in rows] for i, n in enumerate(names)})
        ds = ds.with_columns(**{n: col(n).cast("float64") for n in names})
        for name, out in ds.select(**fn(names)).to_pydict().items():
            assert out[1:] == [None] * args, name
            assert given != values or out[0] is not None, name
