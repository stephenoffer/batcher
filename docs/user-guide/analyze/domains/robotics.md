# Robotics and autonomous driving

This page covers working with coordinate frames in a robotics or autonomous-driving log with Batcher: what a pose is, how to move a measurement between frames, how to line up sensors that sample at different rates, and how to filter a point cloud once its points are where you need them.

## What is a coordinate frame?

A robot log is a pile of measurements, and none of them are in the same coordinate system. The lidar reports points in the lidar's frame, whose origin is the sensor and whose axes point wherever the sensor is bolted. The camera reports in its own. The localizer reports where the vehicle is in a world frame that does not move. The calibration file says where each sensor sits relative to the vehicle.

A *frame* is one of those coordinate systems. A *pose* is where one frame sits inside another: three numbers for the translation and four for the rotation. Naming a pose for the two frames it relates, target first, is the convention ROS uses and the one this page follows, so `world_from_lidar` is "where the lidar is, expressed in the world frame".

Almost every interesting question about a log is a question about moving a measurement from one frame to another. Did this detection overlap that one? Where was the obstacle in world coordinates? How far did the vehicle travel? Each is a rigid transform, and Batcher spells those as ordinary expressions over the scalar columns a log already has.

## How rotations are represented

Batcher stores a rotation as a *quaternion*: four numbers in `(x, y, z, w)` order, with the scalar part last. That is the ROS, SciPy and Eigen-storage order.

```{warning}
nuScenes, the Waymo protos and Eigen's constructor put the scalar part first. A quaternion read from one of those and passed to a function here without reordering is not an error anything can detect. It is a different, entirely plausible rotation, and it will quietly move your points somewhere wrong. Every function in this family takes the four components as separate arguments precisely so that the order is written down at the call site.
```

Quaternions are used rather than Euler angles because they compose and interpolate without degenerating. Euler angles are for reading and reporting, and {py:func}`quat_to_euler <batcher.quat_to_euler>` is there for that. They are not unique at a pitch of plus or minus a quarter turn, which is *gimbal lock*, so a rotation that round-trips through them near that pole does not come back as the angles it started as.

A rotation is a *unit* quaternion, but a logged one is only nearly unit after being rounded to `float32` and multiplied a few thousand times. Every function here normalizes its input first, so drift shows up as the rounding it is instead of a scale factor smuggled into your coordinates. A quaternion of length zero carries no rotation at all, and those rows come back null rather than raising. So does one with a NaN component, including in {py:func}`quat_norm <batcher.quat_norm>`, which otherwise answers even for a zero quaternion so you can find the rows the rest of the family nulled.

A calibration file usually carries a 3x3 rotation matrix instead. {py:func}`quat_from_rotmat_x <batcher.quat_from_rotmat_x>` and its siblings convert one, and return null for a matrix that is not a rotation: a zero matrix from a missing calibration, a scaled or sheared one, a reflection, or a NaN. A matrix rounded to `float32` is still accepted, because the check allows `1e-4` of drift from orthonormality:

```python
import batcher as bt

# Row-major: m01 is row 0, column 1. Three matrices: the identity, all zeros, and 2 * I.
names = ["m00", "m01", "m02", "m10", "m11", "m12", "m20", "m21", "m22"]
diagonal = {"m00", "m11", "m22"}
mats = bt.from_pydict({n: [1.0, 0.0, 2.0] if n in diagonal else [0.0] * 3 for n in names})
print(mats.select(w=bt.quat_from_rotmat_w(*names)).to_pydict())
# {'w': [1.0, None, None]}
```

A matrix that has been through a few thousand multiplications, or was written out to four digits, drifts past that `1e-4` while still plainly meaning a rotation. Choose the tolerance yourself instead. {py:func}`rotmat_orthogonality_error <batcher.rotmat_orthogonality_error>` is the largest entry of `M * M^T - I` and {py:func}`rotmat_determinant <batcher.rotmat_determinant>` is the determinant, which are exactly the two quantities the strict reader holds to `1e-4`. {py:func}`quat_from_rotmat_nearest <batcher.quat_from_rotmat_nearest>` then returns the rotation nearest the matrix, the one an SVD-based repair such as SciPy's `Rotation.from_matrix` gives, and still refuses a reflection:

```python
drift = bt.from_pydict({n: [1.001, 0.97] if n in diagonal else [0.0, 0.0] for n in names})
checked = drift.select(
    err=bt.rotmat_orthogonality_error(names).round(4),
    det=bt.rotmat_determinant(names).round(4),
    strict=bt.quat_from_rotmat_w(*names),
    **bt.quat_from_rotmat_nearest(names),
)
print(checked.to_pydict())
# {'err': [0.002, 0.0591], 'det': [1.003, 0.9127], 'strict': [None, None], 'qx': [0.0, 0.0], 'qy': [0.0, 0.0], 'qz': [0.0, 0.0], 'qw': [1.0, 1.0]}
```

Filter on `err` before repairing when a large error means a broken calibration rather than rounding.

Euler angles in another axis order, such as the proper Euler angles Z-X-Z of orbital mechanics or the Y-X-Z of biomechanics, go through {py:func}`quat_from_euler_seq <batcher.quat_from_euler_seq>` and {py:func}`quat_to_euler_seq <batcher.quat_to_euler_seq>`. The sequence is named SciPy's way: uppercase letters are intrinsic, each turn about the axes the previous turns left, and lowercase letters are extrinsic, each turn about the fixed axes. The angles come back in sequence order:

```python
imu = bt.from_pydict({"a": [0.3], "b": [1.1], "c": [-0.4]})
q = imu.select(**bt.quat_from_euler_seq(("a", "b", "c"), sequence="ZXZ"))
angles = bt.quat_to_euler_seq(("qx", "qy", "qz", "qw"), sequence="ZXZ")
print(q.select(**{k: v.round(4) for k, v in angles.items()}).to_pydict())
# {'angle_1': [0.3], 'angle_2': [1.1], 'angle_3': [-0.4]}
```

Like the rest of the family, each of these whole-rotation helpers is built from one function per output, for a filter or a join key that needs a single number: {py:func}`quat_from_euler_seq_x <batcher.quat_from_euler_seq_x>`, {py:func}`quat_from_euler_seq_y <batcher.quat_from_euler_seq_y>`, {py:func}`quat_from_euler_seq_z <batcher.quat_from_euler_seq_z>`, {py:func}`quat_from_euler_seq_w <batcher.quat_from_euler_seq_w>` build a rotation from any sequence, {py:func}`quat_to_euler_seq_first <batcher.quat_to_euler_seq_first>`, {py:func}`quat_to_euler_seq_second <batcher.quat_to_euler_seq_second>`, {py:func}`quat_to_euler_seq_third <batcher.quat_to_euler_seq_third>` read one back, and {py:func}`quat_from_rotmat_nearest_x <batcher.quat_from_rotmat_nearest_x>`, {py:func}`quat_from_rotmat_nearest_y <batcher.quat_from_rotmat_nearest_y>`, {py:func}`quat_from_rotmat_nearest_z <batcher.quat_from_rotmat_nearest_z>`, {py:func}`quat_from_rotmat_nearest_w <batcher.quat_from_rotmat_nearest_w>` repair a matrix. The component functions take the sequence as a trailing argument, so SQL spells it as a string literal: `quat_to_euler_seq_first(qx, qy, qz, qw, 'ZXZ')`.

## Moving a point between frames

{py:func}`se3_transform <batcher.se3_transform>` takes a pose and a point and returns three named columns, so a whole transform is one call:

```python
import batcher as bt

sweep = bt.from_pydict(
    {
        # Where the lidar was, in the world frame, when this point was measured.
        "tx": [100.0, 100.0, 100.0],
        "ty": [50.0, 50.0, 50.0],
        "tz": [1.8, 1.8, 1.8],
        "qx": [0.0, 0.0, 0.0],
        "qy": [0.0, 0.0, 0.0],
        "qz": [0.0, 0.0, 0.0],
        "qw": [1.0, 1.0, 1.0],
        # The returns, in the lidar's own frame.
        "x": [10.0, 20.0, -5.0],
        "y": [0.0, 3.0, 0.0],
        "z": [0.0, 0.0, 1.0],
    }
)

world_from_lidar = ("tx", "ty", "tz", "qx", "qy", "qz", "qw")
in_world = sweep.with_columns(
    **bt.se3_transform(world_from_lidar, ("x", "y", "z"), prefix="world_")
)
print(in_world.select("world_x", "world_y", "world_z").to_pydict())
# {'world_x': [110.0, 120.0, 95.0], 'world_y': [50.0, 53.0, 50.0], 'world_z': [1.8, 1.8, 2.8]}
```

The transform rotates and then translates. The other order is a different transform and gets a different, wrong answer for every point that is not at the origin.

Going the other way, to a world-frame obstacle expressed relative to the vehicle, is {py:func}`se3_inverse_transform <batcher.se3_inverse_transform>`:

```python
relative = in_world.with_columns(
    **bt.se3_inverse_transform(world_from_lidar, ("world_x", "world_y", "world_z"), prefix="back_")
)
print(relative.select("back_x", "back_y", "back_z").to_pydict())
# {'back_x': [10.0, 20.0, -5.0], 'back_y': [0.0, 3.0, 0.0], 'back_z': [0.0, 0.0, 0.9999999999999998]}
```

The round trip returns the original lidar-frame points, up to the last bits of floating-point arithmetic through the world offset.

Use {py:func}`quat_rotate_x <batcher.quat_rotate_x>` and its siblings instead when the thing you are moving is a velocity, an acceleration or a surface normal. Those turn with a frame but do not move with it, so applying a translation to one is wrong.

## Chaining frames

A sensor is rarely posed directly in the world. The calibration says where the lidar is relative to the vehicle, and the localizer says where the vehicle is in the world. Chain them with {py:func}`se3_compose <batcher.se3_compose>`, which cancels the adjacent frame names: `world_from_ego` composed with `ego_from_lidar` is `world_from_lidar`.

Each pose is an arrow from the frame it reads to the frame it writes, so two poses that meet at a frame compose into one:

![Three frames left to right: the lidar frame, where the returns are; the ego frame, the vehicle; and the world frame, which does not move. An arrow from lidar to ego is the pose ego_from_lidar, from the calibration file, with offset (1.2, 0, 1.8). An arrow from ego to world is the pose world_from_ego, from the localizer, with offset (100, 50, 0). A dashed arrow straight from lidar to world is world_from_lidar, produced by se3_compose(world_from_ego, ego_from_lidar), where the adjacent ego frame cancels; its composed offset is (101.2, 50.0, 1.8). Then, once per point, bt.se3_transform applies the composed pose, whose columns are w_tx through w_qw, to the x, y and z columns: one transform per point, rotating and then translating. se3_inverse_transform takes a world point back into the lidar frame.](/_static/diagrams/frame_chain.svg)

```python
import batcher as bt

frames = bt.from_pydict(
    {
        # world_from_ego: the vehicle, from the localizer.
        "etx": [100.0],
        "ety": [50.0],
        "etz": [0.0],
        "eqx": [0.0],
        "eqy": [0.0],
        "eqz": [0.0],
        "eqw": [1.0],
        # ego_from_lidar: the sensor mount, from the calibration file.
        "ltx": [1.2],
        "lty": [0.0],
        "ltz": [1.8],
        "lqx": [0.0],
        "lqy": [0.0],
        "lqz": [0.0],
        "lqw": [1.0],
    }
)

world_from_ego = ("etx", "ety", "etz", "eqx", "eqy", "eqz", "eqw")
ego_from_lidar = ("ltx", "lty", "ltz", "lqx", "lqy", "lqz", "lqw")
chained = frames.with_columns(**bt.se3_compose(world_from_ego, ego_from_lidar, prefix="w_"))
print(chained.select("w_tx", "w_ty", "w_tz").to_pydict())
# {'w_tx': [101.2], 'w_ty': [50.0], 'w_tz': [1.8]}
```

Compose once per frame and apply the single result per point. A sweep is a hundred thousand points and a log is tens of thousands of sweeps, so collapsing the chain first is the difference between one transform per point and three.

## Lining up sensors that sample at different rates

Poses arrive at the localizer's rate and measurements arrive at each sensor's, so a measurement almost never lands exactly on a logged pose. The fix is to interpolate the pose to the measurement's timestamp.

Interpolating the four quaternion components independently and renormalizing is the obvious approach and it is wrong: it sweeps the angle at a non-constant rate, which shows up as a lidar sweep that visibly bends. {py:func}`pose_interpolate <batcher.pose_interpolate>` interpolates the rotation spherically and the translation linearly, which is the standard treatment.

The fraction is a number you compute, not a timestamp:

```python
import batcher as bt

# Each row: a measurement, with the logged poses bracketing its timestamp already
# attached (see the note below on how to attach them).
rows = bt.from_pydict(
    {
        "t_meas": [1500.0],
        "t_before": [1000.0],
        "t_after": [2000.0],
        "ax": [0.0],
        "ay": [0.0],
        "az": [0.0],
        "bx": [10.0],
        "by": [0.0],
        "bz": [0.0],
        "qx": [0.0],
        "qy": [0.0],
        "qz": [0.0],
        "qw": [1.0],
    }
)

frac = (bt.col("t_meas") - bt.col("t_before")) / (bt.col("t_after") - bt.col("t_before"))
rot = ("qx", "qy", "qz", "qw")
at_measurement = rows.with_columns(
    **bt.pose_interpolate(("ax", "ay", "az", *rot), ("bx", "by", "bz", *rot), frac)
)
print(at_measurement.select("tx", "ty", "tz").to_pydict())
# {'tx': [5.0], 'ty': [0.0], 'tz': [0.0]}
```

To attach the bracketing poses in the first place, join the measurements against the pose table with {py:meth}`join_asof <batcher.Dataset.join_asof>` twice: once backward for the pose at or before each timestamp, and once forward for the one after. {py:func}`interpolate_poses <batcher.robotics.interpolate_poses>` does both joins and the interpolation in one call, and returns null instead of extrapolating. {doc}`robot-learning` covers it.

`t` is not clamped, so a measurement whose timestamp falls just past the last logged pose extrapolates along the same arc rather than pinning to the endpoint. That is usually the behavior you want, and it is worth knowing you are relying on it. A `t` that is NaN or infinite, which is what two poses logged at the same instant produce, makes all seven output columns null rather than leaving a NaN translation beside a null rotation.

## Filtering a point cloud

Batcher reads a point cloud as one row per point, with `x`, `y`, `z` and whatever else the format carries as ordinary columns. That is what makes the usual first cuts native operators rather than a Python loop:

```python
import batcher as bt

cloud = bt.from_pydict(
    {
        "x": [1.0, 40.0, 0.3, 12.0],
        "y": [0.0, 5.0, 0.1, -3.0],
        "z": [-1.9, 0.5, 0.0, 2.0],
        "intensity": [12, 200, 3, 88],
    }
)

point = ("x", "y", "z")
useful = cloud.filter(
    # Drop the vehicle itself and anything past the sensor's rated range.
    (bt.norm_3d(point) > 2.0)
    & (bt.norm_3d(point) < 60.0)
    # Drop the ground, given a sensor mounted 1.8 m up.
    & (bt.col("z") > -1.7)
)
print(useful.select("x", "y", "z").to_pydict())
# {'x': [40.0, 12.0], 'y': [5.0, -3.0], 'z': [0.5, 2.0]}
```

{py:func}`azimuth_3d <batcher.azimuth_3d>` and {py:func}`elevation_3d <batcher.elevation_3d>` give the other two spherical coordinates, which are how you split a sweep into the sectors a rotating sensor actually measures in and how you separate ground returns from overhead structure.

Comparing a range against a threshold is faster if you square the threshold and compare against the squared distance, skipping a square root per point. That is worth doing in an inner loop over billions of points and not worth doing anywhere else.

## Downsampling a point cloud

A lidar sweep is far denser near the sensor than far from it, which biases anything you compute over it and costs you memory for returns that add nothing. *Voxel downsampling* fixes both: bin the points into cubes and keep one point per occupied cube.

{py:func}`voxel_index <batcher.voxel_index>` produces the bin coordinates, so the downsample is an ordinary grouped aggregation:

```python
import batcher as bt
from batcher import col

cloud = bt.from_pydict(
    {
        "x": [0.01, 0.02, 0.03, 5.00, 5.01],
        "y": [0.0, 0.0, 0.0, 0.0, 0.0],
        "z": [0.0, 0.0, 0.0, 0.0, 0.0],
    }
)

thinned = cloud.group_by(**bt.voxel_index(("x", "y", "z"), 0.2)).agg(
    n=bt.count(),
    x=col("x").mean(),
    y=col("y").mean(),
    z=col("z").mean(),
)
print(sorted(thinned.to_pydict()["n"]))
# [2, 3]
```

Because it is a `group_by`, it spills when the cloud does not fit and distributes across a cluster with no special handling. Nothing about it is point-cloud-specific machinery.

The bin index is a floor and an integer, and both matter. Truncating toward zero would make the cube straddling the origin twice as wide as every other cube, which is a real defect that is very hard to see in a rendered cloud. And grouping on a float key can split one group in two.

A return with a NaN or infinite coordinate has no cube, so its index is null rather than the query failing on the cast. Drop those rows with `drop_nulls` before the `group_by`, or they form one group of their own. A constant cube size that is not a positive number is refused when the expression is built.

## Matching 3D boxes

Object detection in driving data labels a car as an *upright box*: a center, a size, and a heading about Z. A detection is scored by how much it overlaps a label, as intersection over union. {py:func}`box_3d_iou <batcher.box_3d_iou>` measures that over volume and {py:func}`box_3d_iou_bev <batcher.box_3d_iou_bev>` measures it from above, ignoring height:

```python
import batcher as bt

pairs = bt.from_pydict({"dx": [0.0, 1.0, 1.0], "dz": [0.0, 0.0, 1.0]})
size = (4.0, 2.0, 2.0, 0.0)  # length, width, height, yaw
label = (0.0, 0.0, 0.0, *size)
found = ("dx", 0.0, "dz", *size)
print(
    pairs.select(
        iou=bt.box_3d_iou(label, found).round(3), bev=bt.box_3d_iou_bev(label, found).round(3)
    ).to_pydict()
)
# {'iou': [1.0, 0.6, 0.231], 'bev': [1.0, 0.6, 0.6]}
```

`z` is the middle of the box. KITTI stores the bottom face, so add half the height to one of its boxes first.

{py:func}`box_3d_contains <batcher.box_3d_contains>` tests whether a point is inside a box. Join a sweep to its labels on the frame, filter on it, and count per label to find the labels too few lidar returns support.

## Projecting into a camera

{py:func}`camera_project <batcher.camera_project>` takes a point to the pixel it lands on, and {py:func}`camera_unproject <batcher.camera_unproject>` takes a pixel with a known depth back to a point:

```python
points = bt.from_pydict({"x": [1.0, 0.0, 1.0], "y": [0.5, 0.0, 0.5], "z": [10.0, 5.0, -10.0]})
camera = (1000.0, 1000.0, 960.0, 540.0)  # fx, fy, cx, cy
print(points.select(**bt.camera_project(("x", "y", "z"), camera)).to_pydict())
# {'u': [1060.0, 960.0, None], 'v': [590.0, 540.0, None], 'depth': [10.0, 5.0, -10.0]}
```

The point must be in the camera's *optical* frame, with Z forward, X right and Y down, so move it there first with {py:func}`se3_inverse_transform <batcher.se3_inverse_transform>`. A point behind the camera has no pixel. For an image that has not been rectified, pass OpenCV's five distortion coefficients as `distortion`.

## Scoring an orientation estimate

{py:func}`quat_angular_distance <batcher.quat_angular_distance>` is the honest error metric between two rotations: the angle of the rotation taking one to the other. A component-wise difference is not, because a quaternion and its negation are the same rotation and would score as maximally far apart.

```python
import batcher as bt

runs = bt.from_pydict(
    {
        "ax": [0.0, 0.0],
        "ay": [0.0, 0.0],
        "az": [0.0, 0.0],
        "aw": [1.0, 1.0],
        # The second row is the same rotation spelled with every sign flipped.
        "bx": [0.0, 0.0],
        "by": [0.0, 0.0],
        "bz": [0.0, 0.0],
        "bw": [1.0, -1.0],
    }
)
err = runs.select(e=bt.quat_angular_distance("ax", "ay", "az", "aw", "bx", "by", "bz", "bw"))
print(err.to_pydict())
# {'e': [0.0, 0.0]}
```

Aggregate it like any other column to get a per-log or per-scenario score.

The same sign ambiguity breaks a `group_by`, a `distinct` or an equality join on the components, which treat `q` and `-q` as two rotations. {py:func}`quat_canonicalize <batcher.quat_canonicalize>` normalizes each quaternion and gives it a non-negative `w`, with ties broken the way SciPy's canonical form breaks them, so each rotation has one spelling:

```python
logged = bt.from_pydict({"qx": [0.0, -0.0], "qy": [0.0, -0.0], "qz": [0.6, -0.6], "qw": [0.8, -0.8]})
canon = logged.select(**bt.quat_canonicalize(("qx", "qy", "qz", "qw")))
print(canon.distinct().to_pydict())
# {'qx': [0.0], 'qy': [0.0], 'qz': [0.6], 'qw': [0.8]}
```

Canonicalize before comparing components, not before interpolating: {py:func}`quat_slerp <batcher.quat_slerp>` already takes the short way round from either sign.

## Where this runs

Every function on this page is a `Float64` expression over `Float64` columns. Nothing here introduces a composite type, which has three consequences worth stating:

- A coordinate transform is an ordinary projection, so the optimizer pushes it below a join, prunes it when its output is unused, and fuses it with neighboring arithmetic.
- It spills and shuffles like arithmetic, so a transform over a cluster-scale log needs no special handling and produces the same rows single-node or distributed.
- It streams. A transform in an {py:meth}`iter_batches <batcher.Dataset.iter_batches>` pipeline never materializes the sweep.

The arithmetic itself runs in Rust, in the `bc-spatial` crate. The JIT declines this family and falls back to the interpreter, which is deliberate: the kernels call transcendental functions whose bit-for-bit agreement across two tiers is a claim nothing proves, and the interpreter's loop is already tight.

### On a cluster

Because every function here is a row-wise expression, a distributed query computes exactly what a single node does, row for row, with no operator-specific machinery. [`tests/integration/test_geo_distributed.py`](https://github.com/stephenoffer/batcher/blob/main/tests/integration/test_geo_distributed.py) runs rotations and voxel keys alongside the geospatial functions over four workers and compares against `distributed=False`.

## Requirements and limitations

- The roll, pitch and yaw functions use the intrinsic Z-Y-X sequence, with roll about X, pitch about Y and yaw about Z. The `*_euler_seq*` functions take any of the 12 axis orders, intrinsic or extrinsic.
- {py:func}`quat_to_euler <batcher.quat_to_euler>` and {py:func}`quat_to_euler_seq <batcher.quat_to_euler_seq>` report the third angle as zero at gimbal lock and fold the whole rotation into the first. That keeps each function single-valued. It does not make the decomposition unique, because nothing can, and it does not make it continuous: a rotation passing through the lock moves the reported first and third angles abruptly while the rotation itself changes smoothly. Interpolate, average, difference and learn on quaternions, and convert to angles only to report.
- {py:func}`quat_from_rotmat_x <batcher.quat_from_rotmat_x>` returns null for a matrix more than `1e-4` from orthonormal with determinant 1. {py:func}`quat_from_rotmat_nearest <batcher.quat_from_rotmat_nearest>` repairs a drifted matrix instead, and refuses only a non-finite entry or a determinant that is not positive.
- These are Cartesian and answer in the coordinates' own units. A `lat`/`lon` column wants {doc}`/user-guide/analyze/domains/geospatial` instead.

## See also

- {doc}`robot-learning` for reading logs, aligning sensors and cutting training windows.
- {doc}`/api/relational/domains/spatial` enumerates every function on this page.
- {doc}`/user-guide/analyze/joins` for `join_asof`, which is how sensor streams are aligned before they are interpolated.
- {doc}`/api/relational/io` for the MCAP, MDF4 and point-cloud readers.
- {doc}`/user-guide/analyze/domains/geospatial` for geometry on the Earth's surface.
- {doc}`/user-guide/analyze/time-series` for as-of alignment and smoothing on irregular feeds.
