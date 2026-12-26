# Rigid-body reference

Every rotation and pose function, grouped by what it does. This page is the lookup table.
To learn these rather than look them up, start with
{doc}`/user-guide/analyze/domains/robotics`.

A rotation is four numbers and a pose is seven, and both live in ordinary `Float64`
columns rather than a composite type. That is what makes a coordinate-frame transform an
ordinary projection: the optimizer pushes it down, the executor spills it, and the
shuffle moves it, all without unpacking anything.

## Conventions

Every function on this page assumes the following, which are the ROS and SciPy
conventions:

| Question | Answer |
|---|---|
| Quaternion component order | `(x, y, z, w)`, scalar **last** |
| Handedness | Right-handed |
| What a rotation does | Moves the vector, not the axes |
| Euler sequence | Intrinsic Z-Y-X: yaw about Z, pitch about Y, roll about X. The `*_euler_seq*` functions below take any of the other 23 |
| Pose layout | Translation `(tx, ty, tz)` first, then rotation `(qx, qy, qz, qw)` |
| Pose application | Rotate, then translate |

Scalar-last is the one that bites. ROS, SciPy and Eigen's storage order put `w` last.
nuScenes, the Waymo protos and Eigen's *constructor* put it first. Read a quaternion out of
one and pass it to the other and you get a different, entirely plausible rotation, with
nothing anywhere able to detect the mistake. Every function here takes the four components
as separate arguments so the order is written at the call site.

A quaternion whose components are all zero names no rotation. Every function returns
null for one rather than raising, so a single unrecoverable pose cannot end a scan over
the rest of the log. {py:func}`quat_norm <batcher.quat_norm>` is the exception, and is
how you find those rows.

```{eval-rst}
.. currentmodule:: batcher
```

## Whole rotations and whole poses

Start here. Each of these returns a mapping of column name to expression, so a whole
transform is one call splatted into
{py:meth}`with_columns <batcher.Dataset.with_columns>`. They compose the component
functions below and add no new engine surface.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   pose_interpolate
   quat_from_euler
   quat_from_rot6d
   quat_from_rotvec
   quat_inverse
   quat_multiply
   quat_normalize
   quat_slerp
   quat_to_euler
   quat_to_rot6d
   quat_to_rotvec
   se3_compose
   se3_inverse
   se3_inverse_transform
   se3_transform
```

## Applying a pose to a point

The component functions behind {py:func}`se3_transform <batcher.se3_transform>`. Reach
for these directly when you want one coordinate rather than three, which a filter
usually does.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   se3_inverse_transform_x
   se3_inverse_transform_y
   se3_inverse_transform_z
   se3_transform_x
   se3_transform_y
   se3_transform_z
```

## Rotating a vector

Rotation with no translation. The right choice for a velocity, an acceleration or a
surface normal, all of which turn with a frame but do not move with it. A position wants
the pose functions above.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   quat_inverse_rotate_x
   quat_inverse_rotate_y
   quat_inverse_rotate_z
   quat_rotate_x
   quat_rotate_y
   quat_rotate_z
```

## Reading a rotation

Turning a quaternion into a number you can filter, group or report on.
{py:func}`quat_to_yaw <batcher.quat_to_yaw>` is the one most queries want: a ground
vehicle is near-level almost always, so yaw is the whole of its orientation for most
purposes.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   quat_angle
   quat_angular_distance
   quat_norm
   quat_to_pitch
   quat_to_roll
   quat_to_yaw
```

## Building a rotation

From Euler angles, which is what an IMU or a map annotation publishes, or from a 3x3
matrix, which is what a calibration file usually carries. Matrix arguments are
row-major.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   quat_from_euler_w
   quat_from_euler_x
   quat_from_euler_y
   quat_from_euler_z
   quat_from_rotmat_w
   quat_from_rotmat_x
   quat_from_rotmat_y
   quat_from_rotmat_z
```

## Other Euler sequences

Euler angles in any of the 12 axis orders, intrinsic or extrinsic, named SciPy's way: an uppercase sequence such as `"ZXZ"` is intrinsic and a lowercase one such as `"xyz"` is extrinsic. The default, `"ZYX"`, is the convention of every other function on this page. The angles come back in sequence order, and at gimbal lock the third is zero.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   quat_from_euler_seq
   quat_from_euler_seq_w
   quat_from_euler_seq_x
   quat_from_euler_seq_y
   quat_from_euler_seq_z
   quat_to_euler_seq
   quat_to_euler_seq_first
   quat_to_euler_seq_second
   quat_to_euler_seq_third
```

## Boxes and cameras

An upright box is `(x, y, z, length, width, height, yaw)`, with `z` at its middle and length along its heading. {py:func}`box_3d_iou <batcher.box_3d_iou>` and {py:func}`box_3d_iou_bev <batcher.box_3d_iou_bev>` score how much two overlap, and {py:func}`box_3d_contains <batcher.box_3d_contains>` tests a point. {py:func}`camera_project <batcher.camera_project>` and {py:func}`camera_unproject <batcher.camera_unproject>` move between a camera's optical frame and its pixels.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   box_3d_contains
   box_3d_iou
   box_3d_iou_bev
   camera_project
   camera_unproject
```

## Checking and repairing a rotation

{py:func}`quat_from_rotmat_x <batcher.quat_from_rotmat_x>` refuses a matrix more than `1e-4` from being a rotation. {py:func}`rotmat_orthogonality_error <batcher.rotmat_orthogonality_error>` and {py:func}`rotmat_determinant <batcher.rotmat_determinant>` report the two quantities it checks, and {py:func}`quat_from_rotmat_nearest <batcher.quat_from_rotmat_nearest>` returns the nearest rotation to a matrix that has drifted past it. {py:func}`quat_canonicalize <batcher.quat_canonicalize>` gives each rotation one sign, so grouping or joining on quaternion components treats `q` and `-q` as the one rotation they are.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   quat_canonicalize
   quat_from_rotmat_nearest
   quat_from_rotmat_nearest_w
   quat_from_rotmat_nearest_x
   quat_from_rotmat_nearest_y
   quat_from_rotmat_nearest_z
   rotmat_determinant
   rotmat_orthogonality_error
```

## Combining and interpolating rotations

Sensor fusion runs on {py:func}`quat_slerp_x <batcher.quat_slerp_x>` and its siblings.
Poses arrive at the localizer's rate and measurements at each sensor's, so almost every
measurement needs the pose *between* two logged poses.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   quat_inverse_w
   quat_inverse_x
   quat_inverse_y
   quat_inverse_z
   quat_multiply_w
   quat_multiply_x
   quat_multiply_y
   quat_multiply_z
   quat_normalize_w
   quat_normalize_x
   quat_normalize_y
   quat_normalize_z
   quat_slerp_w
   quat_slerp_x
   quat_slerp_y
   quat_slerp_z
```

## Distances and directions

The measurements a point cloud is filtered and bucketed by, once its points are in
whichever frame the question is asked in.
{py:func}`voxel_index <batcher.voxel_index>` is the bucketing one: it turns
downsampling into an ordinary `group_by`. These are Cartesian and answer in the
coordinates' own units. A `lat`/`lon` column wants
{py:func}`st_distance_sphere <batcher.st_distance_sphere>` from
{doc}`/api/relational/domains/geospatial` instead.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   azimuth_3d
   distance_3d
   elevation_3d
   norm_3d
   voxel_index
```

## See also

- {doc}`/user-guide/analyze/domains/robotics` teaches these against a worked example.
- {doc}`/api/relational/domains/geospatial` for geometry on the Earth's surface.
- {doc}`/api/relational/io` for the MCAP, MDF4 and point-cloud readers that produce
  these columns.
