"""Rotations in the forms a policy or an optimizer works in: rotation vectors and 6D.

A quaternion is a poor thing to regress. It has a sign that means nothing and a length that
must be one, so a network's output is almost never a rotation. Learned policies predict the
six-number form instead, and controllers and pose optimizers use the rotation vector. Both
convert here to and from the ``(x, y, z, w)`` quaternion everything else in this package takes.

These are compositions of the quaternion primitives and introduce no IR node.
"""

from __future__ import annotations

from batcher.plan.expr_ir.constructors import when
from batcher.plan.expr_ir.core import Expr
from batcher.plan.functions.scalar import arctan2
from batcher.plan.functions.spatial._build import Numeric, Quaternion, value
from batcher.plan.functions.spatial.quaternion import (
    quat_from_rotmat_w,
    quat_from_rotmat_x,
    quat_from_rotmat_y,
    quat_from_rotmat_z,
)
from batcher.plan.functions.spatial.rotate import (
    quat_inverse_rotate_x,
    quat_inverse_rotate_y,
    quat_inverse_rotate_z,
)
from batcher.plan.functions.spatial.vectors import norm_3d

__all__ = ["quat_from_rot6d", "quat_from_rotvec", "quat_to_rot6d", "quat_to_rotvec"]

#: Six numbers holding the first two rows of a rotation matrix, row by row.
Rot6d = tuple[Numeric, Numeric, Numeric, Numeric, Numeric, Numeric]


def quat_to_rotvec(q: Quaternion, *, prefix: str = "") -> dict[str, Expr]:
    """Read a rotation as a rotation vector, as three named columns.

    The vector points along the rotation's axis and its length is the angle in radians, at
    most pi. This is the axis-angle form robot controllers take as an orientation command.
    ``q`` and ``-q`` are the same rotation and give the same vector.

    Args:
        q: The rotation, as ``(qx, qy, qz, qw)``.
        prefix: Prepended to each output column name.

    Returns:
        A mapping of ``rx``/``ry``/``rz`` (each with `prefix`) to the vector's components,
        null for an all-zero quaternion.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> ds = bt.from_pydict({"qx": [0.0], "qy": [0.0], "qz": [1.0], "qw": [1.0]})
            >>> got = ds.select(**bt.quat_to_rotvec(("qx", "qy", "qz", "qw")))
            >>> got.with_columns(rz=bt.col("rz").round(4)).to_pydict()
            {'rx': [0.0], 'ry': [0.0], 'rz': [1.5708]}
    """
    x, y, z, w = (value(c).cast("float64") for c in q)
    length = norm_3d((x, y, z))
    angle = 2.0 * arctan2(length, w.abs())
    # A zero axis is the identity, unless the scalar is zero too and names no rotation. Testing
    # for zero, not for more than zero, sends a null length to the branch that stays null.
    still = when(w != 0.0).then(0.0).otherwise(None)
    scale = when(length == 0.0).then(still).otherwise(angle / length)
    signed = when(w < 0.0).then(-scale).otherwise(scale)
    return {f"{prefix}r{axis}": c * signed for axis, c in zip("xyz", (x, y, z), strict=True)}


def quat_from_rotvec(rx: Numeric, ry: Numeric, rz: Numeric, *, prefix: str = "") -> dict[str, Expr]:
    """Build a rotation from a rotation vector, as four named columns.

    Args:
        rx: The vector's X component, in radians.
        ry: The vector's Y component, in radians.
        rz: The vector's Z component, in radians.
        prefix: Prepended to each output column name.

    Returns:
        A mapping of ``qx``/``qy``/``qz``/``qw`` (each with `prefix`) to the rotation. A zero
        vector is the identity.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> ds = bt.from_pydict({"rx": [0.0], "ry": [0.0], "rz": [0.0]})
            >>> ds.select(**bt.quat_from_rotvec("rx", "ry", "rz")).to_pydict()
            {'qx': [0.0], 'qy': [0.0], 'qz': [0.0], 'qw': [1.0]}
    """
    parts = [value(c).cast("float64") for c in (rx, ry, rz)]
    angle = norm_3d((parts[0], parts[1], parts[2]))
    scale = when(angle == 0.0).then(0.5).otherwise((angle / 2.0).sin() / angle)
    out = {f"{prefix}q{axis}": c * scale for axis, c in zip("xyz", parts, strict=True)}
    return {**out, f"{prefix}qw": (angle / 2.0).cos()}


def quat_to_rot6d(q: Quaternion, *, prefix: str = "") -> dict[str, Expr]:
    """Read a rotation in the continuous 6D form learned policies predict.

    The six numbers are the first two **rows** of the rotation matrix, row by row, which is
    the layout PyTorch3D's ``matrix_to_rotation_6d`` uses. Some code lays out the first two
    *columns* instead. Those are the rows of the inverse rotation, so pass the result of
    `quat_inverse` to get them.

    Args:
        q: The rotation, as ``(qx, qy, qz, qw)``.
        prefix: Prepended to each output column name.

    Returns:
        A mapping of ``r0`` to ``r5`` (each with `prefix`) to the six numbers.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> ds = bt.from_pydict({"qx": [0.0], "qy": [0.0], "qz": [0.0], "qw": [1.0]})
            >>> six = ds.select(**bt.quat_to_rot6d(("qx", "qy", "qz", "qw")))
            >>> list(six.to_pydict().values())
            [[1.0], [0.0], [0.0], [0.0], [1.0], [0.0]]
    """
    # A row of a rotation matrix is the inverse rotation applied to that axis.
    turned = (quat_inverse_rotate_x, quat_inverse_rotate_y, quat_inverse_rotate_z)
    rows = [turn(*q, *axis) for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)) for turn in turned]
    return {f"{prefix}r{i}": c for i, c in enumerate(rows)}


def quat_from_rot6d(r: Rot6d, *, prefix: str = "") -> dict[str, Expr]:
    """Build a rotation from the continuous 6D form, as four named columns.

    The two rows need not be unit length or perpendicular. They are orthonormalized the way
    the form is defined, first row first, so a network's raw output is a valid input.

    Args:
        r: The six numbers, laid out as `quat_to_rot6d` writes them.
        prefix: Prepended to each output column name.

    Returns:
        A mapping of ``qx``/``qy``/``qz``/``qw`` (each with `prefix`) to the rotation, null
        where the two rows are zero or parallel and so name no rotation.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> ds = bt.from_pydict({f"r{i}": [v] for i, v in enumerate([2.0, 0, 0, 1.0, 3.0, 0])})
            >>> ds.select(**bt.quat_from_rot6d(tuple(ds.columns))).to_pydict()
            {'qx': [0.0], 'qy': [0.0], 'qz': [0.0], 'qw': [1.0]}
    """
    parts = [value(c).cast("float64") for c in r]
    first = _unit(parts[:3])
    along = sum((a * b for a, b in zip(first[1:], parts[4:], strict=True)), first[0] * parts[3])
    second = _unit([b - along * a for a, b in zip(first, parts[3:], strict=True)])
    third = [
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    ]
    matrix = (*first, *second, *third)
    return {
        f"{prefix}qx": quat_from_rotmat_x(*matrix),
        f"{prefix}qy": quat_from_rotmat_y(*matrix),
        f"{prefix}qz": quat_from_rotmat_z(*matrix),
        f"{prefix}qw": quat_from_rotmat_w(*matrix),
    }


def _unit(v: list[Expr]) -> list[Expr]:
    length = norm_3d((v[0], v[1], v[2]))
    return [when(length > 0.0).then(c / length).otherwise(None) for c in v]
