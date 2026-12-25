"""Upright 3D boxes: how much two overlap, and which points fall inside one."""

from __future__ import annotations

from batcher.plan.expr_ir import Expr
from batcher.plan.functions.spatial._build import Numeric, Point, spatial_call, value

__all__ = ["box_3d_contains", "box_3d_iou", "box_3d_iou_bev"]

#: An upright box as its center, its size, and its heading about Z in radians:
#: ``(x, y, z, length, width, height, yaw)``. Length runs along the heading.
Box3D = tuple[Numeric, Numeric, Numeric, Numeric, Numeric, Numeric, Numeric]


def box_3d_iou(a: Box3D, b: Box3D) -> Expr:
    """Measure the overlap of two upright boxes as intersection over union of volume.

    The matching score 3D object detection is evaluated with. Both boxes must be in the same
    frame, and ``z`` is the box's middle. KITTI stores the bottom face instead, so add half
    the height to one of its boxes first.

    Args:
        a: The first box, as ``(x, y, z, length, width, height, yaw)``.
        b: The second box, in the same layout.

    Returns:
        The overlap on ``[0, 1]``, null when either box has a size that is not positive.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> ds = bt.from_pydict({"x": [0.0, 1.0, 9.0]})
            >>> unit = (0.0, 0.0, 2.0, 2.0, 2.0, 0.0)
            >>> got = ds.select(iou=bt.box_3d_iou(("x", *unit), (0.0, *unit)).round(4))
            >>> got.to_pydict()
            {'iou': [1.0, 0.3333, 0.0]}
    """
    return spatial_call("box_3d_iou", *a, *b)


def box_3d_iou_bev(a: Box3D, b: Box3D) -> Expr:
    """Measure the overlap of two upright boxes seen from above, ignoring height.

    The bird's-eye-view score. It is the forgiving one of the pair: a detector that places a
    car correctly on the road and misjudges its height still matches.

    Args:
        a: The first box, as ``(x, y, z, length, width, height, yaw)``.
        b: The second box, in the same layout.

    Returns:
        The overlap on ``[0, 1]``, null when either box has a size that is not positive.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> ds = bt.from_pydict({"z": [0.0, 50.0]})
            >>> size = (2.0, 2.0, 2.0, 0.0)
            >>> got = bt.box_3d_iou_bev((0.0, 0.0, "z", *size), (0.0, 0.0, 0.0, *size))
            >>> ds.select(iou=got).to_pydict()
            {'iou': [1.0, 1.0]}
    """
    return spatial_call("box_3d_iou_bev", *a, *b)


def box_3d_contains(box: Box3D, point: Point) -> Expr:
    """Test whether a point lies inside an upright box, faces included.

    Join a sweep to its labels on the frame, filter on this, and count: that is how many
    lidar returns support each label, the usual test for a label worth training on.

    Args:
        box: The box, as ``(x, y, z, length, width, height, yaw)``.
        point: The point, as ``(x, y, z)``, in the box's frame of reference.

    Returns:
        True where the point is inside, null where any input is null.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> ds = bt.from_pydict({"px": [1.9, 2.1], "py": [0.0, 0.0], "pz": [0.0, 0.0]})
            >>> car = (0.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0)
            >>> ds.select(hit=bt.box_3d_contains(car, ("px", "py", "pz"))).to_pydict()
            {'hit': [True, False]}
    """
    cx, cy, cz, length, width, height, yaw = (value(v) for v in box)
    x, y, z = (value(v) for v in point)
    dx, dy = x - cx, y - cy
    along = dx * yaw.cos() + dy * yaw.sin()
    across = dy * yaw.cos() - dx * yaw.sin()
    return (
        (along.abs() * 2.0 <= length)
        & (across.abs() * 2.0 <= width)
        & ((z - cz).abs() * 2.0 <= height)
    )
