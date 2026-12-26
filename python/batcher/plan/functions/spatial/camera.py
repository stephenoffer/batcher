"""The pinhole camera: from a 3D point to the pixel it lands on, and back."""

from __future__ import annotations

from batcher.plan.expr_ir import Expr, when
from batcher.plan.functions.spatial._build import Numeric, Point, value

__all__ = ["camera_project", "camera_unproject"]

#: A pinhole camera's intrinsics in pixels: ``(fx, fy, cx, cy)``.
Intrinsics = tuple[Numeric, Numeric, Numeric, Numeric]

#: OpenCV's distortion coefficients, in its order: ``(k1, k2, p1, p2, k3)``. ROS calls the
#: same model ``plumb_bob``.
Distortion = tuple[Numeric, Numeric, Numeric, Numeric, Numeric]


def camera_project(
    point: Point,
    intrinsics: Intrinsics,
    distortion: Distortion | None = None,
    *,
    prefix: str = "",
) -> dict[str, Expr]:
    """Project a camera-frame point onto the image, as three named columns.

    The point must be in the camera's *optical* frame: Z forward, X right, Y down. Move a
    lidar return there first with `se3_inverse_transform`.

    A point behind the camera has no pixel, so its ``u`` and ``v`` are null. A pixel outside
    the image is returned as it is; filter on the image's width and height. With
    `distortion`, do that before trusting a pixel near the edge, because the polynomial is
    only fitted inside the field of view and folds far points back into the frame.

    Args:
        point: The point, as ``(x, y, z)`` in the camera's optical frame.
        intrinsics: ``(fx, fy, cx, cy)`` in pixels.
        distortion: OpenCV's ``(k1, k2, p1, p2, k3)``, or ``None`` for a rectified image.
        prefix: Prepended to each output column name.

    Returns:
        A mapping of ``u``, ``v`` and ``depth`` (each with `prefix`) to the pixel column,
        the pixel row, and the distance along the optical axis.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> ds = bt.from_pydict({"x": [1.0, 1.0], "y": [0.5, 0.5], "z": [2.0, -2.0]})
            >>> camera = (100.0, 100.0, 320.0, 240.0)
            >>> ds.select(**bt.camera_project(("x", "y", "z"), camera)).to_pydict()
            {'u': [370.0, None], 'v': [265.0, None], 'depth': [2.0, -2.0]}
    """
    x, y, z = (value(c) for c in point)
    fx, fy, cx, cy = (value(c) for c in intrinsics)
    ahead = when(z > 0.0).then(z).otherwise(None)
    a, b = x / ahead, y / ahead
    if distortion is not None:
        k1, k2, p1, p2, k3 = (value(c) for c in distortion)
        r2 = a * a + b * b
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        a, b = (
            a * radial + 2.0 * p1 * a * b + p2 * (r2 + 2.0 * a * a),
            b * radial + p1 * (r2 + 2.0 * b * b) + 2.0 * p2 * a * b,
        )
    return {f"{prefix}u": fx * a + cx, f"{prefix}v": fy * b + cy, f"{prefix}depth": z}


def camera_unproject(
    pixel: tuple[Numeric, Numeric],
    depth: Numeric,
    intrinsics: Intrinsics,
    *,
    prefix: str = "",
) -> dict[str, Expr]:
    """Lift a pixel with a known depth back to a 3D point, as three named columns.

    How a depth image becomes a point cloud. The image must be rectified: undoing lens
    distortion has no closed form, so rectify first or project with `camera_project`.

    Args:
        pixel: The pixel, as ``(u, v)``.
        depth: The distance along the optical axis, not along the ray.
        intrinsics: ``(fx, fy, cx, cy)`` in pixels.
        prefix: Prepended to each output column name.

    Returns:
        A mapping of ``x``, ``y`` and ``z`` (each with `prefix`) to the point in the
        camera's optical frame.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> ds = bt.from_pydict({"u": [370.0], "v": [265.0], "d": [2.0]})
            >>> camera = (100.0, 100.0, 320.0, 240.0)
            >>> ds.select(**bt.camera_unproject(("u", "v"), "d", camera)).to_pydict()
            {'x': [1.0], 'y': [0.5], 'z': [2.0]}
    """
    u, v = (value(c) for c in pixel)
    fx, fy, cx, cy = (value(c) for c in intrinsics)
    z = value(depth)
    return {f"{prefix}x": (u - cx) / fx * z, f"{prefix}y": (v - cy) / fy * z, f"{prefix}z": z * 1.0}
