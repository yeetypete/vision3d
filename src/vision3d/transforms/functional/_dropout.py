"""Kernels for camera and lidar dropout."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from vision3d.tensors import CameraImages, PointCloud3D

from ._registry import _get_kernel, register_kernel


def _empty_cameras(images: Tensor) -> Tensor:
    """Return which cameras hold no data.

    Dropped cameras are zero-filled (see :func:`drop_cameras`), so a camera
    whose image is entirely zero is treated as dropped.

    Args:
        images: Multi-camera images ``[..., C, H, W]``.

    Returns:
        Bool mask ``[...]``, ``True`` where a camera's image is all zeros.
    """
    return (images.flatten(-3) == 0).all(dim=-1)


def drop_cameras(inpt: Tensor, *, indices: Sequence[int]) -> Tensor:
    """Zero-fill the images of the cameras at ``indices``.

    Dispatcher entry point. Type-specific kernels are registered below.

    Args:
        inpt: Input tensor.
        indices: Indices of the cameras to drop, e.g. a list or tuple of
            ints. May be empty.

    Returns:
        Tensor with the dropped cameras zero-filled.

    Raises:
        TypeError: If ``inpt`` is not an instance of
            :class:`~vision3d.tensors.CameraImages`.
    """  # noqa: DOC502
    kernel = _get_kernel(drop_cameras, type(inpt))
    return kernel(inpt, indices=indices)


def drop_cameras_camera_images(images: Tensor, *, indices: Sequence[int]) -> Tensor:
    """Zero-fill the images of the cameras at ``indices``.

    Shapes are unchanged, so dropped samples still collate with others.

    Args:
        images: Multi-camera images ``[N, C, H, W]``.
        indices: Indices of the cameras to drop, e.g. a list or tuple of
            ints. May be empty.

    Returns:
        Images ``[N, C, H, W]`` with the selected cameras set to zero.
    """
    out = images.clone()
    # Index with a tensor: a tuple would be read as a multi-dim index.
    idx = torch.as_tensor(indices, dtype=torch.long, device=images.device)
    out[idx] = 0
    return out


@register_kernel(drop_cameras, CameraImages)
def _drop_cameras_kernel(images: Tensor, *, indices: Sequence[int]) -> Tensor:
    return drop_cameras_camera_images(images, indices=indices)


def crop_sector_points(
    inpt: Tensor,
    *,
    axis: Tensor,
    center: float,
    fov: float,
    invert: bool = False,
) -> Tensor:
    """Keep (or drop) the points inside an angular window around ``axis``.

    Dispatcher entry point. Type-specific kernels are registered below.

    Args:
        inpt: Input tensor.
        axis: Vector ``[3]`` the window is measured around.
        center: Angle of the window center in radians.
        fov: Angular width of the window in radians.
        invert: If ``True``, drop the points inside the window instead of
            keeping them.

    Returns:
        Cropped tensor.

    Raises:
        TypeError: If ``inpt`` is not an instance of
            :class:`~vision3d.tensors.PointCloud3D`.
    """  # noqa: DOC502
    kernel = _get_kernel(crop_sector_points, type(inpt))
    return kernel(inpt, axis=axis, center=center, fov=fov, invert=invert)


def crop_sector_points_point_cloud(
    points: Tensor,
    *,
    axis: Tensor,
    center: float,
    fov: float,
    invert: bool = False,
) -> Tensor:
    """Keep (or drop) the points inside an angular window around ``axis``.

    Points are projected onto the plane perpendicular to ``axis`` through
    the origin. A point is inside the window if the angle between its
    projection and the window center direction is at most ``fov / 2``.

    Args:
        points: Point cloud ``[N, 3+C]``.
        axis: Vector ``[3]`` the window is measured around.
        center: Angle of the window center in radians.
        fov: Angular width of the window in radians. ``fov >= 2 * pi``
            selects every point.
        invert: If ``True``, drop the points inside the window instead of
            keeping them.

    Returns:
        Point cloud ``[M, 3+C]`` with ``M <= N``. Non-xyz features are
        kept for the remaining points.
    """
    if fov >= 2 * math.pi:
        inside = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
    else:
        xyz = points[:, :3]
        a = axis.to(xyz)
        a = a / a.norm()
        # Orthonormal basis (u, v) of the plane perpendicular to a, seeded by
        # the coordinate axis of the points' frame least aligned with a.
        e = torch.zeros_like(a)
        e[a.abs().argmin()] = 1.0
        u = e - (e @ a) * a
        u = u / u.norm()
        v = torch.linalg.cross(a, u)
        direction = math.cos(center) * u + math.sin(center) * v
        proj = xyz - (xyz @ a)[:, None] * a
        inside = proj @ direction >= proj.norm(dim=1) * math.cos(fov / 2)
    return points[~inside if invert else inside]


@register_kernel(crop_sector_points, PointCloud3D)
def _crop_sector_points_kernel(
    points: Tensor, *, axis: Tensor, center: float, fov: float, invert: bool = False
) -> Tensor:
    return crop_sector_points_point_cloud(
        points, axis=axis, center=center, fov=fov, invert=invert
    )


def drop_points(inpt: Tensor) -> Tensor:
    """Drop every point of a point cloud.

    Dispatcher entry point. Type-specific kernels are registered below.

    Args:
        inpt: Input tensor.

    Returns:
        Empty tensor with the same number of columns.

    Raises:
        TypeError: If ``inpt`` is not an instance of
            :class:`~vision3d.tensors.PointCloud3D`.
    """  # noqa: DOC502
    kernel = _get_kernel(drop_points, type(inpt))
    return kernel(inpt)


def drop_points_point_cloud(points: Tensor) -> Tensor:
    """Drop every point of a point cloud.

    Args:
        points: Point cloud ``[N, 3+C]``.

    Returns:
        Empty point cloud ``[0, 3+C]`` with the same dtype and device.
    """
    return points[:0].clone()


@register_kernel(drop_points, PointCloud3D)
def _drop_points_kernel(points: Tensor) -> Tensor:
    return drop_points_point_cloud(points)
