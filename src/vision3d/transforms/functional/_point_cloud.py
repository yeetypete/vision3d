"""Functional kernels for point cloud transforms."""

import math

import torch
from torch import Tensor

from vision3d.tensors import PointCloud3D

from ._registry import _get_kernel, register_kernel


def shuffle_points(inpt: Tensor) -> Tensor:
    """Randomly shuffle the points of a point cloud.

    Dispatcher entry point. Type-specific kernels are registered below.

    Args:
        inpt: Input tensor.

    Returns:
        Shuffled tensor.

    Raises:
        TypeError: If ``inpt`` is not an instance of
            :class:`~vision3d.tensors.PointCloud3D`.
    """  # noqa: DOC502
    kernel = _get_kernel(shuffle_points, type(inpt))
    return kernel(inpt)


def shuffle_points_point_cloud(points: Tensor) -> Tensor:
    """Randomly permute point order.

    Args:
        points: Point cloud ``[N, 3+C]``.

    Returns:
        Permuted point cloud with the same shape.
    """
    return points[torch.randperm(points.shape[0], device=points.device)]


@register_kernel(shuffle_points, PointCloud3D)
def _shuffle_points_kernel(points: Tensor) -> Tensor:
    return shuffle_points_point_cloud(points)


def sample_points(inpt: Tensor, *, n: int) -> Tensor:
    """Randomly sample a point cloud to ``n`` points.

    Dispatcher entry point. Type-specific kernels are registered below.

    Args:
        inpt: Input tensor.
        n: Target number of points.

    Returns:
        Sampled tensor.

    Raises:
        TypeError: If ``inpt`` is not an instance of
            :class:`~vision3d.tensors.PointCloud3D`.
    """  # noqa: DOC502
    kernel = _get_kernel(sample_points, type(inpt))
    return kernel(inpt, n=n)


def sample_points_point_cloud(points: Tensor, *, n: int) -> Tensor:
    """Randomly subsample (or oversample with replacement) to ``n`` points.

    Args:
        points: Point cloud ``[N, 3+C]``.
        n: Target number of points. If ``N >= n``, a random subset is
            selected. Otherwise points are sampled with replacement.

    Returns:
        Sampled point cloud ``[n, 3+C]``.
    """
    num_points = points.shape[0]
    if num_points >= n:
        indices = torch.randperm(num_points, device=points.device)[:n]
    else:
        indices = torch.randint(0, num_points, (n,), device=points.device)
    return points[indices]


@register_kernel(sample_points, PointCloud3D)
def _sample_points_kernel(points: Tensor, *, n: int) -> Tensor:
    return sample_points_point_cloud(points, n=n)


def jitter_points(inpt: Tensor, *, sigma: float) -> Tensor:
    """Add Gaussian noise to the xyz coordinates of a point cloud.

    Dispatcher entry point. Type-specific kernels are registered below.

    Args:
        inpt: Input tensor.
        sigma: Standard deviation of the noise.

    Returns:
        Jittered tensor.

    Raises:
        TypeError: If ``inpt`` is not an instance of
            :class:`~vision3d.tensors.PointCloud3D`.
    """  # noqa: DOC502
    kernel = _get_kernel(jitter_points, type(inpt))
    return kernel(inpt, sigma=sigma)


def jitter_points_point_cloud(points: Tensor, *, sigma: float) -> Tensor:
    """Add Gaussian noise to point xyz coordinates.

    Args:
        points: Point cloud ``[N, 3+C]``.
        sigma: Standard deviation of the noise.

    Returns:
        Jittered point cloud with the same shape. Non-xyz features
        are unchanged.
    """
    out = points.clone()
    out[:, :3] += torch.randn_like(out[:, :3]) * sigma
    return out


@register_kernel(jitter_points, PointCloud3D)
def _jitter_points_kernel(points: Tensor, *, sigma: float) -> Tensor:
    return jitter_points_point_cloud(points, sigma=sigma)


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
        axis: Vector ``[3]`` the window is measured around. Need not be
            normalized.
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
    The zero angle lies along an arbitrary but fixed direction in that
    plane, so ``center`` should be sampled uniformly. Points on the axis
    itself count as inside.

    Args:
        points: Point cloud ``[N, 3+C]``.
        axis: Vector ``[3]`` the window is measured around. Need not be
            normalized.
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
