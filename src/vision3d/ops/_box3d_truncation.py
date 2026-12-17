"""Fraction of 3D bounding boxes outside a camera's field of view."""

import torch
from torch import Tensor

from vision3d.tensors import BoundingBox3DFormat
from vision3d.tensors._camera import _check_image_size

from ._project_box3d import _box_faces_in_camera, _clip_polygons, _fov_planes, _promote


def box3d_truncation(
    boxes: Tensor,
    format: BoundingBox3DFormat,
    extrinsics: Tensor,
    intrinsics: Tensor,
    image_size: tuple[int, int],
) -> Tensor:
    """Fraction of the volume of 3D bounding boxes outside a camera's view.

    The field of view is the pyramid from the camera center through the image
    borders, as in :func:`project_box3d_to_image`. The part of a box behind
    the camera is outside it. Unlike the projected image area, the volume does
    not depend on a near clipping plane, and it stays meaningful for boxes
    next to the camera, whose nearest parts would dominate a projection.

    The truncation is geometric: it ignores occlusion, and it is not the share
    of the image a box covers. A box beside the camera can fill most of the
    image and still have most of its volume outside the field of view.

    The camera is a pinhole without lens distortion, as in
    :func:`project_to_image`. The op computes in at least double precision,
    as the volume of a small box far from the camera is a small difference of
    large terms.

    Args:
        boxes: 3D bounding boxes in the source frame ``[N, K]``.
        format: Format of the bounding boxes.
        extrinsics: Source-to-camera transformations ``[..., 4, 4]``, such
            as the ``[C, 4, 4]`` :class:`~vision3d.tensors.CameraExtrinsics`
            of ``C`` cameras.
        intrinsics: Camera intrinsic matrices ``[..., 3, 3]``. Their batch
            dimensions broadcast with those of ``extrinsics``. As in
            :func:`project_to_image`, the last row is not used.
        image_size: Image height and width in pixels as ``(height, width)``,
            shared by all cameras.

    Returns:
        Truncation ``[..., N]`` in ``[0, 1]`` of each box in each camera: 0
        for a box fully inside the field of view, and 1 for a box fully
        outside. A box with sizes that are zero, or negligible against its
        largest size, falls back to a lower dimension: a flat box (one such
        size) gives the fraction of its surface area outside, a line segment
        (two) the fraction of its length, and a point (three) 0 when it is in
        the field of view and 1 otherwise. A point at the camera center is
        outside. The dtype is that of floating point ``boxes``; integer boxes give
        the promoted floating point dtype of the inputs. The leading
        dimensions ``...`` are the broadcast batch dimensions of the
        cameras, none for a single camera.

    Raises:
        ValueError: If ``image_size`` is not a tuple of two positive ints, or
            the camera matrices do not have the shapes above or do not
            broadcast.
    """  # noqa: DOC502
    _check_image_size(image_size)
    in_dtype = boxes.dtype
    boxes, extrinsics, intrinsics = _promote(boxes, extrinsics, intrinsics)
    out_dtype = in_dtype if in_dtype.is_floating_point else boxes.dtype
    # The volume of a small box far from the camera is a small difference of
    # large terms, so compute in double precision.
    boxes, extrinsics, intrinsics = (
        boxes.double(),
        extrinsics.double(),
        intrinsics.double(),
    )

    whole = _box_faces_in_camera(boxes, format, extrinsics)  # [..., N, 6, 4, 3]
    planes = _fov_planes(intrinsics, image_size)
    polygons = whole
    empty = torch.zeros(whole.shape[:-2], dtype=torch.bool, device=boxes.device)
    for normal in planes:
        polygons, empty = _clip_polygons(polygons, empty, normal, 0.0)
    inside = polygons.masked_fill(empty[..., None, None], 0.0)  # [..., N, 6, 8, 3]
    # Pad the unclipped faces to the clipped size, so that a box fully in
    # view yields bitwise equal measures and a truncation of exactly 0.
    padding = whole[..., -1:, :].expand(*whole.shape[:-2], len(planes), 3)
    whole = torch.cat([whole, padding], dim=-2)  # [..., N, 6, 8, 3]

    # The volume of a solid is one third of the sum over its faces of the
    # vector area dotted with a point on the face, for the camera center as
    # reference point. The faces cut by the field of view lie on planes
    # through it and add nothing, so only box faces count. The factor of one
    # third cancels in the ratio, and so does the sign: a box with a negative
    # size, or a mirroring extrinsic, has inward oriented faces.
    area_whole = _vector_area(whole)  # [..., N, 6, 3]
    area_inside = _vector_area(inside)  # [..., N, 6, 3]
    anchor = whole[..., 0, :]  # [..., N, 6, 3]
    volume_whole = (area_whole * anchor).sum(dim=(-2, -1))
    volume_inside = (area_inside * anchor).sum(dim=(-2, -1))
    surface_whole = area_whole.norm(dim=-1).sum(dim=-1)
    surface_inside = area_inside.norm(dim=-1).sum(dim=-1)

    # A box is flat when its shortest edge is negligible against its longest:
    # its volume is then lost to rounding. Likewise it is a line segment when
    # its two shorter edges are, and a point when all are zero. Edges from
    # corner 0 to corners 1, 3 and 4, as the first face is (0, 3, 2, 1) and
    # the third (0, 4, 7, 3).
    corner = whole[..., 0, 0, :]  # [..., N, 3]
    ends = torch.stack(
        [whole[..., 0, 3, :], whole[..., 0, 1, :], whole[..., 2, 1, :]], dim=-2
    )  # [..., N, 3, 3]
    lengths = (ends - corner.unsqueeze(-2)).norm(dim=-1)  # [..., N, 3]
    shortest, middle, longest = lengths.sort(dim=-1).values.unbind(dim=-1)
    rel_tol = torch.finfo(boxes.dtype).eps ** 0.5
    solid = shortest > rel_tol * longest
    flat = middle > rel_tol * longest
    linear = longest > 0

    # A segment lies along one of the edges from corner 0, and the others
    # have no length. Its clipped polygon runs along it and back.
    segments = torch.stack([corner.unsqueeze(-2).expand_as(ends), ends], dim=-2)
    seg_empty = torch.zeros(ends.shape[:-1], dtype=torch.bool, device=boxes.device)
    for normal in planes:
        segments, seg_empty = _clip_polygons(segments, seg_empty, normal, 0.0)
    perimeter = (segments.roll(-1, dims=-2) - segments).norm(dim=-1).sum(dim=-1)
    length_whole = lengths.sum(dim=-1)
    length_inside = (perimeter / 2).masked_fill(seg_empty, 0.0).sum(dim=-1)

    # A point is in view in front of the camera, on the inner side of every
    # field-of-view plane.
    point_in_view = corner[..., 2] > 0
    for normal in planes:
        dist = (corner * normal[..., 0, 0, :]).sum(dim=-1)  # [..., N]
        point_in_view = point_in_view & (dist >= 0)

    ones = torch.ones_like(volume_whole)
    measure_whole = torch.where(
        solid,
        volume_whole,
        torch.where(flat, surface_whole, torch.where(linear, length_whole, ones)),
    )
    measure_inside = torch.where(
        solid,
        volume_inside,
        torch.where(
            flat,
            surface_inside,
            torch.where(linear, length_inside, point_in_view.to(ones.dtype)),
        ),
    )
    tiny = torch.finfo(boxes.dtype).tiny
    ratio = measure_inside / torch.where(
        measure_whole.abs() > tiny, measure_whole, torch.full_like(measure_whole, tiny)
    )
    return (1 - ratio).clamp(0, 1).to(out_dtype)


def _vector_area(polygons: Tensor) -> Tensor:
    """Vector area of planar 3D polygons: area times the unit normal.

    Args:
        polygons: Vertices in cyclic order ``[..., V, 3]``.

    Returns:
        Vector areas ``[..., 3]``, along the right-handed normal of the
        vertex order.
    """
    # Relative to the first vertex, which keeps the products small.
    rel = polygons - polygons[..., :1, :]
    return torch.linalg.cross(rel, rel.roll(-1, dims=-2), dim=-1).sum(dim=-2) / 2
