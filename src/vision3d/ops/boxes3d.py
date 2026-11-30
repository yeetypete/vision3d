"""Convert 3D bounding boxes between formats."""

import torch
from torch import Tensor

from vision3d.tensors import BoundingBox3DFormat

from ._box3d_convert import _xyzlwh_to_xyzxyz, _xyzxyz_to_xyzlwh
from ._rotation import (
    _euler_to_quaternion,
    _quaternion_canonical,
    _quaternion_to_euler,
)

# Rotational degrees of freedom of each format.
_ROTATION_DOF = {
    BoundingBox3DFormat.XYZXYZ: 0,
    BoundingBox3DFormat.XYZLWH: 0,
    BoundingBox3DFormat.XYZLWHY: 1,
    BoundingBox3DFormat.XYZLWHYPR: 3,
    BoundingBox3DFormat.XYZLWHQ: 3,
}


def box3d_convert(
    boxes: Tensor,
    in_fmt: BoundingBox3DFormat | str,
    out_fmt: BoundingBox3DFormat | str,
) -> Tensor:
    """Convert 3D bounding boxes from ``in_fmt`` to ``out_fmt``.

    Supported conversions are:

    * Between formats with the same rotational degrees of freedom:
      ``XYZXYZ`` <-> ``XYZLWH`` and ``XYZLWHYPR`` <-> ``XYZLWHQ``.
    * To a format with more rotational degrees of freedom, such as
      ``XYZLWH`` -> ``XYZLWHY`` or ``XYZLWHY`` -> ``XYZLWHQ``. The added angles
      are zero.

    Converting to a format with fewer rotational degrees of freedom, such as
    ``XYZLWHQ`` -> ``XYZLWHY``, raises.

    Args:
        boxes: Boxes to convert with shape ``[..., K]``. Supports any number
            of leading batch dimensions.
        in_fmt: Source format.
        out_fmt: Target format.

    Returns:
        Converted boxes with the same leading dimensions.

    Raises:
        NotImplementedError: If ``out_fmt`` has fewer rotational degrees of
            freedom than ``in_fmt``.
    """
    if isinstance(in_fmt, str):
        in_fmt = BoundingBox3DFormat[in_fmt.upper()]
    if isinstance(out_fmt, str):
        out_fmt = BoundingBox3DFormat[out_fmt.upper()]

    if in_fmt == out_fmt:
        return boxes.clone()

    if _ROTATION_DOF[out_fmt] < _ROTATION_DOF[in_fmt]:
        raise NotImplementedError(
            f"Conversion from {in_fmt.value} to {out_fmt.value} is not supported."
        )

    if in_fmt is BoundingBox3DFormat.XYZXYZ:
        boxes = _xyzxyz_to_xyzlwh(boxes)
    elif out_fmt is BoundingBox3DFormat.XYZXYZ:
        return _xyzlwh_to_xyzxyz(boxes)
    if out_fmt is BoundingBox3DFormat.XYZLWH:
        return boxes

    center_size = boxes[..., :6]
    if in_fmt is BoundingBox3DFormat.XYZLWHQ:
        # out_fmt is XYZLWHYPR, the only other format with 3 rotational DoF.
        rotation = _quaternion_to_euler(boxes[..., 6:10])
        return torch.cat([center_size, rotation], dim=-1)

    if in_fmt is BoundingBox3DFormat.XYZLWHYPR:
        angles = boxes[..., 6:9]
    else:
        angles = boxes.new_zeros((*boxes.shape[:-1], 3))
        if in_fmt is BoundingBox3DFormat.XYZLWHY:
            angles[..., 0] = boxes[..., 6]

    if out_fmt is BoundingBox3DFormat.XYZLWHY:
        rotation = angles[..., :1]
    elif out_fmt is BoundingBox3DFormat.XYZLWHYPR:
        rotation = angles
    else:
        rotation = _quaternion_canonical(_euler_to_quaternion(angles))
    return torch.cat([center_size, rotation], dim=-1)
