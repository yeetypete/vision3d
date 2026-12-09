"""Functional 3D bounding box metadata transforms."""

from torch import Tensor
from torchvision.transforms.v2.functional import is_pure_tensor

from vision3d.ops import box3d_convert
from vision3d.tensors import BoundingBox3DFormat, BoundingBoxes3D, wrap


def convert_bounding_box_3d_format(
    inpt: Tensor,
    old_format: BoundingBox3DFormat | str | None = None,
    new_format: BoundingBox3DFormat | str | None = None,
) -> Tensor:
    """Convert 3D bounding boxes to ``new_format``.

    See :func:`~vision3d.ops.box3d_convert` for supported conversions.

    Args:
        inpt: A :class:`~vision3d.tensors.BoundingBoxes3D` or a plain tensor
            of boxes ``[..., K]``.
        old_format: Format of a plain tensor ``inpt``. Leave unset for a
            :class:`~vision3d.tensors.BoundingBoxes3D`, which stores its
            format in ``format``.
        new_format: Target format.

    Returns:
        The converted boxes, of the same type as ``inpt``.

    Raises:
        TypeError: If ``new_format`` is omitted, or ``inpt`` is neither a plain
            tensor nor a :class:`~vision3d.tensors.BoundingBoxes3D`.
        ValueError: If ``old_format`` is omitted for a plain tensor or passed
            for a :class:`~vision3d.tensors.BoundingBoxes3D`.
    """
    if new_format is None:
        msg = (
            "convert_bounding_box_3d_format() missing 1 required argument: 'new_format'"
        )
        raise TypeError(msg)
    if isinstance(new_format, str):
        new_format = BoundingBox3DFormat[new_format.upper()]

    if is_pure_tensor(inpt):
        if old_format is None:
            msg = "For pure tensor inputs, `old_format` has to be passed."
            raise ValueError(msg)
        return box3d_convert(inpt, old_format, new_format)
    if isinstance(inpt, BoundingBoxes3D):
        if old_format is not None:
            msg = "For BoundingBoxes3D inputs, `old_format` must not be passed."
            raise ValueError(msg)
        output = box3d_convert(inpt.as_subclass(Tensor), inpt.format, new_format)
        return wrap(output, like=inpt, format=new_format)
    msg = (
        "Input can either be a plain tensor or a BoundingBoxes3D, "
        f"but got {type(inpt)} instead."
    )
    raise TypeError(msg)
