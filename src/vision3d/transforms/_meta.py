"""Transforms that change 3D bounding box metadata."""

from typing import Any, override

from vision3d.tensors import BoundingBox3DFormat, BoundingBoxes3D

from ._transform import Transform
from .functional._meta import convert_bounding_box_3d_format


class ConvertBoundingBox3DFormat(Transform):
    """Convert 3D bounding boxes to ``format``, for example from "XYZLWHY" to "XYZLWHQ".

    See :func:`~vision3d.ops.box3d_convert` for the supported conversions.

    Args:
        format (str or ~vision3d.tensors.BoundingBox3DFormat): Output bounding
            box format. Possible values are defined by
            :class:`~vision3d.tensors.BoundingBox3DFormat`, and string values
            match the enum names, for example "XYZLWHQ".
    """

    _transformed_types = (BoundingBoxes3D,)

    def __init__(self, format: BoundingBox3DFormat | str) -> None:
        super().__init__()
        self.format = format

    @override
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Convert the boxes.

        Returns:
            The boxes in ``format``.
        """
        return convert_bounding_box_3d_format(inpt, new_format=self.format)
