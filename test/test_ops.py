import itertools
import math

import pytest
import torch
from common_utils import (
    ALL_BOX_FORMATS,
    AXIS_ALIGNED_BOX_FORMATS,
    ROTATED_BOX_FORMATS,
    make_bounding_boxes_3d,
)

from vision3d.ops import box3d_convert, box3d_corners
from vision3d.tensors import BoundingBox3DFormat

_F = BoundingBox3DFormat
_SUPPORTED = [
    *itertools.permutations(AXIS_ALIGNED_BOX_FORMATS, 2),
    # Widening to more rotational degrees of freedom.
    *itertools.product(AXIS_ALIGNED_BOX_FORMATS, ROTATED_BOX_FORMATS),
    *((_F.XYZLWHY, f) for f in ROTATED_BOX_FORMATS if f is not _F.XYZLWHY),
    # Between the 3-DoF rotation formats.
    (_F.XYZLWHYPR, _F.XYZLWHQ),
    (_F.XYZLWHQ, _F.XYZLWHYPR),
]
_UNSUPPORTED = [
    pair
    for pair in itertools.permutations(ALL_BOX_FORMATS, 2)
    if pair not in _SUPPORTED
]


class TestBox3dConvert:
    def test_same_format_clones(self) -> None:
        boxes = torch.tensor([[1.0, 2, 3, 4, 5, 6]])
        out = box3d_convert(
            boxes, BoundingBox3DFormat.XYZLWH, BoundingBox3DFormat.XYZLWH
        )
        assert torch.equal(out, boxes)
        assert out.data_ptr() != boxes.data_ptr()

    # XYZXYZ <-> XYZLWH
    def test_xyzxyz_to_xyzlwh(self) -> None:
        boxes = torch.tensor([[0.0, 0, 0, 10, 20, 30]])
        out = box3d_convert(
            boxes, BoundingBox3DFormat.XYZXYZ, BoundingBox3DFormat.XYZLWH
        )
        expected = torch.tensor([[5.0, 10, 15, 10, 20, 30]])
        torch.testing.assert_close(out, expected)

    def test_xyzlwh_to_xyzxyz(self) -> None:
        boxes = torch.tensor([[5.0, 10, 15, 10, 20, 30]])
        out = box3d_convert(
            boxes, BoundingBox3DFormat.XYZLWH, BoundingBox3DFormat.XYZXYZ
        )
        expected = torch.tensor([[0.0, 0, 0, 10, 20, 30]])
        torch.testing.assert_close(out, expected)

    def test_xyzxyz_xyzlwh_roundtrip(self) -> None:
        boxes = torch.tensor([[-5.0, -3, -1, 5, 3, 1]])
        roundtripped = box3d_convert(
            box3d_convert(
                boxes, BoundingBox3DFormat.XYZXYZ, BoundingBox3DFormat.XYZLWH
            ),
            BoundingBox3DFormat.XYZLWH,
            BoundingBox3DFormat.XYZXYZ,
        )
        torch.testing.assert_close(roundtripped, boxes)

    @pytest.mark.parametrize(("in_fmt", "out_fmt"), _SUPPORTED)
    def test_supported_preserves_corners(
        self, in_fmt: BoundingBox3DFormat, out_fmt: BoundingBox3DFormat
    ) -> None:
        boxes = make_bounding_boxes_3d(format=in_fmt, num_boxes=8, dtype=torch.float64)
        raw = boxes.as_subclass(torch.Tensor)
        out = box3d_convert(raw, in_fmt, out_fmt)
        assert out.shape == (8, out_fmt.num_values)
        torch.testing.assert_close(
            box3d_corners(out, out_fmt), box3d_corners(raw, in_fmt)
        )

    @pytest.mark.parametrize(
        ("in_fmt", "out_fmt", "rotation"),
        [
            (_F.XYZLWH, _F.XYZLWHY, [0.0]),
            (_F.XYZLWH, _F.XYZLWHYPR, [0.0, 0.0, 0.0]),
            (_F.XYZLWH, _F.XYZLWHQ, [1.0, 0.0, 0.0, 0.0]),
            (_F.XYZLWHY, _F.XYZLWHYPR, [math.pi / 2, 0.0, 0.0]),
            (_F.XYZLWHY, _F.XYZLWHQ, [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]),
        ],
    )
    def test_widening_adds_zero_angles(
        self,
        in_fmt: BoundingBox3DFormat,
        out_fmt: BoundingBox3DFormat,
        rotation: list[float],
    ) -> None:
        center_size = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        yaw = [math.pi / 2] if in_fmt is _F.XYZLWHY else []
        boxes = torch.tensor([center_size + yaw], dtype=torch.float64)
        out = box3d_convert(boxes, in_fmt, out_fmt)
        expected = torch.tensor([center_size + rotation], dtype=torch.float64)
        torch.testing.assert_close(out, expected)

    def test_zero_quaternion_to_zero_angles(self) -> None:
        boxes = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0]])
        out = box3d_convert(boxes, _F.XYZLWHQ, _F.XYZLWHYPR)
        torch.testing.assert_close(out, torch.tensor([[1.0, 2, 3, 4, 5, 6, 0, 0, 0]]))

    def test_widening_batch_dims(self) -> None:
        boxes = torch.rand(2, 3, 7)
        out = box3d_convert(boxes, _F.XYZLWHY, _F.XYZLWHQ)
        assert out.shape == (2, 3, 10)

    @pytest.mark.parametrize(("in_fmt", "out_fmt"), _UNSUPPORTED)
    def test_unsupported_raises(
        self, in_fmt: BoundingBox3DFormat, out_fmt: BoundingBox3DFormat
    ) -> None:
        boxes = torch.rand(1, in_fmt.num_values)
        with pytest.raises(NotImplementedError, match="not supported"):
            box3d_convert(boxes, in_fmt, out_fmt)

    # String format support
    def test_string_formats(self) -> None:
        boxes = torch.tensor([[0.0, 0, 0, 10, 20, 30]])
        out = box3d_convert(boxes, "xyzxyz", "xyzlwh")
        expected = torch.tensor([[5.0, 10, 15, 10, 20, 30]])
        torch.testing.assert_close(out, expected)

    # Batch dimensions
    def test_batch_dims(self) -> None:
        boxes = torch.rand(2, 5, 6)
        out = box3d_convert(
            boxes, BoundingBox3DFormat.XYZXYZ, BoundingBox3DFormat.XYZLWH
        )
        assert out.shape == (2, 5, 6)

    def test_single_box(self) -> None:
        boxes = torch.tensor([0.0, 0, 0, 10, 20, 30])
        out = box3d_convert(
            boxes, BoundingBox3DFormat.XYZXYZ, BoundingBox3DFormat.XYZLWH
        )
        expected = torch.tensor([5.0, 10, 15, 10, 20, 30])
        torch.testing.assert_close(out, expected)
