import itertools

import pytest
import torch
from common_utils import ALL_BOX_FORMATS

from vision3d.ops import box3d_convert
from vision3d.tensors import BoundingBox3DFormat

_SUPPORTED_CONVERSIONS = {
    (BoundingBox3DFormat.XYZXYZ, BoundingBox3DFormat.XYZLWH),
    (BoundingBox3DFormat.XYZLWH, BoundingBox3DFormat.XYZXYZ),
}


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

    # Unsupported conversions
    @pytest.mark.parametrize(
        ("in_fmt", "out_fmt"),
        [
            pair
            for pair in itertools.permutations(ALL_BOX_FORMATS, 2)
            if pair not in _SUPPORTED_CONVERSIONS
        ],
    )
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
