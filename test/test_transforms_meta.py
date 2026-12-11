"""Tests for 3D bounding box metadata transforms."""

import pytest
import torch
from common_utils import (
    check_transform,
    make_bounding_boxes_3d,
    make_fusion_sample,
    make_point_cloud_3d,
)

from vision3d.ops import box3d_convert
from vision3d.tensors import BoundingBox3DFormat, BoundingBoxes3D
from vision3d.transforms import ConvertBoundingBox3DFormat
from vision3d.transforms.functional import convert_bounding_box_3d_format

_Y = BoundingBox3DFormat.XYZLWHY
_Q = BoundingBox3DFormat.XYZLWHQ


class TestConvertBoundingBox3DFormatFunctional:
    def test_missing_new_format_raises(self) -> None:
        boxes = make_bounding_boxes_3d(format=_Y)
        with pytest.raises(TypeError, match="new_format"):
            convert_bounding_box_3d_format(boxes)

    def test_plain_tensor_without_old_format_raises(self) -> None:
        raw = make_bounding_boxes_3d(format=_Y).as_subclass(torch.Tensor)
        with pytest.raises(ValueError, match="old_format"):
            convert_bounding_box_3d_format(raw, new_format=_Q)

    def test_bounding_boxes_3d_with_old_format_raises(self) -> None:
        boxes = make_bounding_boxes_3d(format=_Y)
        with pytest.raises(ValueError, match="old_format"):
            convert_bounding_box_3d_format(boxes, old_format=_Y, new_format=_Q)

    def test_other_tv_tensor_raises(self) -> None:
        with pytest.raises(TypeError, match="BoundingBoxes3D"):
            convert_bounding_box_3d_format(make_point_cloud_3d(), new_format=_Q)


class TestConvertBoundingBox3DFormat:
    def test_matches_box3d_convert(self) -> None:
        boxes = make_bounding_boxes_3d(format=_Y, num_boxes=4)
        raw = boxes.as_subclass(torch.Tensor)
        expected = box3d_convert(raw, _Y, _Q)

        out_tensor = convert_bounding_box_3d_format(
            raw, old_format=_Y.name, new_format=_Q.name
        )
        assert type(out_tensor) is torch.Tensor
        torch.testing.assert_close(out_tensor, expected)

        for out in (
            convert_bounding_box_3d_format(boxes, new_format=_Q),
            convert_bounding_box_3d_format(boxes, new_format=_Q.name),
            ConvertBoundingBox3DFormat(_Q)(boxes),
            ConvertBoundingBox3DFormat(_Q.name)(boxes),
        ):
            assert isinstance(out, BoundingBoxes3D)
            assert out.format is _Q
            torch.testing.assert_close(out.as_subclass(torch.Tensor), expected)

    def test_check_transform(self) -> None:
        check_transform(ConvertBoundingBox3DFormat(_Q), make_fusion_sample())
