"""Tests for ObjectMinPointsFilter."""

from typing import Any

import pytest
import torch
from common_utils import ALL_BOX_FORMATS, box_at

from vision3d.tensors import (
    BoundingBox3DFormat,
    BoundingBoxes3D,
    CameraImages,
    PointCloud3D,
)
from vision3d.transforms import ObjectMinPointsFilter, RandomModalityDrop


def _sample(
    fmt: BoundingBox3DFormat = BoundingBox3DFormat.XYZLWHYPR,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a sample whose boxes at x = 0, 10, 20 hold 3, 1 and 0 points.

    Returns:
        ``(inputs, targets)`` dicts.
    """
    points = PointCloud3D(
        torch.tensor(
            [
                [0.0, 0, 0, 1],
                [0.3, 0, 0, 1],
                [-0.4, 0, 0, 1],
                [10.0, 0, 0, 1],
                [100.0, 0, 0, 1],
            ]
        )
    )
    boxes = BoundingBoxes3D(
        torch.tensor([box_at(x, 0, fmt=fmt) for x in (0, 10, 20)]), format=fmt
    )
    return {"points": points}, {"boxes": boxes, "labels": torch.tensor([0, 1, 2])}


@pytest.mark.parametrize(
    ("min_points", "expected_labels"),
    [(0, [0, 1, 2]), (1, [0, 1]), (2, [0]), (99, [])],
)
def test_threshold(min_points: int, expected_labels: list[int]) -> None:
    out_inputs, out = ObjectMinPointsFilter(min_points)(*_sample())
    assert out["labels"].tolist() == expected_labels
    assert out["boxes"].shape[0] == len(expected_labels)
    assert out_inputs["points"].shape[0] == 5


@pytest.mark.parametrize("fmt", ALL_BOX_FORMATS)
def test_format_agnostic(fmt: BoundingBox3DFormat) -> None:
    _, out = ObjectMinPointsFilter(2)(*_sample(fmt))
    assert isinstance(out["boxes"], BoundingBoxes3D)
    assert out["boxes"].format == fmt
    assert out["labels"].tolist() == [0]


def test_overlap_point_counts_for_each_box() -> None:
    fmt = BoundingBox3DFormat.XYZLWHY
    points = PointCloud3D(torch.tensor([[0.5, 0.0, 0.0, 1.0]]))
    boxes = BoundingBoxes3D(
        torch.tensor([box_at(0, 0, fmt=fmt), box_at(1, 0, fmt=fmt)]), format=fmt
    )
    _, out = ObjectMinPointsFilter(1)(
        {"points": points}, {"boxes": boxes, "labels": torch.tensor([0, 1])}
    )
    assert out["labels"].tolist() == [0, 1]


def test_counts_summed_over_point_clouds() -> None:
    # Box 1 only reaches 2 points with the radar point; the radar cloud has
    # extra channels, so only xyz may be used.
    inputs, targets = _sample()
    inputs["radar"] = PointCloud3D(torch.tensor([[10.2, 0, 0, 1, 2, 3]]))
    out_inputs, out = ObjectMinPointsFilter(2)(inputs, targets)
    assert out["labels"].tolist() == [0, 1]
    assert out_inputs["radar"].shape[0] == 1


def test_single_dict_with_custom_keys() -> None:
    inputs, targets = _sample()
    sample = {
        "lidar": inputs["points"],
        "gt": targets["boxes"],
        "labels": targets["labels"],
    }
    out = ObjectMinPointsFilter(2)(sample)
    assert out["gt"].shape[0] == 1
    assert out["labels"].tolist() == [0]


def test_mixed_point_box_dtype() -> None:
    inputs, targets = _sample()
    inputs["points"] = PointCloud3D(inputs["points"].as_subclass(torch.Tensor).double())
    _, out = ObjectMinPointsFilter(2)(inputs, targets)
    assert out["labels"].tolist() == [0]


def test_no_point_cloud_keeps_all_boxes() -> None:
    _, out = ObjectMinPointsFilter(5)({}, _sample()[1])
    assert out["labels"].tolist() == [0, 1, 2]


def test_empty_point_cloud_keeps_all_boxes() -> None:
    targets = _sample()[1]
    _, out = ObjectMinPointsFilter(1)(
        {"points": PointCloud3D(torch.zeros(0, 4))}, targets
    )
    assert torch.equal(out["boxes"], targets["boxes"])
    assert out["labels"].tolist() == [0, 1, 2]


def test_empty_lidar_filters_on_remaining_clouds() -> None:
    # Lidar is empty, so only the radar point (inside box 1) counts.
    inputs, targets = _sample()
    inputs["points"] = PointCloud3D(inputs["points"][:0])
    inputs["radar"] = PointCloud3D(torch.tensor([[10.2, 0, 0, 1]]))
    _, out = ObjectMinPointsFilter(1)(inputs, targets)
    assert out["labels"].tolist() == [1]


def test_after_modality_drop_keeps_all_boxes() -> None:
    inputs, targets = _sample()
    sample = {
        **inputs,
        **targets,
        "images": CameraImages(torch.rand(2, 3, 8, 8) + 0.1),
    }
    sample = RandomModalityDrop(weights={PointCloud3D: 1.0}, p=1.0)(sample)
    assert sample["points"].shape[0] == 0
    out = ObjectMinPointsFilter(1)(sample)
    assert out["labels"].tolist() == [0, 1, 2]


def test_no_boxes_passes_through() -> None:
    inputs, _ = _sample()
    out_inputs, out = ObjectMinPointsFilter(1)(inputs, {})
    assert out_inputs["points"].shape[0] == 5
    assert out == {}


def test_tuple_labels_getter_filters_all() -> None:
    inputs, targets = _sample()
    targets["attributes"] = torch.tensor([10, 11, 12])
    f = ObjectMinPointsFilter(
        1, labels_getter=lambda s: (s[1]["labels"], s[1]["attributes"])
    )
    _, out = f(inputs, targets)
    assert out["labels"].tolist() == [0, 1]
    assert out["attributes"].tolist() == [10, 11]


def test_none_labels_getter_leaves_labels() -> None:
    _, out = ObjectMinPointsFilter(1, labels_getter=None)(*_sample())
    assert out["boxes"].shape[0] == 2
    assert out["labels"].shape[0] == 3


def test_negative_min_points_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        ObjectMinPointsFilter(-1)


@pytest.mark.parametrize("min_points", [1.5, 2.0, True, "3", None])
def test_non_int_min_points_raises(min_points: Any) -> None:
    with pytest.raises(TypeError, match="must be an int"):
        ObjectMinPointsFilter(min_points)
