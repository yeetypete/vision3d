"""Tests for ObjectPointsSample."""

from typing import Any

import pytest
import torch
from common_utils import ALL_BOX_FORMATS, box_at, check_transform, make_fusion_sample

from vision3d.tensors import BoundingBox3DFormat, BoundingBoxes3D, PointCloud3D
from vision3d.transforms import ObjectPointsSample

_N0, _N1, _NBG = 8, 6, 5
_OBJ0 = set(range(_N0))
_OBJ1 = set(range(_N0, _N0 + _N1))
_BG = set(range(_N0 + _N1, _N0 + _N1 + _NBG))


def _sample(fmt: BoundingBox3DFormat = BoundingBox3DFormat.XYZLWHY) -> dict[str, Any]:
    """Build a sample with 8 points in box 0, 6 in box 1 and 5 background.

    The last point column holds a unique id to identify the survivors.

    Returns:
        ``{"points", "boxes", "labels"}`` sample dict.
    """
    centers = [10.0] * _N0 + [20.0] * _N1 + [100.0] * _NBG
    xyz = torch.tensor([[x, 0.0, 0.0] for x in centers])
    xyz += (torch.rand_like(xyz) - 0.5) * 0.8
    ids = torch.arange(xyz.shape[0], dtype=xyz.dtype)[:, None]
    boxes = BoundingBoxes3D(
        torch.tensor([box_at(10, 0, fmt=fmt), box_at(20, 0, fmt=fmt)]), format=fmt
    )
    return {
        "points": PointCloud3D(torch.cat([xyz, ids], dim=1)),
        "boxes": boxes,
        "labels": torch.tensor([0, 1]),
    }


def _ids(points: torch.Tensor) -> set[int]:
    return {int(v) for v in points[:, -1].tolist()}


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"keep": 1, "keep_ratio": 0.5},
        {"keep": -1},
        {"keep": (5, 2)},
        {"keep": (1, 2, 3)},
        {"keep_ratio": 1.5},
        {"keep_ratio": (0.8, 0.2)},
        {"keep_ratio": (0.2,)},
        {"keep": 1, "p_object": 1.5},
        {"keep": 1, "p": 2.0},
        {"keep": 1, "labels": [0], "labels_getter": None},
    ],
)
def test_invalid_args_raise(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        ObjectPointsSample(**kwargs)


@pytest.mark.parametrize("keep", [1.5, 2.0, True, "3", (1, 2.5), (False, 2)])
def test_non_int_keep_raises(keep: Any) -> None:
    with pytest.raises(TypeError, match="must be an int"):
        ObjectPointsSample(keep=keep)


@pytest.mark.parametrize("labels_getter", ["default", None])
def test_transform_convention(labels_getter: str | None) -> None:
    check_transform(
        ObjectPointsSample(keep=1, labels_getter=labels_getter, p=1.0),
        make_fusion_sample(),
    )


def test_no_inputs_raises() -> None:
    with pytest.raises(ValueError, match="at least one input"):
        ObjectPointsSample(keep=1)()


def test_p_zero_is_identity() -> None:
    sample = _sample()
    out = ObjectPointsSample(keep=0, p=0.0)(sample)
    assert out["points"] is sample["points"]


@pytest.mark.parametrize("fmt", ALL_BOX_FORMATS)
def test_keep_zero_removes_object_points(fmt: BoundingBox3DFormat) -> None:
    sample = _sample(fmt)
    out = ObjectPointsSample(keep=0, p=1.0)(sample)
    assert _ids(out["points"]) == _BG
    assert out["boxes"] is sample["boxes"]
    assert out["labels"] is sample["labels"]


def test_fixed_keep_caps_each_object_and_keeps_order() -> None:
    out = ObjectPointsSample(keep=3, p=1.0)(_sample())
    ids = out["points"][:, -1].tolist()
    assert len(_OBJ0 & set(ids)) == 3
    assert len(_OBJ1 & set(ids)) == 3
    assert _BG <= set(ids)
    assert ids == sorted(ids)


def test_keep_above_count_is_noop() -> None:
    sample = _sample()
    out = ObjectPointsSample(keep=1000, p=1.0)(sample)
    assert torch.equal(out["points"], sample["points"])


def test_keep_ratio() -> None:
    out = ObjectPointsSample(keep_ratio=0.5, p=1.0)(_sample())
    assert out["points"].shape[0] == 4 + 3 + _NBG


@pytest.mark.parametrize(
    ("n", "ratio", "expected"), [(1, 0.5, 1), (3, 0.1, 1), (10, 0.3, 3), (100, 0.07, 7)]
)
def test_keep_ratio_rounds_up(n: int, ratio: float, expected: int) -> None:
    fmt = BoundingBox3DFormat.XYZLWHY
    sample = {
        "points": PointCloud3D(torch.zeros(n, 4)),
        "boxes": BoundingBoxes3D(torch.tensor([box_at(0, 0, fmt=fmt)]), format=fmt),
        "labels": torch.tensor([0]),
    }
    out = ObjectPointsSample(keep_ratio=ratio, p=1.0)(sample)
    assert out["points"].shape[0] == expected


def test_keep_range_is_sampled_per_object() -> None:
    torch.manual_seed(0)
    draws = []
    for _ in range(50):
        ids = _ids(ObjectPointsSample(keep=(2, 5), p=1.0)(_sample())["points"])
        draws.append((len(ids & _OBJ0), len(ids & _OBJ1)))
    assert all(2 <= c <= 5 for draw in draws for c in draw)
    assert len(set(draws)) > 1
    assert any(c0 != c1 for c0, c1 in draws)


def test_keep_ratio_range_is_sampled() -> None:
    torch.manual_seed(0)
    counts = set()
    for _ in range(50):
        ids = _ids(
            ObjectPointsSample(keep_ratio=(0.25, 0.75), p=1.0)(_sample())["points"]
        )
        counts.add(len(ids & _OBJ0))
    # ceil(0.25 * 8) = 2, ceil(0.75 * 8) = 6.
    assert all(2 <= c <= 6 for c in counts)
    assert len(counts) > 1


def test_p_object_zero_is_noop() -> None:
    sample = _sample()
    out = ObjectPointsSample(keep=0, p_object=0.0, p=1.0)(sample)
    assert torch.equal(out["points"], sample["points"])


def test_label_filter_only_thins_selected_class() -> None:
    out = ObjectPointsSample(keep=0, labels=[0], p=1.0)(_sample())
    assert _ids(out["points"]) == _OBJ1 | _BG


def test_custom_labels_getter() -> None:
    sample = _sample()
    sample["gt"] = {"class_ids": sample.pop("labels")}
    f = ObjectPointsSample(
        keep=0, labels=[0], labels_getter=lambda s: s["gt"]["class_ids"], p=1.0
    )
    assert _ids(f(sample)["points"]) == _OBJ1 | _BG


def test_missing_labels_raise_even_when_skipped() -> None:
    sample = _sample()
    del sample["labels"]
    with pytest.raises(ValueError, match="label"):
        ObjectPointsSample(keep=0, labels=[0], p=0.0)(sample)


def test_overlap_point_thinned_with_eligible_box() -> None:
    # Every point lies in both boxes; box 0 is not eligible, so all points
    # belong to box 1 and are thinned to 2.
    fmt = BoundingBox3DFormat.XYZLWHY
    boxes = BoundingBoxes3D(
        torch.tensor([[0.0, 0, 0, 4, 4, 4, 0], [1.0, 0, 0, 4, 4, 4, 0]]), format=fmt
    )
    xyz = torch.zeros(10, 3)
    xyz[:, 0] = torch.linspace(-0.9, 1.9, 10)
    sample = {
        "points": PointCloud3D(xyz),
        "boxes": boxes,
        "labels": torch.tensor([0, 1]),
    }
    out = ObjectPointsSample(keep=2, labels=[1], p=1.0)(sample)
    assert out["points"].shape[0] == 2


def test_each_point_cloud_is_thinned() -> None:
    sample = _sample()
    radar = sample["points"][: _N0 + 1, :3]
    sample["radar"] = PointCloud3D(radar)
    out = ObjectPointsSample(keep=0, p=1.0)(sample)
    assert _ids(out["points"]) == _BG
    assert out["radar"].shape[0] == 0


def test_point_clouds_share_eligible_objects() -> None:
    torch.manual_seed(0)
    outcomes = []
    for _ in range(20):
        sample = _sample()
        sample["radar"] = PointCloud3D(sample["points"][::2])
        out = ObjectPointsSample(keep=0, p_object=0.5, p=1.0)(sample)
        lidar = [bool(_ids(out["points"]) & obj) for obj in (_OBJ0, _OBJ1)]
        radar = [bool(_ids(out["radar"]) & obj) for obj in (_OBJ0, _OBJ1)]
        assert lidar == radar
        outcomes.append(tuple(lidar))
    # Some draws must thin one object but not the other.
    assert {(True, False), (False, True)} & set(outcomes)


@pytest.mark.only_device("cuda")
def test_boxes_on_other_device() -> None:
    sample = _sample()
    sample["boxes"] = BoundingBoxes3D(
        sample["boxes"], format=sample["boxes"].format, device="cpu"
    )
    out = ObjectPointsSample(keep=0, labels=[0], p=1.0)(sample)
    assert out["points"].is_cuda
    assert _ids(out["points"]) == _OBJ1 | _BG


def test_without_boxes_is_noop() -> None:
    sample = _sample()
    del sample["boxes"]
    out = ObjectPointsSample(keep=0, p=1.0)(sample)
    assert out["points"] is sample["points"]


def test_empty_boxes_is_noop() -> None:
    sample = _sample()
    sample["boxes"] = BoundingBoxes3D(
        torch.zeros(0, 7), format=BoundingBox3DFormat.XYZLWHY
    )
    sample["labels"] = torch.zeros(0, dtype=torch.long)
    out = ObjectPointsSample(keep=0, p=1.0)(sample)
    assert torch.equal(out["points"], sample["points"])
