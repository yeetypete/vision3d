"""Tests for point cloud transforms."""

import functools
import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from common_utils import (
    check_transform,
    make_bounding_boxes_3d,
    make_fusion_sample,
    make_lidar_sample,
    make_point_cloud_3d,
)

from vision3d.tensors import BoundingBox3DFormat, PointCloud3D
from vision3d.transforms import ClosePointFilter, PointJitter, PointSample, PointShuffle
from vision3d.transforms.functional import (
    crop_sector_points,
    drop_points,
    filter_close_points,
    filter_close_points_point_cloud,
    jitter_points,
    jitter_points_point_cloud,
    sample_points,
    sample_points_point_cloud,
    shuffle_points,
    shuffle_points_point_cloud,
)

_make_sample = functools.partial(make_lidar_sample, num_points=100)


def _crop_sector_z(
    points: torch.Tensor, *, fov: float, invert: bool = False
) -> torch.Tensor:
    axis = torch.tensor([0.0, 0.0, 1.0], device=points.device)
    return crop_sector_points(points, axis=axis, center=0.0, fov=fov, invert=invert)


# Modality-dropout outputs a point transform must handle. Each entry maps a
# full point cloud to what the dropout transforms can hand on: the cloud
# unchanged, the lidar dropped entirely, a lidar sector kept, and a sector drop
# that removes every point.
_POINT_DROPOUT_SCENARIOS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "full": lambda points: points,
    "lidar_dropped": drop_points,
    "sector": functools.partial(_crop_sector_z, fov=math.pi / 2),
    "sector_empty": functools.partial(_crop_sector_z, fov=2 * math.pi, invert=True),
}


class TestFilterClosePointsKernel:
    def test_matches_nuscenes_square_semantics(self) -> None:
        points = torch.tensor(
            [
                [0.0, 0.0, 0.0, 10.0],  # close
                [0.5, -0.5, 20.0, 11.0],  # close despite z
                [1.0, 0.0, 0.0, 12.0],  # boundary is kept
                [0.0, -1.0, 0.0, 13.0],  # boundary is kept
                [0.5, 2.0, 0.0, 14.0],  # outside in y
            ]
        )

        out = filter_close_points_point_cloud(points, radius=1.0)

        assert torch.equal(out, points[2:])

    def test_zero_radius_is_identity(self) -> None:
        points = torch.randn(10, 5)
        out = filter_close_points_point_cloud(points, radius=0.0)
        assert torch.equal(out, points)

    def test_empty_point_cloud(self) -> None:
        points = torch.empty(0, 6)
        out = filter_close_points_point_cloud(points, radius=1.0)
        assert out.shape == points.shape

    def test_does_not_modify_input(self) -> None:
        points = torch.randn(20, 5)
        original = points.clone()
        filter_close_points_point_cloud(points, radius=1.0)
        assert torch.equal(points, original)


class TestFilterClosePointsDispatch:
    def test_dispatches_point_cloud(self) -> None:
        points = PointCloud3D(
            torch.tensor([[0.0, 0.0, 0.0, 1.0], [2.0, 0.0, 0.0, 2.0]])
        )
        out = filter_close_points(points, radius=1.0)
        assert isinstance(out, PointCloud3D)
        assert out is not points
        assert torch.equal(out, points[1:])

    def test_rejects_bounding_boxes(self) -> None:
        boxes = make_bounding_boxes_3d(
            format=BoundingBox3DFormat.XYZLWHYPR, num_boxes=3
        )
        with pytest.raises(TypeError, match="supports inputs of type"):
            filter_close_points(boxes, radius=1.0)

    def test_rejects_plain_tensor(self) -> None:
        labels = torch.tensor([0, 1])
        with pytest.raises(TypeError, match="supports inputs of type"):
            filter_close_points(labels, radius=1.0)


class TestShufflePointsKernel:
    def test_output_is_permutation(self) -> None:
        points = torch.randn(50, 4)
        out = shuffle_points_point_cloud(points)
        assert out.shape == points.shape
        assert torch.equal(out.sort(dim=0).values, points.sort(dim=0).values)

    def test_does_not_modify_input(self) -> None:
        points = torch.randn(50, 4)
        original = points.clone()
        shuffle_points_point_cloud(points)
        assert torch.equal(points, original)

    def test_dtype_preserved(self) -> None:
        points = torch.randn(20, 4, dtype=torch.float64)
        out = shuffle_points_point_cloud(points)
        assert out.dtype == torch.float64


class TestSamplePointsKernel:
    @pytest.mark.parametrize("n", [0, 1, 30])
    def test_empty_stays_empty(self, n: int) -> None:
        points = torch.zeros(0, 4, dtype=torch.float64)
        out = sample_points_point_cloud(points, n=n)
        assert out.shape == (0, 4)
        assert out.dtype == points.dtype
        assert out.device == points.device
        assert out is not points

    def test_downsample(self) -> None:
        points = torch.randn(100, 4)
        out = sample_points_point_cloud(points, n=30)
        assert out.shape == (30, 4)

    def test_oversample(self) -> None:
        points = torch.randn(10, 4)
        out = sample_points_point_cloud(points, n=50)
        assert out.shape == (50, 4)

    def test_exact_size_is_permutation(self) -> None:
        points = torch.randn(50, 4)
        out = sample_points_point_cloud(points, n=50)
        assert torch.equal(out.sort(dim=0).values, points.sort(dim=0).values)

    def test_does_not_modify_input(self) -> None:
        points = torch.randn(50, 4)
        original = points.clone()
        sample_points_point_cloud(points, n=10)
        assert torch.equal(points, original)

    def test_dtype_preserved(self) -> None:
        points = torch.randn(20, 4, dtype=torch.float64)
        out = sample_points_point_cloud(points, n=5)
        assert out.dtype == torch.float64


class TestJitterPointsKernel:
    def test_only_xyz_modified(self) -> None:
        points = torch.randn(50, 6)
        out = jitter_points_point_cloud(points, sigma=0.1)
        assert torch.equal(out[:, 3:], points[:, 3:])
        assert not torch.equal(out[:, :3], points[:, :3])

    def test_zero_sigma_is_identity(self) -> None:
        points = torch.randn(50, 4)
        out = jitter_points_point_cloud(points, sigma=0.0)
        assert torch.equal(out, points)

    def test_does_not_modify_input(self) -> None:
        points = torch.randn(50, 4)
        original = points.clone()
        jitter_points_point_cloud(points, sigma=0.1)
        assert torch.equal(points, original)

    def test_dtype_preserved(self) -> None:
        points = torch.randn(20, 4, dtype=torch.float64)
        out = jitter_points_point_cloud(points, sigma=0.1)
        assert out.dtype == torch.float64


class TestShufflePointsDispatch:
    def test_dispatches_point_cloud(self) -> None:
        pc = make_point_cloud_3d(num_points=20)
        out = shuffle_points(pc)
        assert isinstance(out, PointCloud3D)
        assert out is not pc

    def test_rejects_bounding_boxes(self) -> None:
        boxes = make_bounding_boxes_3d(
            format=BoundingBox3DFormat.XYZLWHYPR, num_boxes=3
        )
        with pytest.raises(TypeError, match="supports inputs of type"):
            shuffle_points(boxes)

    def test_rejects_plain_tensor(self) -> None:
        labels = torch.tensor([0, 1, 2])
        with pytest.raises(TypeError, match="supports inputs of type"):
            shuffle_points(labels)


class TestSamplePointsDispatch:
    def test_dispatches_point_cloud(self) -> None:
        pc = make_point_cloud_3d(num_points=20)
        out = sample_points(pc, n=10)
        assert isinstance(out, PointCloud3D)
        assert out is not pc

    def test_rejects_bounding_boxes(self) -> None:
        boxes = make_bounding_boxes_3d(
            format=BoundingBox3DFormat.XYZLWHYPR, num_boxes=3
        )
        with pytest.raises(TypeError, match="supports inputs of type"):
            sample_points(boxes, n=10)

    def test_rejects_plain_tensor(self) -> None:
        labels = torch.tensor([0, 1, 2])
        with pytest.raises(TypeError, match="supports inputs of type"):
            sample_points(labels, n=10)


class TestJitterPointsDispatch:
    def test_dispatches_point_cloud(self) -> None:
        pc = make_point_cloud_3d(num_points=20)
        out = jitter_points(pc, sigma=0.1)
        assert isinstance(out, PointCloud3D)
        assert out is not pc

    def test_rejects_bounding_boxes(self) -> None:
        boxes = make_bounding_boxes_3d(
            format=BoundingBox3DFormat.XYZLWHYPR, num_boxes=3
        )
        with pytest.raises(TypeError, match="supports inputs of type"):
            jitter_points(boxes, sigma=0.1)

    def test_rejects_plain_tensor(self) -> None:
        labels = torch.tensor([0, 1, 2])
        with pytest.raises(TypeError, match="supports inputs of type"):
            jitter_points(labels, sigma=0.1)


class TestPointShuffle:
    def test_transform(self) -> None:
        check_transform(PointShuffle(p=1.0), make_fusion_sample())

    def test_output_same_shape(self) -> None:
        sample = _make_sample()
        out = PointShuffle(p=1.0)(sample)
        assert out["points"].shape == sample["points"].shape

    def test_output_is_permutation(self) -> None:
        sample = _make_sample()
        out = PointShuffle(p=1.0)(sample)
        original_sorted = sample["points"].sort(dim=0).values
        shuffled_sorted = out["points"].sort(dim=0).values
        assert torch.allclose(original_sorted, shuffled_sorted)

    def test_p_zero_is_identity(self) -> None:
        sample = _make_sample()
        out = PointShuffle(p=0.0)(sample)
        assert torch.equal(out["points"], sample["points"])

    def test_clouds_of_different_sizes(self) -> None:
        sample = {
            "lidar": make_point_cloud_3d(num_points=100),
            "radar": make_point_cloud_3d(num_points=60),
        }
        out = PointShuffle(p=1.0)(sample)
        assert out["lidar"].shape == sample["lidar"].shape
        assert out["radar"].shape == sample["radar"].shape


class TestPointSample:
    def test_transform(self) -> None:
        check_transform(PointSample(n=10), make_fusion_sample())

    def test_downsample(self) -> None:
        sample = _make_sample()
        out = PointSample(n=10)(sample)
        assert out["points"].shape[0] == 10
        assert out["points"].shape[1] == sample["points"].shape[1]

    def test_upsample_with_replacement(self) -> None:
        sample = _make_sample()
        out = PointSample(n=200)(sample)
        assert out["points"].shape[0] == 200

    def test_exact_size_is_permutation(self) -> None:
        sample = _make_sample()
        out = PointSample(n=100)(sample)
        assert out["points"].shape[0] == 100
        original_sorted = sample["points"].sort(dim=0).values
        sampled_sorted = out["points"].sort(dim=0).values
        assert torch.allclose(original_sorted, sampled_sorted)

    def test_clouds_of_different_sizes(self) -> None:
        sample = {
            "lidar": make_point_cloud_3d(num_points=100),
            "radar": make_point_cloud_3d(num_points=60),
        }
        out = PointSample(n=80)(sample)
        assert out["lidar"].shape[0] == 80
        assert out["radar"].shape[0] == 80

    def test_empty_point_cloud(self) -> None:
        sample = _make_sample()
        sample["points"] = PointCloud3D(sample["points"][:0])
        out = PointSample(n=50)(sample)
        assert isinstance(out["points"], PointCloud3D)
        assert out["points"].shape == (0, sample["points"].shape[1])
        for key in sample.keys() - {"points"}:
            assert out[key] is sample[key]

    def test_empty_and_non_empty_clouds(self) -> None:
        sample = {
            "lidar": PointCloud3D(make_point_cloud_3d(num_points=10)[:0]),
            "radar": make_point_cloud_3d(num_points=60),
        }
        out = PointSample(n=80)(sample)
        assert out["lidar"].shape[0] == 0
        assert out["radar"].shape[0] == 80

    @pytest.mark.parametrize("n", [0, -5])
    def test_non_positive_n_raises(self, n: int) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            PointSample(n=n)

    @pytest.mark.parametrize("n", [2.5, 10.0, True, "10", None])
    def test_non_int_n_raises(self, n: Any) -> None:
        with pytest.raises(TypeError, match="must be an int"):
            PointSample(n=n)


class TestPointSampleUnderDropout:
    @pytest.mark.parametrize("scenario", _POINT_DROPOUT_SCENARIOS)
    @pytest.mark.parametrize("n", [10, 100, 200])  # downsample, exact, upsample
    def test_invariants(self, scenario: str, n: int, device: torch.device) -> None:
        full = make_point_cloud_3d(num_points=100, num_features=2, device=device)
        pc = _POINT_DROPOUT_SCENARIOS[scenario](full)
        out = PointSample(n=n)({"points": pc})["points"]

        assert isinstance(out, PointCloud3D)
        assert out.shape[1] == pc.shape[1]
        assert out.shape[0] == (n if pc.shape[0] > 0 else 0)
        assert out.dtype == pc.dtype
        assert out.device == pc.device
        if pc.shape[0] > 0:
            # Every output point is a real input point: nothing is invented.
            raw_out, raw_pc = (
                out.as_subclass(torch.Tensor),
                pc.as_subclass(torch.Tensor),
            )
            assert (raw_out[:, None] == raw_pc[None]).all(dim=-1).any(dim=1).all()

    def test_sector_scenario_upsamples(self, device: torch.device) -> None:
        full = make_point_cloud_3d(num_points=100, device=device)
        pc = _POINT_DROPOUT_SCENARIOS["sector"](full)
        assert 0 < pc.shape[0] < full.shape[0]


class TestPointJitter:
    def test_transform(self) -> None:
        check_transform(PointJitter(sigma=0.1, p=1.0), make_fusion_sample())

    def test_output_same_shape(self) -> None:
        sample = _make_sample()
        out = PointJitter(sigma=0.1, p=1.0)(sample)
        assert out["points"].shape == sample["points"].shape

    def test_only_xyz_modified(self) -> None:
        sample = _make_sample()
        out = PointJitter(sigma=0.1, p=1.0)(sample)
        assert torch.equal(out["points"][:, 3:], sample["points"][:, 3:])

    def test_xyz_actually_changed(self) -> None:
        sample = _make_sample()
        out = PointJitter(sigma=1.0, p=1.0)(sample)
        assert not torch.equal(out["points"][:, :3], sample["points"][:, :3])

    def test_noise_magnitude_scales_with_sigma(self) -> None:
        torch.manual_seed(0)
        sample = _make_sample()
        out_small = PointJitter(sigma=0.001, p=1.0)(sample)

        torch.manual_seed(0)
        sample2 = _make_sample()
        out_large = PointJitter(sigma=1.0, p=1.0)(sample2)

        diff_small = (out_small["points"][:, :3] - sample["points"][:, :3]).abs().mean()
        diff_large = (
            (out_large["points"][:, :3] - sample2["points"][:, :3]).abs().mean()
        )
        assert diff_large > diff_small * 10

    def test_p_zero_is_identity(self) -> None:
        sample = _make_sample()
        out = PointJitter(sigma=0.1, p=0.0)(sample)
        assert torch.equal(out["points"], sample["points"])

    def test_clouds_of_different_sizes(self) -> None:
        sample = {
            "lidar": make_point_cloud_3d(num_points=100),
            "radar": make_point_cloud_3d(num_points=60),
        }
        out = PointJitter(sigma=0.1, p=1.0)(sample)
        assert out["lidar"].shape == sample["lidar"].shape
        assert out["radar"].shape == sample["radar"].shape


class TestClosePointFilter:
    def test_transform(self) -> None:
        check_transform(ClosePointFilter(), make_fusion_sample())

    def test_preserves_features(self) -> None:
        points = PointCloud3D(
            torch.tensor([[0.0, 0.0, 0.0, 7.0, 9.0], [2.0, 0.0, 0.0, 8.0, 10.0]])
        )
        out = ClosePointFilter(radius=1.0)(points)
        assert torch.equal(out, points[1:])

    def test_invalid_radius_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            ClosePointFilter(radius=-1.0)
