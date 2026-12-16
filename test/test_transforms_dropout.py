"""Tests for dropout transforms."""

import math
from collections.abc import Sequence
from typing import Any

import pytest
import torch
from common_utils import check_transform, make_fusion_sample, make_grid_mask_3d

from vision3d.tensors import CameraImages, PointCloud3D
from vision3d.transforms import (
    RandomCameraDrop,
    RandomLidarSectorDrop,
    RandomModalityDrop,
    Transform,
    v2,
)
from vision3d.transforms._dropout import _has_data
from vision3d.transforms.functional import (
    crop_sector_points,
    crop_sector_points_point_cloud,
    drop_cameras,
    drop_cameras_camera_images,
    drop_points,
    drop_points_point_cloud,
)


def _dropped(images: torch.Tensor) -> torch.Tensor:
    """Return a bool mask ``[N]`` of cameras that are entirely zero."""
    return (images.flatten(1) == 0).all(dim=1)


class TestDropCamerasKernel:
    def test_zero_fills_selected(self) -> None:
        images = torch.rand(4, 3, 8, 8) + 0.1
        out = drop_cameras_camera_images(images, indices=[1, 3])
        assert out.shape == images.shape
        assert _dropped(out).tolist() == [False, True, False, True]
        assert torch.equal(out[0], images[0])

    @pytest.mark.parametrize("indices", [(1, 3), range(1, 4, 2)])
    def test_accepts_any_sequence(self, indices: Sequence[int]) -> None:
        images = torch.rand(4, 3, 8, 8) + 0.1
        out = drop_cameras_camera_images(images, indices=indices)
        assert _dropped(out).tolist() == [False, True, False, True]

    def test_empty_indices_is_identity(self) -> None:
        images = torch.rand(4, 3, 8, 8)
        assert torch.equal(drop_cameras_camera_images(images, indices=[]), images)

    def test_does_not_modify_input(self) -> None:
        images = torch.rand(4, 3, 8, 8)
        original = images.clone()
        drop_cameras_camera_images(images, indices=[0])
        assert torch.equal(images, original)

    def test_dispatcher_keeps_type(self) -> None:
        images = CameraImages(torch.rand(2, 3, 8, 8))
        out = drop_cameras(images, indices=[0])
        assert isinstance(out, CameraImages)

    def test_dispatcher_rejects_plain_tensor(self) -> None:
        with pytest.raises(TypeError):
            drop_cameras(torch.rand(2, 3, 8, 8), indices=[0])


class TestRandomCameraDrop:
    def test_check_transform(self) -> None:
        check_transform(
            RandomCameraDrop(num_cameras=(1, 2), p=1.0), make_fusion_sample()
        )

    def test_fixed_count(self) -> None:
        sample = make_fusion_sample(num_cameras=6)
        sample["images"] = CameraImages(sample["images"] + 1.0)
        out = RandomCameraDrop(num_cameras=2, p=1.0)(sample)
        assert out["images"].shape == sample["images"].shape
        assert _dropped(out["images"]).sum() == 2

    def test_range_count(self) -> None:
        torch.manual_seed(0)
        sample = make_fusion_sample(num_cameras=6)
        sample["images"] = CameraImages(sample["images"] + 1.0)
        transform = RandomCameraDrop(num_cameras=(1, 3), p=1.0)
        seen = {int(_dropped(transform(sample)["images"]).sum()) for _ in range(50)}
        assert seen == {1, 2, 3}

    def test_count_clamped_to_num_cameras(self) -> None:
        sample = make_fusion_sample(num_cameras=2)
        sample["images"] = CameraImages(sample["images"] + 1.0)
        out = RandomCameraDrop(num_cameras=5, p=1.0)(sample)
        assert _dropped(out["images"]).all()

    def test_other_inputs_untouched(self) -> None:
        sample = make_fusion_sample()
        out = RandomCameraDrop(num_cameras=2, p=1.0)(sample)
        for key in ("points", "boxes", "labels", "extrinsics", "intrinsics"):
            assert out[key] is sample[key]

    def test_p_zero_is_identity(self) -> None:
        sample = make_fusion_sample()
        out = RandomCameraDrop(num_cameras=2, p=0.0)(sample)
        assert torch.equal(out["images"], sample["images"])

    def test_shared_indices_across_image_sets(self) -> None:
        sample = make_fusion_sample(num_cameras=6)
        sample["images"] = CameraImages(sample["images"] + 1.0)
        sample["prev_images"] = CameraImages(sample["images"].clone())
        out = RandomCameraDrop(num_cameras=(1, 5), p=1.0)(sample)
        assert torch.equal(_dropped(out["images"]), _dropped(out["prev_images"]))

    def test_mismatched_camera_counts_raise(self) -> None:
        sample = make_fusion_sample(num_cameras=4)
        sample["prev_images"] = CameraImages(torch.rand(3, 3, 32, 32))
        with pytest.raises(ValueError, match="same number of cameras"):
            RandomCameraDrop(p=1.0)(sample)

    @pytest.mark.parametrize("num_cameras", [-1, (2, 1), (1, 2, 3)])
    def test_invalid_num_cameras(self, num_cameras: object) -> None:
        with pytest.raises(ValueError, match="num_cameras"):
            RandomCameraDrop(num_cameras=num_cameras)  # type: ignore[arg-type]


_Z = torch.tensor([0.0, 0.0, 1.0])


def _ring(num_points: int = 360) -> torch.Tensor:
    """Build points on a unit ring around Z at random heights.

    Returns:
        Points ``[num_points, 4]``, ``1°`` apart for the default size. The
        last column is the point's index, to track points through a crop.
    """
    theta = torch.arange(num_points) * (2 * math.pi / num_points)
    z = torch.randn(num_points)
    index = torch.arange(num_points, dtype=torch.float32)
    return torch.stack([theta.cos(), theta.sin(), z, index], dim=1)


class TestCropSectorPointsKernel:
    @pytest.mark.parametrize("center", [-3.0, 0.0, 1.0, math.pi])
    def test_keeps_window_fraction(self, center: float) -> None:
        out = crop_sector_points_point_cloud(
            _ring(), axis=_Z, center=center, fov=math.pi / 2
        )
        assert 89 <= out.shape[0] <= 91

    def test_kept_points_form_one_window(self) -> None:
        fov = math.pi / 3
        out = crop_sector_points_point_cloud(_ring(), axis=_Z, center=0.5, fov=fov)
        xy = out[:, :2]
        mean = xy.mean(dim=0)
        cos = xy @ (mean / mean.norm())
        assert (cos >= math.cos(fov / 2) - 1e-5).all()

    def test_invert_is_complement(self) -> None:
        points = _ring()
        kept = crop_sector_points_point_cloud(points, axis=_Z, center=1.0, fov=2.0)
        dropped = crop_sector_points_point_cloud(
            points, axis=_Z, center=1.0, fov=2.0, invert=True
        )
        ids = torch.cat([kept[:, 3], dropped[:, 3]]).sort().values
        assert torch.equal(ids, points[:, 3])

    def test_keeps_features(self) -> None:
        points = _ring()
        out = crop_sector_points_point_cloud(points, axis=_Z, center=0.0, fov=1.0)
        assert out.shape[1] == points.shape[1]
        assert torch.equal(out, points[out[:, 3].long()])

    def test_position_along_axis_does_not_matter(self) -> None:
        points = _ring()
        shifted = points.clone()
        shifted[:, 2] += 100.0
        out = crop_sector_points_point_cloud(points, axis=_Z, center=2.0, fov=1.0)
        out_shifted = crop_sector_points_point_cloud(
            shifted, axis=_Z, center=2.0, fov=1.0
        )
        assert torch.equal(out[:, 3], out_shifted[:, 3])

    def test_non_z_axis(self) -> None:
        # The same ring, rotated so it lies around the X axis.
        points = _ring()[:, [2, 0, 1, 3]]
        out = crop_sector_points_point_cloud(
            points, axis=torch.tensor([1.0, 0.0, 0.0]), center=0.0, fov=math.pi / 2
        )
        assert 89 <= out.shape[0] <= 91

    def test_axis_need_not_be_normalized(self) -> None:
        points = _ring()
        out = crop_sector_points_point_cloud(points, axis=_Z, center=1.0, fov=1.0)
        out_scaled = crop_sector_points_point_cloud(
            points, axis=_Z * 5, center=1.0, fov=1.0
        )
        assert torch.equal(out, out_scaled)

    def test_points_on_axis_are_kept(self) -> None:
        points = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -3.0]])
        out = crop_sector_points_point_cloud(points, axis=_Z, center=0.0, fov=0.1)
        assert out.shape[0] == 2

    def test_full_fov_keeps_all_and_invert_drops_all(self) -> None:
        points = _ring()
        full = crop_sector_points_point_cloud(
            points, axis=_Z, center=0.0, fov=2 * math.pi
        )
        empty = crop_sector_points_point_cloud(
            points, axis=_Z, center=0.0, fov=2 * math.pi, invert=True
        )
        assert torch.equal(full, points)
        assert empty.shape == (0, points.shape[1])

    def test_dispatcher_keeps_type(self) -> None:
        out = crop_sector_points(PointCloud3D(_ring()), axis=_Z, center=0.0, fov=1.0)
        assert isinstance(out, PointCloud3D)

    def test_dispatcher_rejects_plain_tensor(self) -> None:
        with pytest.raises(TypeError):
            crop_sector_points(_ring(), axis=_Z, center=0.0, fov=1.0)


class TestRandomLidarSectorDrop:
    def test_check_transform(self) -> None:
        check_transform(RandomLidarSectorDrop(p=1.0), make_fusion_sample())

    def test_crops_points(self) -> None:
        sample = {"points": PointCloud3D(_ring())}
        out = RandomLidarSectorDrop(fov_range=math.pi / 2, p=1.0)(sample)
        assert isinstance(out["points"], PointCloud3D)
        assert 89 <= out["points"].shape[0] <= 91

    def test_fov_range_sampled(self) -> None:
        torch.manual_seed(0)
        sample = {"points": PointCloud3D(_ring())}
        transform = RandomLidarSectorDrop(fov_range=(math.pi / 3, math.pi), p=1.0)
        counts = {transform(sample)["points"].shape[0] for _ in range(20)}
        assert len(counts) > 1
        assert all(59 <= c <= 181 for c in counts)

    def test_invert_is_complement(self) -> None:
        sample = {"points": PointCloud3D(_ring())}
        torch.manual_seed(0)
        kept = RandomLidarSectorDrop(p=1.0)(sample)["points"]
        torch.manual_seed(0)
        dropped = RandomLidarSectorDrop(invert=True, p=1.0)(sample)["points"]
        assert kept.shape[0] + dropped.shape[0] == 360

    def test_other_inputs_untouched(self) -> None:
        sample = make_fusion_sample()
        out = RandomLidarSectorDrop(p=1.0)(sample)
        for key in ("boxes", "labels", "images", "extrinsics", "intrinsics"):
            assert out[key] is sample[key]

    def test_p_zero_is_identity(self) -> None:
        sample = {"points": PointCloud3D(_ring())}
        out = RandomLidarSectorDrop(p=0.0)(sample)
        assert torch.equal(out["points"], sample["points"])

    def test_shared_window_across_point_clouds(self) -> None:
        points = PointCloud3D(_ring())
        sample = {"points": points, "sweep": points.clone()}
        out = RandomLidarSectorDrop(p=1.0)(sample)
        assert torch.equal(out["points"], out["sweep"])

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"fov_range": 0.0}, "fov_range"),
            ({"fov_range": (2.0, 1.0)}, "fov_range"),
            ({"fov_range": 7.0}, "fov_range"),
            ({"fov_range": (1.0, 2.0, 3.0)}, "fov_range"),
            ({"axis": (0.0, 1.0)}, "axis"),
            ({"axis": (0.0, 0.0, 0.0)}, "axis"),
        ],
    )
    def test_invalid_args(self, kwargs: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            RandomLidarSectorDrop(**kwargs)


class TestDropPointsKernel:
    def test_returns_empty_with_same_columns(self) -> None:
        points = torch.randn(50, 5, dtype=torch.float64)
        out = drop_points_point_cloud(points)
        assert out.shape == (0, 5)
        assert out.dtype == points.dtype

    def test_does_not_modify_input(self) -> None:
        points = torch.randn(50, 4)
        original = points.clone()
        drop_points_point_cloud(points)
        assert torch.equal(points, original)

    def test_dispatcher_keeps_type(self) -> None:
        out = drop_points(PointCloud3D(torch.randn(10, 4)))
        assert isinstance(out, PointCloud3D)
        assert out.shape == (0, 4)

    def test_dispatcher_rejects_plain_tensor(self) -> None:
        with pytest.raises(TypeError):
            drop_points(torch.randn(10, 4))


def _bright_fusion_sample() -> dict[str, Any]:
    """Build a fusion sample whose images contain no zero pixels.

    Returns:
        Fusion sample from :func:`make_fusion_sample`, with images offset so
        a zero-filled camera is unambiguous.
    """
    sample = make_fusion_sample()
    sample["images"] = CameraImages(sample["images"] + 1.0)
    return sample


def _dropped_modality(sample: dict[str, Any], out: dict[str, Any]) -> str | None:
    """Return which modality ``out`` dropped relative to ``sample``.

    Returns:
        ``"camera"``, ``"lidar"``, or ``None`` if nothing was dropped.
    """
    cameras_dropped = bool(_dropped(out["images"]).all())
    points_dropped = out["points"].shape[0] == 0
    assert not (cameras_dropped and points_dropped)
    if cameras_dropped:
        assert out["points"] is sample["points"]
        return "camera"
    if points_dropped:
        assert out["images"] is sample["images"]
        return "lidar"
    return None


class TestRandomModalityDrop:
    def test_check_transform(self) -> None:
        check_transform(RandomModalityDrop(p=1.0), make_fusion_sample())

    def test_drops_exactly_one_modality(self) -> None:
        torch.manual_seed(0)
        sample = _bright_fusion_sample()
        transform = RandomModalityDrop(p=1.0)
        seen = {_dropped_modality(sample, transform(sample)) for _ in range(50)}
        assert seen == {"camera", "lidar"}

    def test_dropped_inputs_keep_shape_and_type(self) -> None:
        sample = _bright_fusion_sample()
        out = RandomModalityDrop(weights={CameraImages: 1.0}, p=1.0)(sample)
        assert isinstance(out["images"], CameraImages)
        assert out["images"].shape == sample["images"].shape
        out = RandomModalityDrop(weights={PointCloud3D: 1.0}, p=1.0)(sample)
        assert isinstance(out["points"], PointCloud3D)
        assert out["points"].shape == (0, sample["points"].shape[1])

    def test_weights_split(self) -> None:
        torch.manual_seed(0)
        sample = _bright_fusion_sample()
        transform = RandomModalityDrop(
            weights={CameraImages: 1.0, PointCloud3D: 3.0}, p=1.0
        )
        drops = [_dropped_modality(sample, transform(sample)) for _ in range(400)]
        assert 0.18 <= drops.count("camera") / len(drops) <= 0.32

    def test_zero_weight_never_dropped(self) -> None:
        sample = _bright_fusion_sample()
        transform = RandomModalityDrop(
            weights={CameraImages: 0.0, PointCloud3D: 1.0}, p=1.0
        )
        assert all(
            _dropped_modality(sample, transform(sample)) == "lidar" for _ in range(20)
        )

    @pytest.mark.parametrize("keep", ["images", "points"])
    def test_single_modality_unchanged(self, keep: str) -> None:
        sample = _bright_fusion_sample()
        del sample["points" if keep == "images" else "images"]
        out = RandomModalityDrop(p=1.0)(sample)
        assert out[keep] is sample[keep]

    def test_empty_point_cloud_not_counted_as_present(self) -> None:
        sample = _bright_fusion_sample()
        sample["points"] = PointCloud3D(sample["points"][:0])
        out = RandomModalityDrop(weights={CameraImages: 1.0}, p=1.0)(sample)
        assert out["images"] is sample["images"]

    def test_zero_filled_cameras_not_counted_as_present(self) -> None:
        sample = _bright_fusion_sample()
        sample["images"] = CameraImages(torch.zeros_like(sample["images"]))
        out = RandomModalityDrop(weights={PointCloud3D: 1.0}, p=1.0)(sample)
        assert out["points"] is sample["points"]

    def test_partially_dropped_cameras_still_present(self) -> None:
        sample = _bright_fusion_sample()
        sample["images"] = drop_cameras(sample["images"], indices=[0])
        out = RandomModalityDrop(weights={PointCloud3D: 1.0}, p=1.0)(sample)
        assert out["points"].shape[0] == 0

    def test_after_camera_drop_of_all_cameras(self) -> None:
        sample = _bright_fusion_sample()
        num_cameras = sample["images"].shape[0]
        sample = RandomCameraDrop(num_cameras=num_cameras, p=1.0)(sample)
        out = RandomModalityDrop(weights={PointCloud3D: 1.0}, p=1.0)(sample)
        assert out["points"] is sample["points"]

    def test_has_data_rejects_unsupported_modality(self) -> None:
        with pytest.raises(TypeError, match="Unsupported modality type Tensor"):
            _has_data(torch.zeros(3))

    def test_applied_twice_never_empties_sample(self) -> None:
        torch.manual_seed(0)
        transform = RandomModalityDrop(p=1.0)
        for _ in range(200):
            out = transform(transform(_bright_fusion_sample()))
            assert out["points"].shape[0] > 0 or not _dropped(out["images"]).all()

    def test_dropped_cameras_stay_absent_after_normalize(self) -> None:
        sample = RandomModalityDrop(weights={CameraImages: 1.0}, p=1.0)(
            _bright_fusion_sample()
        )
        sample = v2.Normalize(mean=[0.5] * 3, std=[0.25] * 3)(sample)
        out = RandomModalityDrop(weights={PointCloud3D: 1.0}, p=1.0)(sample)
        assert out["points"] is sample["points"]

    @pytest.mark.parametrize(
        "weights",
        [
            {CameraImages: 1, PointCloud3D: 3},
            {CameraImages: 1e-50, PointCloud3D: 3e-50},
        ],
    )
    def test_int_and_tiny_weights(self, weights: dict[type, float]) -> None:
        torch.manual_seed(0)
        sample = _bright_fusion_sample()
        transform = RandomModalityDrop(weights=weights, p=1.0)
        drops = [_dropped_modality(sample, transform(sample)) for _ in range(400)]
        assert 0.18 <= drops.count("camera") / len(drops) <= 0.32

    def test_drops_every_input_of_the_modality(self) -> None:
        sample = _bright_fusion_sample()
        sample["sweep"] = PointCloud3D(sample["points"].clone())
        sample["prev_images"] = CameraImages(sample["images"].clone())
        out = RandomModalityDrop(weights={PointCloud3D: 1.0}, p=1.0)(sample)
        assert out["points"].shape[0] == 0
        assert out["sweep"].shape[0] == 0
        out = RandomModalityDrop(weights={CameraImages: 1.0}, p=1.0)(sample)
        assert _dropped(out["images"]).all()
        assert _dropped(out["prev_images"]).all()

    def test_other_inputs_untouched(self) -> None:
        sample = make_fusion_sample()
        out = RandomModalityDrop(p=1.0)(sample)
        for key in ("boxes", "labels", "extrinsics", "intrinsics"):
            assert out[key] is sample[key]

    def test_p_zero_is_identity(self) -> None:
        sample = make_fusion_sample()
        out = RandomModalityDrop(p=0.0)(sample)
        assert out["images"] is sample["images"]
        assert out["points"] is sample["points"]

    @pytest.mark.parametrize(
        ("weights", "match"),
        [
            ({torch.Tensor: 1.0}, "keys"),
            ({CameraImages: -1.0, PointCloud3D: 1.0}, "non-negative"),
            ({CameraImages: 0.0, PointCloud3D: 0.0}, "positive"),
            ({}, "positive"),
        ],
    )
    def test_invalid_weights(self, weights: dict[type, float], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            RandomModalityDrop(weights=weights)


@pytest.mark.parametrize(
    "transform",
    [
        RandomCameraDrop(num_cameras=2, p=1.0),
        RandomLidarSectorDrop(p=1.0),
        RandomModalityDrop(p=1.0),
    ],
    ids=lambda t: type(t).__name__,
)
def test_grid_passes_through(transform: Transform) -> None:
    # A grid is a label, so dropping sensor inputs must leave it unchanged.
    sample = make_fusion_sample()
    sample["grid"] = make_grid_mask_3d()
    out = transform(sample)
    assert out["grid"] is sample["grid"]
