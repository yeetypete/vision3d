"""Tests for dropout transforms."""

from collections.abc import Sequence

import pytest
import torch
from common_utils import check_transform, make_fusion_sample

from vision3d.tensors import CameraImages
from vision3d.transforms import RandomCameraDrop
from vision3d.transforms.functional import drop_cameras, drop_cameras_camera_images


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
