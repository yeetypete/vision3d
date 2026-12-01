"""Dropout transforms for 3D vision."""

from typing import Any, override

import torch

from vision3d.tensors import CameraImages

from ._transform import _RandomApplyTransform
from .functional._camera import drop_cameras


class RandomCameraDrop(_RandomApplyTransform):
    """Zero-fill the images of a random subset of cameras with probability ``p``.

    Simulates dead or occluded cameras. Only
    :class:`~vision3d.tensors.CameraImages` are modified. Intrinsics,
    extrinsics, point clouds, boxes and labels pass through unchanged, so
    the model must detect objects from the remaining inputs. The image
    shape is unchanged, so samples still collate.

    The number of cameras to drop is sampled once per sample. If the sample
    holds several :class:`~vision3d.tensors.CameraImages`, they must have
    the same number of cameras and the same cameras are dropped in each.

    Args:
        num_cameras: Number of cameras to drop. Either an ``int`` for a
            fixed count, or a ``(min, max)`` tuple from which the count is
            sampled uniformly (both ends inclusive). Counts larger than the
            number of cameras in the sample are clamped, so all cameras may
            be dropped. Default: ``1``.
        p: Probability of applying. Default: ``0.5``.
    """

    _transformed_types = (CameraImages,)

    def __init__(
        self,
        num_cameras: int | tuple[int, int] = 1,
        p: float = 0.5,
    ) -> None:
        super().__init__(p=p)
        if isinstance(num_cameras, int):
            num_cameras = (num_cameras, num_cameras)
        if len(num_cameras) != 2:
            msg = "num_cameras must be an int or a (min, max) tuple."
            raise ValueError(msg)
        low, high = num_cameras
        if not 0 <= low <= high:
            msg = f"num_cameras must satisfy 0 <= min <= max, got {num_cameras}."
            raise ValueError(msg)
        self.num_cameras = (low, high)

    @override
    def make_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        """Sample which cameras to drop.

        Returns:
            Dict with ``"indices"`` key containing a 1D tensor of camera
            indices to drop.

        Raises:
            ValueError: If the sample holds
                :class:`~vision3d.tensors.CameraImages` with differing
                numbers of cameras.
        """
        counts = {inpt.shape[0] for inpt in flat_inputs}
        if len(counts) > 1:
            msg = (
                "All CameraImages in a sample must have the same number of "
                f"cameras, got {sorted(counts)}."
            )
            raise ValueError(msg)
        total = counts.pop() if counts else 0

        low, high = self.num_cameras
        k = int(torch.randint(low, high + 1, ()).item())
        k = min(k, total)
        indices = torch.randperm(total)[:k]
        return {"indices": indices}

    @override
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Zero-fill the selected cameras.

        Returns:
            Images with the selected cameras zero-filled.
        """
        return self._call_kernel(drop_cameras, inpt, indices=params["indices"])
