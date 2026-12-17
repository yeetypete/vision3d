"""Dropout transforms for 3D vision."""

import math
from typing import Any, override

import torch

from vision3d.tensors import CameraImages, PointCloud3D

from ._transform import _RandomApplyTransform
from .functional._dropout import (
    _empty_cameras,
    crop_sector_points,
    drop_cameras,
    drop_points,
)


class RandomCameraDrop(_RandomApplyTransform):
    """Zero-fill the images of a random subset of cameras with probability ``p``.

    Simulates dead or occluded cameras. Only
    :class:`~vision3d.tensors.CameraImages` are modified. Other inputs pass
    through unchanged.

    The number of cameras to drop is sampled once per sample. If the sample
    holds several :class:`~vision3d.tensors.CameraImages`, they must have
    the same number of cameras and the same cameras are dropped in each.

    This transform must be applied after
    :class:`~vision3d.transforms.CopyPaste3D`, which would paste object crops
    back into a dropped camera.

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
            Dict with ``"indices"`` key containing a list of camera indices
            to drop.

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
        indices = torch.randperm(total)[:k].tolist()
        return {"indices": indices}

    @override
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Zero-fill the selected cameras.

        Returns:
            Images with the selected cameras zero-filled.
        """
        return self._call_kernel(drop_cameras, inpt, indices=params["indices"])


class RandomLidarSectorDrop(_RandomApplyTransform):
    """Keep only the points inside a random angular window with probability ``p``.

    Simulates a lidar with a limited field of view. The window is measured
    around ``axis`` and centered on a random angle. With ``invert=True`` the
    window is dropped instead and the rest is kept.

    Only :class:`~vision3d.tensors.PointCloud3D` is modified. Other inputs
    pass through unchanged. Dropped points are removed, so the output may be
    empty (``[0, C]``).

    The window has its apex at the origin of the point cloud's frame. The
    window is sampled once per sample and shared by every point cloud in it.

    This transform must be applied after
    :class:`~vision3d.transforms.CopyPaste3D`, which would paste points back
    into the dropped sector, and before
    :class:`~vision3d.transforms.RandomTranslate3D`, which moves points away
    from the window's apex.

    Args:
        fov_range: Angular width of the window in radians. Either a
            ``float`` for a fixed width, or a ``(min, max)`` tuple from which
            the width is sampled uniformly. Must satisfy
            ``0 < min <= max <= 2 * pi``. Default: ``(2 * pi / 3, pi)``
            (±60° to ±90°).
        axis: Axis the window is measured around, as a 3-tuple.
            Default: ``(0, 0, 1)`` (Z-up).
        invert: If ``True``, drop the points inside the window and keep the
            rest. Default: ``False``.
        p: Probability of applying. Default: ``0.5``.
    """

    _transformed_types = (PointCloud3D,)

    def __init__(
        self,
        fov_range: float | tuple[float, float] = (2 * math.pi / 3, math.pi),
        axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
        invert: bool = False,
        p: float = 0.5,
    ) -> None:
        super().__init__(p=p)
        if isinstance(fov_range, (int, float)):
            fov_range = (float(fov_range), float(fov_range))
        if len(fov_range) != 2:
            msg = "fov_range must be a float or a (min, max) tuple."
            raise ValueError(msg)
        low, high = fov_range
        if not 0 < low <= high <= 2 * math.pi:
            msg = f"fov_range must satisfy 0 < min <= max <= 2 * pi, got {fov_range}."
            raise ValueError(msg)
        if len(axis) != 3:
            msg = f"axis must have 3 elements, got {len(axis)}."
            raise ValueError(msg)
        axis_tensor = torch.tensor(axis, dtype=torch.float32)
        if axis_tensor.norm() == 0:
            msg = "axis must be non-zero."
            raise ValueError(msg)
        self.fov_range = (low, high)
        self.axis = axis_tensor
        self.invert = invert

    @override
    def make_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        """Sample the window center and width.

        Returns:
            Dict with ``"center"`` and ``"fov"`` keys, both in radians.
        """
        low, high = self.fov_range
        center = (torch.rand(1).item() * 2 - 1) * math.pi
        fov = low + torch.rand(1).item() * (high - low)
        return {"center": center, "fov": fov}

    @override
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Crop the points to (or out of) the sampled window.

        Returns:
            Point cloud with the points outside (or inside) the window
            removed.
        """
        return self._call_kernel(
            crop_sector_points,
            inpt,
            axis=self.axis,
            center=params["center"],
            fov=params["fov"],
            invert=self.invert,
        )


#: Tensor types :class:`RandomModalityDrop` treats as modalities.
_MODALITIES: tuple[type, ...] = (CameraImages, PointCloud3D)


def _has_data(inpt: Any) -> bool:
    """Return whether a modality input still holds data.

    Images hold data if at least one camera is not all zeros.
    Point clouds hold data if they have a point.

    Raises:
        TypeError: If ``inpt`` is not one of the supported modality types.
    """
    if isinstance(inpt, CameraImages):
        return not bool(_empty_cameras(inpt).all())
    if isinstance(inpt, PointCloud3D):
        return inpt.shape[0] > 0
    msg = (
        f"Unsupported modality type {type(inpt).__name__}, expected one of "
        f"{', '.join(t.__name__ for t in _MODALITIES)}."
    )
    raise TypeError(msg)


class RandomModalityDrop(_RandomApplyTransform):
    """Drop one whole modality with probability ``p``.

    The modalities are :class:`~vision3d.tensors.CameraImages` (all cameras
    are zero-filled, so the shape is unchanged) and
    :class:`~vision3d.tensors.PointCloud3D` (emptied to ``[0, C]``). Every
    input of the dropped modality is dropped. Other inputs pass through
    unchanged.

    At most one modality is dropped, and only if at least two are present,
    so a sample never loses all of its inputs. A modality counts as present
    if at least one of its inputs holds data: a point cloud with at least one
    point, or images with at least one camera that is not all zeros.
    Single-modality samples pass through unchanged.

    This transform must be applied after
    :class:`~vision3d.transforms.CopyPaste3D`, which would paste points back
    into a dropped point cloud. It should be applied near the end of the
    pipeline.

    Args:
        weights: Relative chance of dropping each modality, keyed by tensor
            type, e.g. ``{CameraImages: 1.0, PointCloud3D: 3.0}``. Missing
            types get weight ``0`` (never dropped). ``None`` (the default)
            gives every modality equal weight.
        p: Probability of dropping a modality. Default: ``0.5``.
    """

    _transformed_types = _MODALITIES

    def __init__(
        self,
        weights: dict[type, float] | None = None,
        p: float = 0.5,
    ) -> None:
        super().__init__(p=p)
        if weights is None:
            weights = dict.fromkeys(_MODALITIES, 1.0)
        unknown = [t for t in weights if t not in _MODALITIES]
        if unknown:
            names = ", ".join(getattr(t, "__name__", repr(t)) for t in unknown)
            msg = f"weights keys must be CameraImages or PointCloud3D, got {names}."
            raise ValueError(msg)
        if any(w < 0 for w in weights.values()):
            msg = f"weights must be non-negative, got {weights}."
            raise ValueError(msg)
        if not any(w > 0 for w in weights.values()):
            msg = "weights must contain at least one positive value."
            raise ValueError(msg)
        self.weights = dict(weights)

    @override
    def make_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        """Sample which modality to drop.

        Returns:
            Dict with ``"drop"`` key containing the tensor type to drop, or
            ``None`` if fewer than two modalities are present.
        """
        present = [
            t
            for t in _MODALITIES
            if any(isinstance(inpt, t) and _has_data(inpt) for inpt in flat_inputs)
        ]
        # With every modality present, __init__ guarantees a positive weight.
        if len(present) < len(_MODALITIES):
            return {"drop": None}
        # float64 accepts int weights and keeps tiny weights from underflowing.
        probs = torch.tensor(
            [self.weights.get(t, 0.0) for t in _MODALITIES], dtype=torch.float64
        )
        index = int(torch.multinomial(probs, 1).item())
        return {"drop": _MODALITIES[index]}

    @override
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Drop the input if it belongs to the sampled modality.

        Returns:
            Zero-filled images, an empty point cloud, or the input unchanged.
        """
        drop = params["drop"]
        if drop is None or not isinstance(inpt, drop):
            return inpt
        if drop is CameraImages:
            indices = list(range(inpt.shape[0]))
            return self._call_kernel(drop_cameras, inpt, indices=indices)
        return self._call_kernel(drop_points, inpt)
