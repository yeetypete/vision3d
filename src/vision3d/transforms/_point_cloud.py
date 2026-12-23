"""Point cloud transform classes."""

from collections.abc import Callable, Sequence
from typing import Any, override

import torch
from torch import Tensor
from torch.utils._pytree import tree_flatten, tree_unflatten

from vision3d.ops import points_in_boxes_3d_indices
from vision3d.tensors import BoundingBox3DFormat, PointCloud3D, wrap

from ._transform import Transform, _RandomApplyTransform
from ._utils import _find_boxes, _parse_labels_getter, _resolve_labels
from .functional._point_cloud import (
    filter_close_points,
    jitter_points,
    sample_points,
    shuffle_points,
)


class ClosePointFilter(Transform):
    """Remove points close to the sensor origin.

    Points with ``abs(x) < radius`` and ``abs(y) < radius`` are removed; z is
    ignored. The square is centred on the input's origin, so apply this before
    spatial augmentations and on single-sweep clouds.

    Args:
        radius: Half-width of the excluded square in the xy plane. Default: ``1.0``.

    Raises:
        ValueError: If ``radius`` is negative.
    """

    _transformed_types = (PointCloud3D,)

    def __init__(self, radius: float = 1.0) -> None:
        super().__init__()
        if radius < 0:
            raise ValueError(f"radius must be non-negative, got {radius}.")
        self.radius = radius

    @override
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Filter close point-cloud returns.

        Returns:
            Point cloud containing only points outside the exclusion region.
        """
        return self._call_kernel(filter_close_points, inpt, radius=self.radius)


class PointShuffle(_RandomApplyTransform):
    """Randomly permute point order with probability ``p``.

    Each point cloud in the sample is shuffled independently, so clouds of
    different sizes are supported.

    Args:
        p: Probability of applying. Default: ``0.5``.
    """

    _transformed_types = (PointCloud3D,)

    @override
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Apply the permutation.

        Returns:
            Shuffled input.
        """
        return self._call_kernel(shuffle_points, inpt)


class PointSample(Transform):
    """Subsample (or oversample with replacement) to exactly ``n`` points.

    If the point cloud has more than ``n`` points, a random subset is
    selected. If fewer, points are sampled with replacement to reach
    ``n``. Each point cloud in the sample is sampled independently, so clouds
    of different sizes are supported. An empty point cloud is returned empty (``[0, C]``).

    This transform must be applied after
    :class:`~vision3d.transforms.ClosePointFilter` and
    :class:`~vision3d.transforms.RangeFilter3D`, unless another
    ``PointSample`` is applied after them. Otherwise the point cloud ends up
    with fewer than ``n`` points. Dropout transforms, such as
    :class:`~vision3d.transforms.RandomModalityDrop`,
    :class:`~vision3d.transforms.RandomLidarSectorDrop`, and
    :class:`~vision3d.transforms.ObjectPointsSample`, can be applied after
    it: they simulate missing returns, and sampling first keeps the point
    density that the sample would have without the dropout.

    Args:
        n: Target number of points.

    Raises:
        TypeError: If ``n`` is not an int.
        ValueError: If ``n`` is not positive.
    """

    _transformed_types = (PointCloud3D,)

    def __init__(self, n: int) -> None:
        super().__init__()
        if isinstance(n, bool) or not isinstance(n, int):
            msg = f"n must be an int, got {type(n).__name__}."
            raise TypeError(msg)
        if n <= 0:
            msg = f"n must be positive, got {n}."
            raise ValueError(msg)
        self.n = n

    @override
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Apply the sampling.

        Returns:
            Sampled input.
        """
        return self._call_kernel(sample_points, inpt, n=self.n)


class PointJitter(_RandomApplyTransform):
    """Add Gaussian noise to point xyz coordinates with probability ``p``.

    Each point cloud in the sample is jittered independently, i.e. the noise
    added to each cloud will be different.

    Args:
        sigma: Standard deviation of the Gaussian noise. Default: ``0.01``.
        p: Probability of applying. Default: ``0.5``.
    """

    _transformed_types = (PointCloud3D,)

    def __init__(self, sigma: float = 0.01, p: float = 0.5) -> None:
        super().__init__(p=p)
        self.sigma = sigma

    @override
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Apply the noise.

        Returns:
            Jittered input.
        """
        return self._call_kernel(jitter_points, inpt, sigma=self.sigma)


class ObjectPointsSample(_RandomApplyTransform):
    """Thin the points inside each box to simulate sparse returns.

    Subsamples each object's points down to a per-object target, optionally
    to zero, e.g. to test how a fusion model copes when an object has few or
    no lidar points. Background points, boxes and labels are unchanged.

    The target is set by exactly one of ``keep`` or ``keep_ratio``, each a
    fixed value or a ``(min, max)`` range sampled per object. A target at or
    above an object's point count leaves it unchanged (no oversampling).

    A point inside several boxes belongs to the first eligible one. Every
    :class:`~vision3d.tensors.PointCloud3D` in the sample (e.g. lidar and
    radar) is thinned: the same objects are eligible in each, but the targets
    are drawn per cloud. The sample must hold at most one ``BoundingBoxes3D``
    set.

    Args:
        keep: Number of points to keep per object, as an ``int`` or a
            ``(min, max)`` range (both ends inclusive).
        keep_ratio: Fraction of each object's points to keep, rounded up, as a
            ``float`` or a ``(min, max)`` range. Any ratio above ``0`` keeps at
            least one point per object.
        p_object: Probability of thinning each object. Default: ``1.0``.
        labels: Only thin objects of these classes. ``None`` (the default)
            thins all objects.
        labels_getter: How to locate the per-box class labels when ``labels``
            is set. Pass a callable that takes the sample and returns the
            label tensor stored in it, or the string ``"default"`` (the
            default) to use torchvision's heuristic, which finds the labels
            under a case-insensitive ``"labels"`` key, or else the first key
            containing ``"label"``.
        p: Probability of applying. Default: ``0.5``.
    """

    _transformed_types = (PointCloud3D,)

    def __init__(
        self,
        keep: int | tuple[int, int] | None = None,
        keep_ratio: float | tuple[float, float] | None = None,
        p_object: float = 1.0,
        labels: Sequence[int] | None = None,
        labels_getter: str | Callable[[Any], Any] | None = "default",
        p: float = 0.5,
    ) -> None:
        super().__init__(p=p)
        if (keep is None) == (keep_ratio is None):
            msg = "Exactly one of keep or keep_ratio must be set."
            raise ValueError(msg)
        if keep is not None:
            lo, hi = keep if isinstance(keep, (tuple, list)) else (keep, keep)
            if any(isinstance(v, bool) or not isinstance(v, int) for v in (lo, hi)):
                msg = f"keep must be an int or a (min, max) pair of ints, got {keep!r}."
                raise TypeError(msg)
            if not 0 <= lo <= hi:
                msg = f"keep must satisfy 0 <= min <= max, got {keep}."
                raise ValueError(msg)
            keep = (lo, hi)
        if keep_ratio is not None:
            if isinstance(keep_ratio, (int, float)):
                keep_ratio = (keep_ratio, keep_ratio)
            lo, hi = keep_ratio
            if not 0 <= lo <= hi <= 1:
                msg = f"keep_ratio must satisfy 0 <= min <= max <= 1, got {keep_ratio}."
                raise ValueError(msg)
            keep_ratio = (lo, hi)
        if not 0 <= p_object <= 1:
            msg = f"p_object must be in [0, 1], got {p_object}."
            raise ValueError(msg)
        if labels is not None and labels_getter is None:
            msg = "labels_getter must not be None when labels is set."
            raise ValueError(msg)
        self.keep = keep
        self.keep_ratio = keep_ratio
        self.p_object = p_object
        self.labels = None if labels is None else tuple(labels)
        self.labels_getter = labels_getter
        self._labels_getter = _parse_labels_getter(labels_getter)

    @override
    def forward(self, *inputs: Any) -> Any:
        """Thin the object points with probability ``p``.

        Returns:
            The sample with its point clouds thinned.

        Raises:
            ValueError: If called with no inputs. If the sample holds more
                than one box set. If ``labels`` is set and the labels cannot be
                located.
        """
        # Overrides the base forward because ``labels_getter`` needs the nested
        # sample, which the base forward flattens before calling any hook.
        if not inputs:
            msg = "ObjectPointsSample.forward requires at least one input sample"
            raise ValueError(msg)
        inputs = inputs if len(inputs) > 1 else inputs[0]
        flat_inputs, spec = tree_flatten(inputs)
        boxes = _find_boxes(flat_inputs)
        # Resolve the labels before the random gate so a missing label tensor
        # is reported on every call.
        labels = None
        if boxes is not None and self.labels is not None:
            found = _resolve_labels(
                self._labels_getter(inputs), flat_inputs, boxes.shape[0]
            )
            if not found:
                msg = "labels_getter found no labels, but labels is set."
                raise ValueError(msg)
            labels = found[0]
        if boxes is None or torch.rand(1) >= self.p:
            return inputs

        raw = boxes.as_subclass(Tensor)
        eligible = torch.rand(raw.shape[0], device=raw.device) < self.p_object
        if labels is not None:
            wanted = torch.tensor(self.labels, device=labels.device)
            eligible &= torch.isin(labels, wanted).to(raw.device)
        params = {"boxes": raw[eligible], "format": boxes.format}

        needs = self._needs_transform_list(flat_inputs)
        flat_outputs = [
            self.transform(inpt, params) if nt else inpt
            for inpt, nt in zip(flat_inputs, needs, strict=True)
        ]
        return tree_unflatten(flat_outputs, spec)

    @override
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Thin the points inside the eligible boxes.

        Returns:
            The point cloud with object points removed.
        """
        return wrap(self._thin(inpt.as_subclass(Tensor), **params), like=inpt)

    def _thin(
        self, points: Tensor, boxes: Tensor, format: BoundingBox3DFormat
    ) -> Tensor:
        boxes = boxes.to(points.device)
        assign = points_in_boxes_3d_indices(points, boxes, format)  # -1: background
        fg = (assign >= 0).nonzero().squeeze(1)
        counts = torch.bincount(assign[fg], minlength=boxes.shape[0])
        targets = torch.minimum(self._sample_targets(counts), counts)

        # Shuffle, then stable-sort by box: each box's points become contiguous
        # in random order, and the first ``target`` of each box are kept.
        shuffled = fg[torch.randperm(fg.numel(), device=fg.device)]
        order = shuffled[torch.argsort(assign[shuffled], stable=True)]
        box = assign[order]
        rank = (
            torch.arange(order.numel(), device=order.device)
            - (counts.cumsum(0) - counts)[box]
        )
        keep = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
        keep[order[rank >= targets[box]]] = False
        return points[keep]

    def _sample_targets(self, counts: Tensor) -> Tensor:
        m, device = counts.shape[0], counts.device
        if self.keep is not None:
            lo, hi = self.keep
            return torch.randint(lo, hi + 1, (m,), device=device)
        assert self.keep_ratio is not None
        ratios = torch.empty(m, device=device).uniform_(*self.keep_ratio)
        # The tolerance keeps float error (e.g. 0.07 * 100 = 7.000001) from
        # rounding up to an extra point.
        return torch.ceil(ratios * counts - 1e-3).long()
