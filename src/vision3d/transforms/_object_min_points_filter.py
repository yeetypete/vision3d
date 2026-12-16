"""Minimum-points filtering for ground-truth boxes."""

from collections.abc import Callable
from typing import Any, override

import torch
from torch import Tensor
from torch.utils._pytree import tree_flatten, tree_unflatten

from vision3d.ops import points_in_boxes_3d
from vision3d.tensors import BoundingBoxes3D, PointCloud3D

from ._transform import Transform
from ._utils import (
    _filter_boxes_and_labels,
    _find_boxes,
    _parse_labels_getter,
    _resolve_labels,
)


class ObjectMinPointsFilter(Transform):
    """Drop boxes that enclose fewer than ``min_points`` points.

    The analog of mmdetection3d's ``filter_by_min_points``. Boxes with too few
    points carry little geometric evidence and mostly add training noise.

    Per-box ``labels`` are filtered in sync; point clouds and all other inputs
    pass through unchanged. The sample must hold at most one
    ``BoundingBoxes3D`` set. A point inside several boxes counts for each of
    them. With several :class:`~vision3d.tensors.PointCloud3D` (e.g. lidar and
    radar), counts are summed over all of them. Without any point cloud, or
    when every point cloud is empty (``[0, C]``), every box is kept.

    This transform must be applied before transforms that remove points,
    such as :class:`~vision3d.transforms.RandomModalityDrop`,
    :class:`~vision3d.transforms.RandomLidarSectorDrop` and
    :class:`~vision3d.transforms.ObjectPointsSample`.

    Args:
        min_points: Minimum number of points a box must contain to be kept.
        labels_getter: How to locate the per-box label tensor(s) that are
            filtered in sync with the boxes. Pass a callable that takes the
            sample and returns the label tensor stored in it, a tuple or list
            of such tensors (when several label tensors track the same boxes),
            or ``None``. Alternatively, pass the string ``"default"`` (the
            default) to use torchvision's heuristic, which finds the labels
            under a case-insensitive ``"labels"`` key, or else the first key
            containing ``"label"``, and raises if the sample has boxes but no
            such key, or pass ``None`` to filter the boxes without touching any
            labels.
    """

    def __init__(
        self,
        min_points: int,
        labels_getter: str | Callable[[Any], Any] | None = "default",
    ) -> None:
        super().__init__()
        if isinstance(min_points, bool) or not isinstance(min_points, int):
            msg = f"min_points must be an int, got {type(min_points).__name__}."
            raise TypeError(msg)
        if min_points < 0:
            msg = f"min_points must be non-negative, got {min_points}."
            raise ValueError(msg)
        self.min_points = min_points
        self.labels_getter = labels_getter
        self._labels_getter = _parse_labels_getter(labels_getter)

    @override
    def forward(self, *inputs: Any) -> Any:
        """Filter boxes with too few interior points.

        Returns:
            Filtered sample in the same structure as the input.

        Raises:
            ValueError: If called with no inputs. If the sample holds more
                than one box set. If the labels cannot be located or are not
                per-box.
        """
        # Overrides the base forward because ``labels_getter`` needs the nested
        # sample, which the base forward flattens before calling any hook.
        if not inputs:
            msg = "ObjectMinPointsFilter.forward requires at least one input sample"
            raise ValueError(msg)
        inputs = inputs if len(inputs) > 1 else inputs[0]
        flat_inputs, spec = tree_flatten(inputs)

        boxes = _find_boxes(flat_inputs)
        if boxes is None:
            return inputs
        points = [inpt for inpt in flat_inputs if isinstance(inpt, PointCloud3D)]
        params = {
            "valid": self._get_valid_box_mask(boxes, points),
            "labels": _resolve_labels(
                self._labels_getter(inputs), flat_inputs, boxes.shape[0]
            ),
        }
        flat_outputs = [self.transform(inpt, params) for inpt in flat_inputs]
        return tree_unflatten(flat_outputs, spec)

    @override
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Filter a box or label leaf by the box mask.

        Returns:
            The filtered leaf, or ``inpt`` unchanged.
        """
        return _filter_boxes_and_labels(inpt, params["valid"], params["labels"])

    def _get_valid_box_mask(
        self, boxes: BoundingBoxes3D, points: list[PointCloud3D]
    ) -> Tensor:
        raw = boxes.as_subclass(Tensor)
        xyz = (
            torch.cat([p.as_subclass(Tensor)[:, :3] for p in points])
            if points
            else None
        )
        # No point cloud, or only empty ones: no lidar evidence to filter on.
        if xyz is None or xyz.shape[0] == 0 or self.min_points == 0:
            return torch.ones(raw.shape[0], dtype=torch.bool, device=raw.device)
        counts = points_in_boxes_3d(xyz, raw, boxes.format).sum(dim=0)
        return counts >= self.min_points
