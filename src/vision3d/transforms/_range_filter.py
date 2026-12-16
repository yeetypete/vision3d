"""Range-based filtering for points and boxes."""

from collections.abc import Callable
from typing import Any, override

import torch
from torch import Tensor
from torch.utils._pytree import tree_flatten, tree_unflatten

from vision3d.ops import extract_box3d_params
from vision3d.tensors import BoundingBoxes3D, PointCloud3D, wrap

from ._transform import Transform
from ._utils import (
    _filter_boxes_and_labels,
    _find_boxes,
    _parse_labels_getter,
    _resolve_labels,
)


class RangeFilter3D(Transform):
    """Drop points and boxes outside an axis-aligned 3D region.

    Points are filtered by their xyz coordinates; boxes are filtered by
    their **center** (format-agnostic), and any per-box ``labels`` are
    filtered in sync. The sample must hold at most one ``BoundingBoxes3D``
    set (a single mask cannot span box sets of differing length).

    **Must** be applied after transforms that move points or boxes (flip /
    rotate / scale / translate / jitter can push data out of the sensor
    range) and before the model sees the data.

    Args:
        point_cloud_range: Axis-aligned bounds
            ``(x_min, y_min, z_min, x_max, y_max, z_max)``.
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
        point_cloud_range: tuple[float, ...],
        labels_getter: str | Callable[[Any], Any] | None = "default",
    ) -> None:
        super().__init__()
        if len(point_cloud_range) != 6:
            msg = "point_cloud_range must have 6 elements (x_min, y_min, z_min, x_max, y_max, z_max)"
            raise ValueError(msg)
        lows, highs = point_cloud_range[:3], point_cloud_range[3:]
        if any(low > high for low, high in zip(lows, highs, strict=True)):
            msg = f"point_cloud_range must satisfy min <= max on every axis, got {point_cloud_range}."
            raise ValueError(msg)
        self.point_cloud_range = tuple(point_cloud_range)
        self.labels_getter = labels_getter
        self._labels_getter = _parse_labels_getter(labels_getter)

    @override
    def forward(self, *inputs: Any) -> Any:
        """Filter points and boxes outside the configured range.

        Accepts both a single sample dict and an ``(inputs, targets)`` pair.

        Returns:
            Filtered sample in the same structure as the input.

        Raises:
            ValueError: If called with no inputs. If the sample holds more
                than one box set. If the sample has boxes but the default
                ``labels_getter`` cannot find a labels tensor. If
                ``labels_getter`` returns a tensor that is not a leaf of the
                sample (e.g. a copy, view, or nested tensor). If a returned
                label tensor's length does not match the number of boxes.
        """
        # Overrides the base forward because ``labels_getter`` needs the nested
        # sample, which the base forward flattens before calling any hook. As a
        # result, ``check_inputs`` and ``make_params`` are not called.
        if not inputs:
            msg = "RangeFilter3D.forward requires at least one input sample"
            raise ValueError(msg)
        inputs = inputs if len(inputs) > 1 else inputs[0]
        flat_inputs, spec = tree_flatten(inputs)

        boxes = _find_boxes(flat_inputs)

        # Labels are filtered in sync with the boxes, so we only consult the
        # ``labels_getter`` when the sample carries boxes. This keeps a
        # points-only sample working under the default getter without forcing
        # ``labels_getter=None``. The label tensors are matched to their leaf by
        # identity, so the mask applies wherever they live.
        if boxes is None:
            valid = None
            labels: tuple[Tensor, ...] = ()
        else:
            valid = self._get_valid_box_mask(boxes)
            labels = _resolve_labels(
                self._labels_getter(inputs), flat_inputs, boxes.shape[0]
            )

        params = {"valid": valid, "labels": labels}
        flat_outputs = [self.transform(inpt, params) for inpt in flat_inputs]
        return tree_unflatten(flat_outputs, spec)

    @override
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Filter a single flattened leaf according to its type.

        Returns:
            The point cloud filtered by coordinate, boxes/labels filtered
            by the box mask, or ``inpt`` unchanged.
        """
        if isinstance(inpt, PointCloud3D):
            return self._filter_points(inpt)
        return _filter_boxes_and_labels(inpt, params["valid"], params["labels"])

    def _filter_points(self, points: PointCloud3D) -> PointCloud3D:
        pts = points.as_subclass(Tensor)
        min_bound = torch.tensor(
            self.point_cloud_range[:3], dtype=pts.dtype, device=pts.device
        )
        max_bound = torch.tensor(
            self.point_cloud_range[3:], dtype=pts.dtype, device=pts.device
        )
        valid = ((pts[:, :3] >= min_bound) & (pts[:, :3] < max_bound)).all(dim=-1)
        return wrap(pts[valid], like=points)

    def _get_valid_box_mask(self, boxes: BoundingBoxes3D) -> Tensor:
        raw = boxes.as_subclass(Tensor)
        centers, _, _ = extract_box3d_params(raw, boxes.format)
        min_bound = torch.tensor(
            self.point_cloud_range[:3], dtype=raw.dtype, device=raw.device
        )
        max_bound = torch.tensor(
            self.point_cloud_range[3:], dtype=raw.dtype, device=raw.device
        )
        return ((centers >= min_bound) & (centers < max_bound)).all(dim=-1)
