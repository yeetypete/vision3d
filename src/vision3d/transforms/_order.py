"""Validation of the order of transforms in a pipeline."""

from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

import torchvision.transforms.v2 as _T
from torch import nn

from ._copy_paste_3d import CopyPaste3D
from ._dropout import RandomLidarSectorDrop, RandomModalityDrop
from ._geometry import RandomFlip3D, RandomRotate3D, RandomScale3D, RandomTranslate3D
from ._object_min_points_filter import ObjectMinPointsFilter
from ._point_cloud import ClosePointFilter, ObjectPointsSample, PointJitter, PointSample
from ._range_filter import RangeFilter3D

_Transform = Callable[..., Any]

#: Transforms that move the scene in its frame. torchvision's flips reflect a
#: world axis in vision3d samples.
_SPATIAL: tuple[type, ...] = (
    RandomFlip3D,
    RandomRotate3D,
    RandomScale3D,
    RandomTranslate3D,
    _T.RandomHorizontalFlip,
    _T.RandomVerticalFlip,
)

#: Transforms that must run before every other transform in a pipeline,
#: with the reason.
_MUST_RUN_FIRST: dict[type, str] = {
    CopyPaste3D: (
        "pasted objects keep their original coordinates, so they would not "
        "follow an earlier transform that moves the scene, and could fill "
        "regions that an earlier transform dropped"
    ),
}


class _OrderRule(NamedTuple):
    """A rule that some transforms must run before others.

    Attributes:
        before: Transforms that must run before every transform in ``after``
            in the same pipeline.
        after: Transforms that must run after every transform in ``before``.
        reason: Why the order matters, shown in the error message.
    """

    before: tuple[type, ...]
    after: tuple[type, ...]
    reason: str


_ORDER_RULES: tuple[_OrderRule, ...] = (
    _OrderRule(
        before=(ObjectMinPointsFilter,),
        after=(RandomModalityDrop,),
        reason=(
            "RandomModalityDrop can empty the point cloud, after which "
            "ObjectMinPointsFilter would drop every box"
        ),
    ),
    _OrderRule(
        before=(RandomLidarSectorDrop,),
        after=(RandomTranslate3D,),
        reason=(
            "RandomLidarSectorDrop measures its window from the origin of the "
            "point cloud's frame, which RandomTranslate3D moves away from the "
            "sensor"
        ),
    ),
    _OrderRule(
        before=(ClosePointFilter,),
        after=(RandomRotate3D, RandomScale3D, RandomTranslate3D),
        reason=(
            "ClosePointFilter removes points close to the origin of the point "
            "cloud's frame, which no longer matches the sensor once the scene "
            "is rotated, scaled, or translated"
        ),
    ),
    _OrderRule(
        before=(*_SPATIAL, PointJitter),
        after=(RangeFilter3D,),
        reason=(
            "it can move points or boxes out of the range that RangeFilter3D keeps"
        ),
    ),
    # RandomModalityDrop is left out. It removes every point or none, and
    # PointSample returns an empty point cloud empty, so either order gives
    # the same result.
    _OrderRule(
        before=(
            ClosePointFilter,
            ObjectPointsSample,
            RandomLidarSectorDrop,
            RangeFilter3D,
        ),
        after=(PointSample,),
        reason=(
            "it can remove points, so the point cloud would end up with fewer "
            "than the n points that PointSample returns"
        ),
    ),
)


def _name(transform: _Transform) -> str:
    if isinstance(transform, nn.Module):
        return type(transform).__name__
    return getattr(transform, "__qualname__", type(transform).__name__)


def _check_pair(first: list[_Transform], second: list[_Transform]) -> None:
    """Raise if a transform in ``second`` must run before one in ``first``.

    Raises:
        ValueError: If a rule is broken.
    """
    if first:
        for cls, reason in _MUST_RUN_FIRST.items():
            early = next((t for t in second if isinstance(t, cls)), None)
            if early is not None:
                msg = f"{_name(early)} must run first: {reason}."
                raise ValueError(msg)
    for rule in _ORDER_RULES:
        late = next((t for t in first if isinstance(t, rule.after)), None)
        early = next((t for t in second if isinstance(t, rule.before)), None)
        if late is not None and early is not None:
            msg = f"{_name(early)} must run before {_name(late)}: {rule.reason}."
            raise ValueError(msg)


def _children(transform: _Transform) -> list[_Transform] | None:
    """Get the transforms that a composition transform holds.

    Returns:
        The held transforms, or ``None`` if ``transform`` is not a
        composition transform.
    """
    if isinstance(transform, nn.Sequential):
        return list(transform)
    if isinstance(
        transform, (_T.Compose, _T.RandomApply, _T.RandomChoice, _T.RandomOrder)
    ):
        return list(transform.transforms)
    return None


def _leaves(transform: _Transform) -> list[_Transform]:
    """Get every transform that ``transform`` may run.

    Returns:
        The transforms nested in ``transform`` that are not composition
        transforms, or ``[transform]`` if it is not a composition transform.
    """
    children = _children(transform)
    if children is None:
        return [transform]
    return [leaf for child in children for leaf in _leaves(child)]


def _check_sequence(transforms: Iterable[_Transform]) -> None:
    """Check transforms that run one after another.

    Raises:
        ValueError: If a rule is broken.
    """  # noqa: DOC502
    leaves = [_leaves(transform) for transform in transforms]
    for i, first in enumerate(leaves):
        for second in leaves[i + 1 :]:
            _check_pair(first, second)


def _check(transform: _Transform) -> None:
    """Check the order of the transforms nested in ``transform``.

    Raises:
        ValueError: If a rule is broken.
    """  # noqa: DOC502
    children = _children(transform)
    if children is None:
        return
    for child in children:
        _check(child)
    if isinstance(transform, _T.RandomChoice):
        # Only one branch runs, so branches cannot conflict with each other.
        return
    if isinstance(transform, _T.RandomOrder):
        leaves = [_leaves(child) for child in children]
        for i, first in enumerate(leaves):
            for j, second in enumerate(leaves):
                if i != j:
                    _check_pair(first, second)
        return
    _check_sequence(children)


def check_transform_order(
    transforms: _Transform | Sequence[_Transform],
) -> None:
    """Check that transforms run in an order that keeps the sample consistent.

    Some vision3d transforms must run before others. For example,
    :class:`~vision3d.transforms.CopyPaste3D` must run first,
    :class:`~vision3d.transforms.ObjectMinPointsFilter` must run before
    :class:`~vision3d.transforms.RandomModalityDrop`, and
    :class:`~vision3d.transforms.PointSample` must run after the transforms
    that remove points, such as :class:`~vision3d.transforms.RangeFilter3D`.
    The composition transforms in :mod:`vision3d.transforms.v2` run this check
    on construction. Call it directly to check a pipeline built another way,
    such as a :class:`torch.nn.Sequential` or a list of transforms applied in
    a loop.

    The check includes transforms nested inside composition transforms.

    Args:
        transforms: A transform, or a sequence of transforms applied in order.

    Raises:
        ValueError: If a transform may run before a transform that must
            precede it.
    """  # noqa: DOC502
    if isinstance(transforms, Sequence):
        for transform in transforms:
            _check(transform)
        _check_sequence(transforms)
    else:
        _check(transforms)
