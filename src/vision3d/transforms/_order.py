"""Validation of the order of transforms in a pipeline."""

from collections.abc import Callable, Sequence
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
        unless_followed_by: Transforms that lift the rule for a transform in
            ``before`` when one of them always runs after it.
    """

    before: tuple[type, ...]
    after: tuple[type, ...]
    reason: str
    unless_followed_by: tuple[type, ...] = ()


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
    # RandomModalityDrop is left out: it removes every point or none, and
    # PointSample keeps an empty point cloud empty.
    _OrderRule(
        before=(
            ClosePointFilter,
            ObjectPointsSample,
            RandomLidarSectorDrop,
            RangeFilter3D,
        ),
        after=(PointSample,),
        reason=(
            "it can remove points, leaving fewer than the n points that "
            "PointSample returns"
        ),
        unless_followed_by=(PointSample,),
    ),
)


def _name(transform: _Transform) -> str:
    if isinstance(transform, nn.Module):
        return type(transform).__name__
    return getattr(transform, "__qualname__", type(transform).__name__)


class _Leaf(NamedTuple):
    """A transform in a pipeline that is not a composition transform.

    Attributes:
        transform: The transform.
        followed_by: Transforms that always run after ``transform`` when it
            runs.
    """

    transform: _Transform
    followed_by: tuple[_Transform, ...]


def _check_pair(first: list[_Leaf], second: list[_Leaf]) -> None:
    """Raise if a transform in ``second`` must run before one in ``first``.

    Raises:
        ValueError: If a rule is broken.
    """
    if first:
        for cls, reason in _MUST_RUN_FIRST.items():
            early = next(
                (leaf.transform for leaf in second if isinstance(leaf.transform, cls)),
                None,
            )
            if early is not None:
                msg = f"{_name(early)} must run first: {reason}."
                raise ValueError(msg)
    for rule in _ORDER_RULES:
        late = next(
            (
                leaf.transform
                for leaf in first
                if isinstance(leaf.transform, rule.after)
            ),
            None,
        )
        early = next(
            (
                leaf.transform
                for leaf in second
                if isinstance(leaf.transform, rule.before)
                and not any(
                    isinstance(t, rule.unless_followed_by) for t in leaf.followed_by
                )
            ),
            None,
        )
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


def _always(transform: _Transform) -> tuple[_Transform, ...]:
    """Get the transforms that run every time ``transform`` runs.

    Returns:
        The transforms nested in ``transform`` that are not composition
        transforms and that no random choice or probability skips, or
        ``(transform,)`` if it is not a composition transform.
    """
    children = _children(transform)
    if children is None:
        return (transform,)
    if isinstance(transform, (_T.RandomApply, _T.RandomChoice)):
        return ()
    return tuple(t for child in children for t in _always(child))


def _followers(
    transforms: Sequence[_Transform], later: tuple[_Transform, ...]
) -> list[tuple[_Transform, ...]]:
    """Get the transforms that always run after each of ``transforms``.

    Args:
        transforms: Transforms that run one after another.
        later: Transforms that always run after the last of ``transforms``.

    Returns:
        For each of ``transforms``, the transforms that always run after it.
    """
    followers = []
    for transform in reversed(transforms):
        followers.append(later)
        later = (*_always(transform), *later)
    return followers[::-1]


def _leaves(transform: _Transform, later: tuple[_Transform, ...]) -> list[_Leaf]:
    """Get every transform that ``transform`` may run.

    Args:
        transform: The transform.
        later: Transforms that always run after ``transform``.

    Returns:
        The transforms nested in ``transform`` that are not composition
        transforms, or only ``transform`` if it is not a composition
        transform.
    """
    children = _children(transform)
    if children is None:
        return [_Leaf(transform, later)]
    if isinstance(transform, (_T.RandomChoice, _T.RandomOrder)):
        followers = [later] * len(children)
    else:
        followers = _followers(children, later)
    return [
        leaf
        for child, child_later in zip(children, followers, strict=True)
        for leaf in _leaves(child, child_later)
    ]


def _check_sequence(
    transforms: Sequence[_Transform], later: tuple[_Transform, ...]
) -> None:
    """Check transforms that run one after another.

    Args:
        transforms: The transforms, in the order they run.
        later: Transforms that always run after the last of ``transforms``.

    Raises:
        ValueError: If a rule is broken.
    """  # noqa: DOC502
    followers = _followers(transforms, later)
    for transform, transform_later in zip(transforms, followers, strict=True):
        _check(transform, transform_later)
    leaves = [
        _leaves(transform, transform_later)
        for transform, transform_later in zip(transforms, followers, strict=True)
    ]
    for i, first in enumerate(leaves):
        for second in leaves[i + 1 :]:
            _check_pair(first, second)


def _check(transform: _Transform, later: tuple[_Transform, ...]) -> None:
    """Check the order of the transforms nested in ``transform``.

    Args:
        transform: The transform.
        later: Transforms that always run after ``transform``.

    Raises:
        ValueError: If a rule is broken.
    """  # noqa: DOC502
    children = _children(transform)
    if children is None:
        return
    if isinstance(transform, _T.RandomChoice):
        # Only one branch runs, so branches cannot conflict with each other.
        for child in children:
            _check(child, later)
    elif isinstance(transform, _T.RandomOrder):
        for child in children:
            _check(child, later)
        leaves = [_leaves(child, later) for child in children]
        for i, first in enumerate(leaves):
            for j, second in enumerate(leaves):
                if i != j:
                    _check_pair(first, second)
    else:
        _check_sequence(children, later)


def check_transform_order(
    transforms: _Transform | Sequence[_Transform],
) -> None:
    """Check that transforms run in an order that keeps the sample consistent.

    Some vision3d transforms must run before others. For example,
    :class:`~vision3d.transforms.CopyPaste3D` must run first,
    :class:`~vision3d.transforms.ObjectMinPointsFilter` must run before
    :class:`~vision3d.transforms.RandomModalityDrop`, and transforms that
    remove points, such as :class:`~vision3d.transforms.RangeFilter3D`, must
    run before :class:`~vision3d.transforms.PointSample` unless another
    :class:`~vision3d.transforms.PointSample` always runs after them.
    The composition transforms in :mod:`vision3d.transforms.v2` run this check
    on construction. Call it directly to check a pipeline built another way,
    such as a :class:`torch.nn.Sequential` or a list of transforms applied in
    a loop.

    The check includes transforms nested inside composition transforms. A
    composition transform from :mod:`vision3d.transforms.v2` is checked when
    it is constructed, so it cannot rely on a
    :class:`~vision3d.transforms.PointSample` that runs after it in an
    enclosing pipeline. Use the torchvision composition transform for such a
    nested pipeline, or flatten it.

    Args:
        transforms: A transform, or a sequence of transforms applied in order.

    Raises:
        ValueError: If a transform may run before a transform that must
            precede it.
    """  # noqa: DOC502
    if isinstance(transforms, Sequence):
        _check_sequence(transforms, ())
    else:
        _check(transforms, ())
