"""Tests for the transform order check."""

import pickle
from collections.abc import Callable
from typing import Any

import pytest
import torchvision.transforms.v2 as tv_v2
from torch import nn

from vision3d.transforms import (
    ClosePointFilter,
    CopyPaste3D,
    ObjectMinPointsFilter,
    ObjectPointsSample,
    PointJitter,
    PointSample,
    RandomFlip3D,
    RandomLidarSectorDrop,
    RandomModalityDrop,
    RandomRotate3D,
    RandomTranslate3D,
    RangeFilter3D,
    check_transform_order,
    v2,
)
from vision3d.transforms._order import _MUST_RUN_FIRST, _ORDER_RULES


def _copy_paste() -> CopyPaste3D:
    return CopyPaste3D(target_counts={0: 1})


def _range_filter() -> RangeFilter3D:
    return RangeFilter3D(point_cloud_range=(-50, -50, -5, 50, 50, 3))


#: Filters that remove points, keyed by class name.
_FILTERS: dict[str, Callable[[], Any]] = {
    "ClosePointFilter": ClosePointFilter,
    "RangeFilter3D": _range_filter,
}

#: Dropout transforms, which simulate missing returns, keyed by class name.
_DROPOUTS: dict[str, Callable[[], Any]] = {
    "ObjectPointsSample": lambda: ObjectPointsSample(keep=1),
    "RandomLidarSectorDrop": RandomLidarSectorDrop,
    "RandomModalityDrop": RandomModalityDrop,
}


#: Pipelines in a valid order.
_VALID: dict[str, Callable[[], Any]] = {
    "copy_paste_first": lambda: [_copy_paste(), RandomRotate3D(), PointJitter()],
    "filter_before_modality_drop": lambda: [
        ObjectMinPointsFilter(min_points=1),
        RandomModalityDrop(),
    ],
    "sector_drop_before_translate": lambda: [
        RandomLidarSectorDrop(),
        RandomTranslate3D(),
    ],
    "unconstrained": lambda: [RandomTranslate3D(), RandomRotate3D()],
    "close_point_filter_before_spatial": lambda: [
        ClosePointFilter(),
        RandomRotate3D(),
    ],
    # Flips keep the square that ClosePointFilter removes in place.
    "close_point_filter_after_flip": lambda: [RandomFlip3D(), ClosePointFilter()],
    "range_filter_after_spatial": lambda: [
        RandomFlip3D(),
        RandomRotate3D(),
        _range_filter(),
    ],
    "point_sample_again_after_filter": lambda: [
        PointSample(n=100),
        _range_filter(),
        PointSample(n=10),
    ],
    "point_sample_again_in_compose": lambda: [
        PointSample(n=100),
        tv_v2.Compose([_range_filter(), PointSample(n=10)]),
    ],
    "point_sample_again_after_compose": lambda: [
        tv_v2.Compose([PointSample(n=100), _range_filter()]),
        PointSample(n=10),
    ],
    "nested_copy_paste_first": lambda: [
        tv_v2.RandomApply([_copy_paste()]),
        RandomRotate3D(),
    ],
    "choice_branches_independent": lambda: tv_v2.RandomChoice(
        [RandomTranslate3D(), RandomLidarSectorDrop()]
    ),
    "random_order_unconstrained": lambda: tv_v2.RandomOrder(
        [RandomTranslate3D(), RandomRotate3D()]
    ),
    # The check cannot see which transforms a Lambda runs.
    "lambda_contents_unchecked": lambda: [
        tv_v2.Lambda(RandomTranslate3D()),
        RandomLidarSectorDrop(),
    ],
}

#: Pipelines that break a constraint.
_INVALID: dict[str, Callable[[], Any]] = {
    "copy_paste_not_first": lambda: [PointJitter(), _copy_paste()],
    "copy_paste_after_function": lambda: [lambda x: x, _copy_paste()],
    "close_point_filter_after_translate": lambda: [
        RandomTranslate3D(),
        ClosePointFilter(),
    ],
    "range_filter_before_rotate": lambda: [_range_filter(), RandomRotate3D()],
    "range_filter_before_point_jitter": lambda: [_range_filter(), PointJitter()],
    "range_filter_before_image_flip": lambda: [
        _range_filter(),
        v2.RandomHorizontalFlip(),
    ],
    "modality_drop_before_filter": lambda: [
        RandomModalityDrop(),
        ObjectMinPointsFilter(min_points=1),
    ],
    "translate_before_sector_drop": lambda: [
        RandomTranslate3D(),
        RandomLidarSectorDrop(),
    ],
    "point_sample_again_maybe": lambda: [
        PointSample(n=100),
        _range_filter(),
        tv_v2.RandomApply([PointSample(n=10)]),
    ],
    "nested_compose": lambda: [
        tv_v2.Compose([RandomTranslate3D()]),
        tv_v2.RandomApply([RandomLidarSectorDrop()]),
    ],
    "inside_compose": lambda: tv_v2.Compose(
        [RandomTranslate3D(), RandomLidarSectorDrop()]
    ),
    "inside_sequential": lambda: nn.Sequential(
        RandomTranslate3D(), RandomLidarSectorDrop()
    ),
    "choice_branch_before": lambda: [
        tv_v2.RandomChoice([RandomRotate3D(), RandomTranslate3D()]),
        RandomLidarSectorDrop(),
    ],
    "inside_choice_branch": lambda: tv_v2.RandomChoice(
        [tv_v2.Compose([RandomTranslate3D(), RandomLidarSectorDrop()])]
    ),
    "random_order": lambda: tv_v2.RandomOrder(
        [RandomLidarSectorDrop(), RandomTranslate3D()]
    ),
    "random_order_nested": lambda: tv_v2.RandomOrder(
        [tv_v2.Compose([_copy_paste()]), RandomRotate3D()]
    ),
}


class TestCheckTransformOrder:
    @pytest.mark.parametrize("name", sorted(_VALID))
    def test_valid(self, name: str) -> None:
        check_transform_order(_VALID[name]())

    @pytest.mark.parametrize("name", sorted(_INVALID))
    def test_invalid(self, name: str) -> None:
        with pytest.raises(ValueError, match=r"must run (before|first)"):
            check_transform_order(_INVALID[name]())

    def test_message_names_transforms(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"^RandomLidarSectorDrop must run before RandomTranslate3D: ",
        ):
            check_transform_order([RandomTranslate3D(), RandomLidarSectorDrop()])

    def test_message_must_run_first(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"^CopyPaste3D must run first: ",
        ):
            check_transform_order([PointJitter(), _copy_paste()])


class TestPointSampleOrder:
    @pytest.mark.parametrize("name", sorted(_FILTERS))
    def test_after_filter(self, name: str) -> None:
        check_transform_order([_FILTERS[name](), PointSample(n=10)])

    @pytest.mark.parametrize("name", sorted(_FILTERS))
    def test_before_filter(self, name: str) -> None:
        with pytest.raises(
            ValueError, match=rf"^{name} must run before PointSample: it can remove"
        ):
            check_transform_order([PointSample(n=10), _FILTERS[name]()])

    @pytest.mark.parametrize("name", sorted(_DROPOUTS))
    def test_after_dropout(self, name: str) -> None:
        check_transform_order([_DROPOUTS[name](), PointSample(n=10)])

    @pytest.mark.parametrize("name", sorted(_DROPOUTS))
    def test_before_dropout(self, name: str) -> None:
        check_transform_order([PointSample(n=10), _DROPOUTS[name]()])


class TestOrderRules:
    """The rules must not contradict each other."""

    def test_must_run_first_not_in_any_after(self) -> None:
        for cls in _MUST_RUN_FIRST:
            for rule in _ORDER_RULES:
                assert not any(
                    issubclass(cls, after) or issubclass(after, cls)
                    for after in rule.after
                ), (cls, rule)

    def test_no_cycles(self) -> None:
        edges: dict[type, set[type]] = {}
        for rule in _ORDER_RULES:
            for before in rule.before:
                edges.setdefault(before, set()).update(rule.after)

        def reaches(start: type, goal: type, seen: set[type]) -> bool:
            for nxt in edges.get(start, ()):
                if nxt is goal or (
                    nxt not in seen and reaches(nxt, goal, seen | {nxt})
                ):
                    return True
            return False

        for cls in edges:
            assert not reaches(cls, cls, set()), cls


#: Constructors of each vision3d container from a list of transforms.
_CONTAINERS: dict[str, Callable[[list[Any]], nn.Module]] = {
    "Compose": v2.Compose,
    "RandomApply": v2.RandomApply,
    "RandomOrder": v2.RandomOrder,
    "RandomChoice": lambda transforms: v2.RandomChoice([tv_v2.Compose(transforms)]),
}


class TestV2Containers:
    @pytest.mark.parametrize("name", sorted(_CONTAINERS))
    def test_rejects_invalid_order(self, name: str) -> None:
        with pytest.raises(ValueError, match=r"must run (before|first)"):
            _CONTAINERS[name]([RandomTranslate3D(), RandomLidarSectorDrop()])

    @pytest.mark.parametrize("name", ["Compose", "RandomApply", "RandomChoice"])
    def test_accepts_valid_order(self, name: str) -> None:
        _CONTAINERS[name]([RandomLidarSectorDrop(), RandomTranslate3D()])

    @pytest.mark.parametrize(
        "name", ["Compose", "RandomApply", "RandomChoice", "RandomOrder"]
    )
    def test_subclasses_torchvision(self, name: str) -> None:
        cls = getattr(v2, name)
        assert issubclass(cls, getattr(tv_v2, name))
        assert cls.__module__ == "vision3d.transforms.v2"

    def test_pickles(self) -> None:
        compose = pickle.loads(pickle.dumps(v2.Compose([RandomTranslate3D()])))
        assert type(compose) is v2.Compose
