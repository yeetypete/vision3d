"""Contract tests run on every public transform of vision3d.

Each transform is described once in ``CASES``: how to build it, and
configurations its constructor must refuse. The same checks then run on every
transform:

- Conventions: the output has the input's structure and types, inputs the
  transform does not handle pass through, the input is not modified.
- Kernels: a transform calls its functionals on every type they have a kernel
  for.
- Randomness: the same seed gives the same output, also after pickling, and
  ``p=0`` returns the input.
- Empty inputs: a sample without points or boxes does not crash.
- Configuration: invalid arguments are refused when the transform is built.

The coverage test fails when a public transform has no entry. What a transform
does to its input is tested in the per-transform test files, and how kernels
move space in ``test_functional_contracts.py``.
"""

import copy
import inspect
import pickle
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from unittest import mock

import pytest
import torch
from common_utils import (
    VISION3D_TYPES,
    check_transform,
    kernels_registered_from_outside,
    make_fusion_sample,
    make_grid_mask_3d,
    registered_kernels,
)
from torch import Tensor
from torch.utils._pytree import tree_flatten

from vision3d import transforms as T
from vision3d.tensors import (
    BoundingBoxes3D,
    CameraExtrinsics,
    CameraImages,
    CameraIntrinsics,
    PointCloud3D,
)
from vision3d.transforms._transform import _RandomApplyTransform

_CAMERA_TYPES = (CameraImages, CameraExtrinsics, CameraIntrinsics)


@dataclass(frozen=True)
class TransformCase:
    """One public transform as the contract tests build it.

    Attributes:
        cls: The transform.
        kwargs: Builds valid constructor arguments. Called inside the test, so
            that tensors land on the test device.
        invalid: Arguments the constructor must refuse, each merged into
            ``kwargs``.
        refuses: Input types the transform documents it cannot handle. They
            are left out of the sample.
        calls_no_functional: The transform works on its inputs directly, so
            there are no kernels to check.
        filters_labels: The transform rewrites the label tensor its
            ``labels_getter`` returns, so labels do not pass through.
    """

    cls: type[T.Transform]
    kwargs: Callable[[], dict[str, Any]] = dict
    invalid: tuple[dict[str, Any], ...] = ()
    refuses: tuple[type, ...] = ()
    calls_no_functional: bool = False
    filters_labels: bool = False

    @property
    def random_apply(self) -> bool:
        """Whether the transform is applied with probability ``p``."""
        return issubclass(self.cls, _RandomApplyTransform)

    def build(self, *, p: float = 1.0, **kwargs: Any) -> T.Transform:
        """Build the transform, applied with probability ``p`` if it takes one.

        Returns:
            The transform.
        """
        kwargs = {**self.kwargs(), **kwargs}
        if self.random_apply:
            kwargs.setdefault("p", p)
        return self.cls(**kwargs)

    def sample(self) -> dict[str, Any]:
        """Build a sample with every tensor type the transform accepts.

        Returns:
            The sample, with a string and ``None`` as non-tensor leaves.
        """
        sample = {
            **make_fusion_sample(),
            "grid": make_grid_mask_3d(spatial_shape=(6, 7, 5)),
            "token": "frame-0",
            "missing": None,
        }
        return {k: v for k, v in sample.items() if not isinstance(v, self.refuses)}


CASES: dict[str, TransformCase] = {
    case.cls.__name__: case
    for case in (
        TransformCase(T.ClosePointFilter, invalid=({"radius": -1.0},)),
        TransformCase(
            T.ConvertBoundingBox3DFormat,
            lambda: {"format": "XYZLWHQ"},
            calls_no_functional=True,
        ),
        TransformCase(
            T.ObjectMinPointsFilter,
            lambda: {"min_points": 1},
            invalid=({"min_points": -1}, {"min_points": 1.5}),
            calls_no_functional=True,
            filters_labels=True,
        ),
        TransformCase(
            T.ObjectPointsSample,
            lambda: {"keep_ratio": 0.5},
            invalid=(
                {"keep_ratio": 1.5},
                {"keep_ratio": None, "keep": -1},
                {"keep": 1},
                {"p_object": 2.0},
            ),
            calls_no_functional=True,
        ),
        TransformCase(T.PointJitter, invalid=({"sigma": -1.0},)),
        TransformCase(T.PointSample, lambda: {"n": 8}, invalid=({"n": -1},)),
        TransformCase(T.PointShuffle),
        TransformCase(
            T.RandomCameraDrop,
            invalid=({"num_cameras": -1}, {"num_cameras": (3, 1)}),
        ),
        TransformCase(T.RandomFlip3D, invalid=({"axis": "w"},), refuses=_CAMERA_TYPES),
        TransformCase(
            T.RandomLidarSectorDrop,
            invalid=(
                {"fov_range": (-1.0, 1.0)},
                {"fov_range": (3.0, 1.0)},
                {"axis": (0.0, 0.0, 0.0)},
            ),
        ),
        TransformCase(
            T.RandomModalityDrop, invalid=({"weights": {PointCloud3D: -1.0}},)
        ),
        TransformCase(
            T.RandomRotate3D,
            invalid=({"axis": (0.0, 0.0, 0.0)}, {"angle_range": -1.0}),
        ),
        TransformCase(
            T.RandomScale3D,
            invalid=({"scale_range": (-1.0, 1.0)}, {"scale_range": (2.0, 1.0)}),
        ),
        TransformCase(T.RandomTranslate3D, invalid=({"translation_range": -1.0},)),
        TransformCase(
            T.RangeFilter3D,
            lambda: {"point_cloud_range": (-50, -50, -50, 50, 50, 50)},
            invalid=(
                {"point_cloud_range": (1, 2, 3)},
                {"point_cloud_range": (5, 5, 5, -5, -5, -5)},
            ),
            calls_no_functional=True,
            filters_labels=True,
        ),
        TransformCase(
            T.ResampleGrid,
            lambda: {"affine": torch.eye(4, dtype=torch.float64), "size": [4, 4, 4]},
            invalid=({"size": [4]}, {"size": [0, 4, 4]}),
        ),
    )
}

# Public transforms without a case, with the reason.
NOT_COVERED: dict[str, str] = {
    "Transform": "the base class",
    "CopyPaste3D": "takes batches and keeps a database, see test_copy_paste_3d.py",
}


def _assert_same(actual: Any, expected: Any) -> None:
    """Both samples have the same structure, types, values and metadata."""
    leaves, spec = tree_flatten(actual)
    expected_leaves, expected_spec = tree_flatten(expected)
    assert spec == expected_spec
    for a, e in zip(leaves, expected_leaves, strict=True):
        assert type(a) is type(e)
        if not isinstance(e, Tensor):
            assert a == e
            continue
        # vision3d tensors keep metadata such as the box format or a grid's
        # affine as attributes.
        torch.testing.assert_close(
            a.as_subclass(Tensor), e.as_subclass(Tensor), rtol=0, atol=0
        )
        assert vars(a).keys() == vars(e).keys()
        for name, value in vars(e).items():
            if isinstance(value, Tensor):
                assert torch.equal(getattr(a, name), value), f"`{name}` differs"
            else:
                assert getattr(a, name) == value, f"`{name}` differs"


def check_transform_conventions(case: TransformCase) -> None:
    """Check the output's structure and types, and pass-through.

    Raises:
        AssertionError: If a convention is broken.
    """  # noqa: DOC502
    # check_transform expects labels to pass through.
    kwargs: dict[str, Any] = {"labels_getter": None} if case.filters_labels else {}
    check_transform(case.build(**kwargs), case.sample())


def check_transform_reaches_every_kernel(case: TransformCase) -> None:
    """Check that every type with a kernel for the transform's functionals gets it.

    A type missing from ``_transformed_types`` would pass through, so a sample's
    grid could stay in place while its points move.

    Raises:
        AssertionError: If a kernel is not called, or one is called that
            vision3d does not register.
    """  # noqa: DOC502
    called: set[tuple[Callable[..., Any], type]] = set()
    call_kernel = T.Transform._call_kernel

    def record(
        self: T.Transform,
        functional: Callable[..., Any],
        inpt: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        called.add((functional, type(inpt)))
        return call_kernel(self, functional, inpt, *args, **kwargs)

    with mock.patch.object(T.Transform, "_call_kernel", record):
        case.build()(case.sample())

    functionals = {functional for functional, _ in called}
    assert bool(functionals) != case.calls_no_functional
    expected = {
        (f, cls) for f, cls in registered_kernels("vision3d") if f in functionals
    }
    assert called == expected


def check_transform_does_not_modify_input(case: TransformCase) -> None:
    """Check that the transform leaves its input sample as it was.

    Raises:
        AssertionError: If the input changed.
    """  # noqa: DOC502
    sample = case.sample()
    before = copy.deepcopy(sample)
    case.build()(sample)
    _assert_same(sample, before)


def check_transform_is_reproducible(case: TransformCase) -> None:
    """Check that a seed fixes the output, also for a pickled copy.

    Raises:
        AssertionError: If two runs with the same seed differ.
    """  # noqa: DOC502
    transform, sample = case.build(p=0.5), case.sample()
    restored = pickle.loads(pickle.dumps(transform))
    for seed in range(4):
        torch.manual_seed(seed)
        expected = transform(sample)
        torch.manual_seed(seed)
        _assert_same(restored(sample), expected)


def check_transform_p_zero_is_identity(case: TransformCase) -> None:
    """Check that ``p=0`` returns the input.

    Raises:
        AssertionError: If the output differs from the input.
    """  # noqa: DOC502
    sample = case.sample()
    _assert_same(case.build(p=0.0)(sample), sample)


def check_transform_accepts_empty_inputs(case: TransformCase, empty: str) -> None:
    """Check that a sample without points, without boxes, or without both works.

    Args:
        case: The transform.
        empty: ``"points"``, ``"boxes"`` or ``"both"``.

    Raises:
        AssertionError: If the output's structure or types differ, or an
            emptied tensor is no longer empty.
    """  # noqa: DOC502
    sample = case.sample()
    if empty != "boxes":
        sample["points"] = PointCloud3D(sample["points"].as_subclass(Tensor)[:0])
    if empty != "points":
        boxes = sample["boxes"]
        sample["boxes"] = BoundingBoxes3D(
            boxes.as_subclass(Tensor)[:0], format=boxes.format
        )
        sample["labels"] = sample["labels"][:0]
    out = case.build()(sample)
    assert out.keys() == sample.keys()
    for key, value in sample.items():
        assert type(out[key]) is type(value)
    if empty != "boxes":
        assert len(out["points"]) == 0
    if empty != "points":
        assert len(out["boxes"]) == len(out["labels"]) == 0


def check_transform_refuses_invalid_config(
    case: TransformCase, kwargs: dict[str, Any]
) -> None:
    """Check that the constructor refuses ``kwargs`` and names the argument.

    Raises:
        AssertionError: If the transform is built, or the error does not name
            one of the arguments.
    """
    # A misspelled argument would raise a TypeError too.
    assert kwargs.keys() <= inspect.signature(case.cls).parameters.keys()
    try:
        case.build(**kwargs)
    except (ValueError, TypeError) as error:
        message = str(error)
    else:
        msg = f"{case.cls.__name__} accepted {kwargs}"
        raise AssertionError(msg)
    assert any(name in message for name in kwargs), message


def check_transform_refuses_invalid_p(case: TransformCase, p: float) -> None:
    """Check that a probability outside ``[0, 1]`` is refused.

    Raises:
        AssertionError: If the transform is built, or the error does not name
            ``p``.
    """
    try:
        case.build(p=p)
    except ValueError as error:
        message = str(error)
    else:
        msg = f"{case.cls.__name__} accepted p={p}"
        raise AssertionError(msg)
    assert "`p`" in message, message


_ALL = pytest.mark.parametrize("name", CASES)
_RANDOM_APPLY = pytest.mark.parametrize(
    "name", [name for name, case in CASES.items() if case.random_apply]
)


@_ALL
def test_transform_conventions(name: str) -> None:
    check_transform_conventions(CASES[name])


@_ALL
def test_transform_reaches_every_kernel(name: str) -> None:
    check_transform_reaches_every_kernel(CASES[name])


@_ALL
def test_transform_does_not_modify_input(name: str) -> None:
    check_transform_does_not_modify_input(CASES[name])


@_ALL
def test_transform_is_reproducible(name: str) -> None:
    check_transform_is_reproducible(CASES[name])


@_RANDOM_APPLY
def test_transform_p_zero_is_identity(name: str) -> None:
    check_transform_p_zero_is_identity(CASES[name])


@_ALL
@pytest.mark.parametrize("empty", ["points", "boxes", "both"])
def test_transform_accepts_empty_inputs(name: str, empty: str) -> None:
    check_transform_accepts_empty_inputs(CASES[name], empty)


@pytest.mark.only_device("cpu")
@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        pytest.param(name, kwargs, id=f"{name}-{kwargs}")
        for name, case in CASES.items()
        for kwargs in case.invalid
    ],
)
def test_transform_refuses_invalid_config(name: str, kwargs: dict[str, Any]) -> None:
    check_transform_refuses_invalid_config(CASES[name], kwargs)


@pytest.mark.only_device("cpu")
@_RANDOM_APPLY
@pytest.mark.parametrize("p", [-0.1, 1.1])
def test_transform_refuses_invalid_p(name: str, p: float) -> None:
    check_transform_refuses_invalid_p(CASES[name], p)


@pytest.mark.only_device("cpu")
def test_every_public_transform_has_a_case() -> None:
    public = {name for name in T.__all__ if inspect.isclass(getattr(T, name))}
    missing = sorted(public - set(CASES) - set(NOT_COVERED))
    assert not missing, f"add a TransformCase to CASES for: {missing}"


@pytest.mark.only_device("cpu")
def test_sample_has_every_vision3d_type() -> None:
    types = {type(value) for value in CASES["PointShuffle"].sample().values()}
    missing = sorted(cls.__name__ for cls in set(VISION3D_TYPES) - types)
    assert not missing, f"add to TransformCase.sample: {missing}"


@pytest.mark.only_device("cpu")
def test_kernels_from_outside_change_no_transform_check() -> None:
    """A kernel another package registers is not expected of vision3d's transforms."""
    with kernels_registered_from_outside():
        for case in CASES.values():
            check_transform_reaches_every_kernel(case)
