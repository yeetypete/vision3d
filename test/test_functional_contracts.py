"""Contract tests run on every kernel vision3d registers.

vision3d registers kernels in two places: on its own functionals
(:mod:`vision3d.transforms.functional`) and on torchvision's v2 functionals,
for the vision3d tensor types. These tests read both registries, so a new
kernel is checked without new test code:

- Conventions: a kernel returns its input's type, device, dtype and box
  format, does not write to its input, and gives the same result on CUDA as
  on CPU.
- Signatures: a kernel's parameters match its functional's.
- Dispatch: a vision3d functional raises :class:`TypeError` for every type it
  has no kernel for.
- Agreement: the kernels of one geometric functional move space the same way.
  The point cloud kernel is the reference; boxes, extrinsics and grids are
  compared with it. Camera intrinsics are not: whether images, intrinsics and
  extrinsics still project points to the right pixel is tested in
  ``test_transforms_v2.py``.

Each functional is described once in ``CASES``, and each tensor type once in
``INPUTS``. The coverage tests fail when a registered functional or type has
no entry, or when a functional with kernels for points and another spatial
type has no entry in ``MOTIONS``.

Tests of specific values and edge cases stay in the per-functional test files.
"""

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
import torch
from common_utils import (
    VISION3D_TYPES,
    kernels_registered_from_outside,
    make_bounding_boxes_3d,
    make_camera_images,
    make_camera_intrinsics,
    make_grid_mask_3d,
    make_point_cloud_3d,
    registered_kernels,
)
from torch import Tensor
from torchvision.transforms.v2 import functional as TVF
from torchvision.transforms.v2.functional._utils import (
    _KERNEL_REGISTRY as _TV_KERNEL_REGISTRY,
)

from vision3d.ops import box3d_corners, extract_box3d_params
from vision3d.tensors import (
    BoundingBox3DFormat,
    BoundingBoxes3D,
    CameraExtrinsics,
    CameraImages,
    CameraIntrinsics,
    GridMask3D,
    PointCloud3D,
)
from vision3d.transforms import functional as F
from vision3d.transforms.functional._registry import _KERNEL_REGISTRY

# Only vision3d's kernels: a package that registers kernels from outside does
# not change what this file checks. See test_kernels_from_outside_are_not_listed.
REGISTERED = registered_kernels("vision3d")
_REGISTERED_SET = set(REGISTERED)


# ---------------------------------------------------------------------------
# Inputs: a few variants per tensor type.
# ---------------------------------------------------------------------------


def _rotation(axis: tuple[float, float, float], angle: float) -> Tensor:
    """Build the rotation about ``axis`` by ``angle``.

    Returns:
        ``[3, 3]`` float64 rotation matrix on the default device.
    """
    a = torch.tensor(axis, dtype=torch.float64)
    a = a / a.norm()
    k = torch.zeros(3, 3, dtype=torch.float64)
    k[0, 1], k[0, 2], k[1, 2] = -a[2], a[1], -a[0]
    k = k - k.T
    eye = torch.eye(3, dtype=torch.float64)
    return eye + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def make_rigid_camera_extrinsics(
    *, num_cameras: int = 3, dtype: torch.dtype = torch.float32
) -> CameraExtrinsics:
    """Build random proper rigid transforms, so that rotation errors show.

    Returns:
        ``[num_cameras, 4, 4]`` extrinsics.
    """
    mats = torch.eye(4, dtype=torch.float64).repeat(num_cameras, 1, 1)
    for m in mats:
        axis = tuple(torch.randn(3).tolist())
        m[:3, :3] = _rotation(axis, float(torch.rand(())) * math.pi)
        m[:3, 3] = torch.randn(3, dtype=torch.float64) * 2
    return CameraExtrinsics(mats.to(dtype))


INPUTS: dict[type, dict[str, Callable[[], Any]]] = {
    PointCloud3D: {
        str(dt).removeprefix("torch."): (
            lambda dt=dt: make_point_cloud_3d(num_points=64, num_features=2, dtype=dt)
        )
        for dt in (torch.float32, torch.float64)
    },
    BoundingBoxes3D: {
        **{
            fmt.value: lambda fmt=fmt: make_bounding_boxes_3d(format=fmt, num_boxes=4)
            for fmt in BoundingBox3DFormat
        },
        "XYZLWHYPR-float64": lambda: make_bounding_boxes_3d(
            format=BoundingBox3DFormat.XYZLWHYPR, num_boxes=4, dtype=torch.float64
        ),
    },
    CameraImages: {
        "float32": lambda: make_camera_images(num_cameras=3, height=16, width=24),
        "uint8": lambda: CameraImages(
            (make_camera_images(num_cameras=3, height=16, width=24) * 255).to(
                torch.uint8
            )
        ),
    },
    CameraExtrinsics: {
        str(dt).removeprefix("torch."): (
            lambda dt=dt: make_rigid_camera_extrinsics(dtype=dt)
        )
        for dt in (torch.float32, torch.float64)
    },
    CameraIntrinsics: {
        str(dt).removeprefix("torch."): (
            lambda dt=dt: make_camera_intrinsics(num_cameras=3, dtype=dt)
        )
        for dt in (torch.float32, torch.float64)
    },
    GridMask3D: {
        str(dt).removeprefix("torch."): (
            lambda dt=dt: make_grid_mask_3d(spatial_shape=(6, 7, 5), dtype=dt)
        )
        for dt in (torch.int64, torch.float32)
    },
}


# ---------------------------------------------------------------------------
# Cases: how to call each functional, whatever the input type.
# ---------------------------------------------------------------------------

_TILTED = ((0.3, -0.5, 1.0), 0.7)


def _refuses_rotation(inpt: Any, *, tilted: bool) -> type[Exception] | None:
    """The documented refusals of ``rotate_3d`` for boxes.

    Returns:
        The exception ``rotate_3d`` raises for ``inpt``, or ``None``.
    """
    if not isinstance(inpt, BoundingBoxes3D):
        return None
    if not BoundingBox3DFormat.is_rotated(inpt.format):
        return NotImplementedError
    if tilted and inpt.format is BoundingBox3DFormat.XYZLWHY:
        return ValueError
    return None


@dataclass(frozen=True)
class FunctionalCase:
    """One functional as the contract tests call it.

    Attributes:
        kwargs: Builds the keyword arguments. Called inside the test, so that
            tensors land on the test device.
        random: The functional draws from the global RNG, so CUDA and CPU
            outputs are not comparable.
        casts: The functional changes the dtype on purpose.
        refuses: Returns the exception the functional documents for an input
            it does not support, or ``None``.
    """

    kwargs: Callable[[], dict[str, Any]] = dict
    random: bool = False
    casts: bool = False
    refuses: Callable[[Any], type[Exception] | None] = lambda _: None


CASES: dict[Callable[..., Any], FunctionalCase] = {
    F.flip_3d: FunctionalCase(lambda: {"axis": "y"}),
    F.translate_3d: FunctionalCase(lambda: {"offset": torch.tensor([1.5, -2.0, 0.25])}),
    F.rotate_3d: FunctionalCase(
        lambda: {"rotation_matrix": _rotation(*_TILTED).float()},
        refuses=lambda x: _refuses_rotation(x, tilted=True),
    ),
    F.scale_3d: FunctionalCase(lambda: {"factor": 1.3}),
    F.drop_cameras: FunctionalCase(lambda: {"indices": [0, 2]}),
    F.drop_points: FunctionalCase(),
    F.crop_sector_points: FunctionalCase(
        lambda: {"axis": torch.tensor([0.0, 0.0, 1.0]), "center": 0.5, "fov": 2.0}
    ),
    F.filter_close_points: FunctionalCase(lambda: {"radius": 30.0}),
    F.shuffle_points: FunctionalCase(random=True),
    F.sample_points: FunctionalCase(lambda: {"n": 16}, random=True),
    F.jitter_points: FunctionalCase(lambda: {"sigma": 0.05}, random=True),
    F.resample_grid: FunctionalCase(
        lambda: {"affine": torch.eye(4, dtype=torch.float64), "size": [4, 4, 4]}
    ),
    TVF.horizontal_flip: FunctionalCase(),
    TVF.vertical_flip: FunctionalCase(),
    TVF.resize: FunctionalCase(lambda: {"size": [240, 320]}),
    TVF.pad: FunctionalCase(lambda: {"padding": [1, 2, 3, 4]}),
    TVF.crop: FunctionalCase(
        lambda: {"top": 10, "left": 20, "height": 200, "width": 300}
    ),
    TVF.center_crop: FunctionalCase(lambda: {"output_size": [201, 301]}),
    TVF.resized_crop: FunctionalCase(
        lambda: {"top": 10, "left": 20, "height": 200, "width": 300, "size": [100, 150]}
    ),
    TVF.normalize: FunctionalCase(
        lambda: {"mean": [0.5, 0.4, 0.3], "std": [0.2, 0.3, 0.4]},
        refuses=lambda x: None if x.is_floating_point() else TypeError,
    ),
    TVF.to_dtype: FunctionalCase(lambda: {"dtype": torch.float64}, casts=True),
}


def _kernel_params(predicate: Callable[[Callable[..., Any]], bool] = lambda _: True):
    return [
        pytest.param(f, cls, make, id=f"{f.__name__}-{cls.__name__}-{name}")
        for f, cls in REGISTERED
        if f in CASES and predicate(f)
        for name, make in INPUTS.get(cls, {}).items()
    ]


# ---------------------------------------------------------------------------
# Conventions, signatures, dispatch
# ---------------------------------------------------------------------------


def _expect_refusal(call: Callable[[], Any], refusal: type[Exception]) -> None:
    try:
        call()
    except refusal:
        return
    msg = f"expected {refusal.__name__}"
    raise AssertionError(msg)


def check_kernel_conventions(
    functional: Callable[..., Any], inpt: Any, case: FunctionalCase
) -> None:
    """Check the output's type, device, dtype and metadata, and the input.

    Raises:
        AssertionError: If the kernel for ``type(inpt)`` breaks a convention.
    """  # noqa: DOC502
    if (refusal := case.refuses(inpt)) is not None:
        _expect_refusal(lambda: functional(inpt, **case.kwargs()), refusal)
        return
    version, before = inpt._version, inpt.as_subclass(Tensor).clone()
    affine = inpt.affine.clone() if isinstance(inpt, GridMask3D) else None

    out = functional(inpt, **case.kwargs())

    assert type(out) is type(inpt)
    assert inpt._version == version, "the kernel wrote to its input"
    assert torch.equal(inpt.as_subclass(Tensor), before), "the input changed"
    assert out.device == inpt.device
    if not case.casts:
        assert out.dtype == inpt.dtype
    if isinstance(inpt, BoundingBoxes3D):
        assert out.format is inpt.format
    if affine is not None:
        # Grid kernels move the affine, not the cells.
        assert torch.equal(inpt.affine, affine), "the input's affine changed"
        assert out.affine.dtype == affine.dtype
        assert out.affine.device == affine.device


def check_kernel_cuda_matches_cpu(
    functional: Callable[..., Any], make: Callable[[], Any], case: FunctionalCase
) -> None:
    """Check that a deterministic kernel gives the same result on both devices.

    Inputs the functional refuses are not compared.

    Raises:
        AssertionError: If the results differ.
    """  # noqa: DOC502
    with torch.device("cpu"):
        inpt = make()
        if case.refuses(inpt) is not None:
            return
        expected = functional(inpt, **case.kwargs())
    actual = functional(inpt.to("cuda"), **case.kwargs())
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=1e-4)
    if isinstance(expected, GridMask3D):
        torch.testing.assert_close(actual.affine.cpu(), expected.affine)


def check_kernel_signature_matches_functional(
    functional: Callable[..., Any], cls: type
) -> None:
    """Check that a kernel's parameters after the input are its functional's.

    As torchvision's ``check_functional_kernel_signature_match``, with two
    exceptions: ``**kwargs`` on a kernel absorbs image-only parameters such
    as ``interpolation``, and a kernel parameter without a default always
    receives the functional's value.

    Raises:
        AssertionError: If a parameter is missing or differs.
    """  # noqa: DOC502
    registry = _KERNEL_REGISTRY.get(functional) or _TV_KERNEL_REGISTRY[functional]
    kernel = inspect.unwrap(registry[cls])
    functional_params = iter(
        list(inspect.signature(functional).parameters.values())[1:]
    )
    for kp in list(inspect.signature(kernel).parameters.values())[1:]:
        if kp.kind is inspect.Parameter.VAR_KEYWORD:
            continue
        fp = next((p for p in functional_params if p.name == kp.name), None)
        assert fp is not None, f"`{kp.name}` is not a parameter of the functional"
        assert fp.kind == kp.kind, f"`{kp.name}` differs in kind"
        if kp.default is not inspect.Parameter.empty:
            assert fp.default == kp.default, f"`{kp.name}` defaults differ"


def check_functional_rejects_unsupported_type(
    functional: Callable[..., Any], inpt: Any, case: FunctionalCase
) -> None:
    """Check that a functional raises for a type it has no kernel for.

    Raises:
        AssertionError: If no :class:`TypeError` naming the type is raised.
    """
    try:
        functional(inpt, **case.kwargs())
    except TypeError as error:
        message = str(error)
    else:
        msg = f"{functional.__name__} accepted a {type(inpt).__name__}"
        raise AssertionError(msg)
    assert type(inpt).__name__ in message, message


@pytest.mark.parametrize(("functional", "cls", "make"), _kernel_params())
def test_kernel_conventions(
    functional: Callable[..., Any], cls: type, make: Callable[[], Any]
) -> None:
    check_kernel_conventions(functional, make(), CASES[functional])


@pytest.mark.only_device("cuda")
@pytest.mark.parametrize(
    ("functional", "cls", "make"), _kernel_params(lambda f: not CASES[f].random)
)
def test_kernel_cuda_matches_cpu(
    functional: Callable[..., Any], cls: type, make: Callable[[], Any]
) -> None:
    case = CASES[functional]
    with torch.device("cpu"):
        if case.refuses(make()) is not None:
            pytest.skip("refused input")
    check_kernel_cuda_matches_cpu(functional, make, case)


@pytest.mark.only_device("cpu")
@pytest.mark.parametrize(
    ("functional", "cls"),
    [pytest.param(f, c, id=f"{f.__name__}-{c.__name__}") for f, c in REGISTERED],
)
def test_kernel_signature_matches_functional(
    functional: Callable[..., Any], cls: type
) -> None:
    check_kernel_signature_matches_functional(functional, cls)


_UNSUPPORTED = [
    pytest.param(f, cls, id=f"{f.__name__}-{cls.__name__}")
    # torchvision's functionals pass unsupported types through.
    for f in dict.fromkeys(f for f, _ in REGISTERED if f in _KERNEL_REGISTRY)
    for cls in (*VISION3D_TYPES, Tensor)
    if not any(issubclass(cls, k) for k in _KERNEL_REGISTRY[f])
]


@pytest.mark.only_device("cpu")
@pytest.mark.parametrize(("functional", "cls"), _UNSUPPORTED)
def test_functional_rejects_unsupported_types(
    functional: Callable[..., Any], cls: type
) -> None:
    inpt = torch.rand(8, 3) if cls is Tensor else next(iter(INPUTS[cls].values()))()
    check_functional_rejects_unsupported_type(functional, inpt, CASES[functional])


# ---------------------------------------------------------------------------
# Agreement: one functional, one motion of space, every spatial type.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Motion:
    """A call of a geometric functional and the map of space it stands for.

    Attributes:
        functional: The functional.
        kwargs: Its keyword arguments, built inside the test.
        points: The same map on ``[N, 3]`` float64 CPU coordinates. This is
            the reference every kernel is compared with.
        camera_reflection: Diagonal of the reflection the camera frame takes
            along. Image flips mirror the image, so the camera frame flips
            with the source frame; 3D motions leave it alone.
        scale: The map's uniform scale. Camera coordinates scale with it.
        refuses: Returns the exception documented for an unsupported input.
    """

    functional: Callable[..., Any]
    kwargs: Callable[[], dict[str, Any]]
    points: Callable[[Tensor], Tensor]
    camera_reflection: tuple[float, float, float] = (1.0, 1.0, 1.0)
    scale: float = 1.0
    refuses: Callable[[Any], type[Exception] | None] = lambda _: None

    def __call__(self, inpt: Any) -> Any:
        return self.functional(inpt, **self.kwargs())


def _mirror(*diag: float) -> Callable[[Tensor], Tensor]:
    return lambda xyz: xyz * torch.tensor(diag, dtype=torch.float64, device="cpu")


_OFFSET = (1.5, -2.0, 0.25)

MOTIONS: dict[str, Motion] = {
    **{
        f"flip_3d-{axis}": Motion(
            F.flip_3d,
            lambda axis=axis: {"axis": axis},
            _mirror(*(-1.0 if a == axis else 1.0 for a in "xyz")),
        )
        for axis in "xyz"
    },
    "translate_3d": Motion(
        F.translate_3d,
        lambda: {"offset": torch.tensor(_OFFSET)},
        lambda xyz: xyz + torch.tensor(_OFFSET, dtype=torch.float64, device="cpu"),
    ),
    "rotate_3d": Motion(
        F.rotate_3d,
        lambda: {"rotation_matrix": _rotation(*_TILTED).float()},
        lambda xyz: xyz @ _rotation(*_TILTED).cpu().T,
        refuses=lambda x: _refuses_rotation(x, tilted=True),
    ),
    "rotate_3d-z": Motion(
        F.rotate_3d,
        lambda: {"rotation_matrix": _rotation((0.0, 0.0, 1.0), 2.5).float()},
        lambda xyz: xyz @ _rotation((0.0, 0.0, 1.0), 2.5).cpu().T,
        refuses=lambda x: _refuses_rotation(x, tilted=False),
    ),
    "scale_3d": Motion(
        F.scale_3d, lambda: {"factor": 1.3}, lambda xyz: xyz * 1.3, scale=1.3
    ),
    # vision3d's convention: a horizontal image flip mirrors the source
    # frame's Y axis, a vertical one its Z axis.
    "horizontal_flip": Motion(
        TVF.horizontal_flip, dict, _mirror(1.0, -1.0, 1.0), (-1.0, 1.0, 1.0)
    ),
    "vertical_flip": Motion(
        TVF.vertical_flip, dict, _mirror(1.0, 1.0, -1.0), (1.0, -1.0, 1.0)
    ),
}


def _f64(x: Tensor) -> Tensor:
    return x.as_subclass(Tensor).detach().double().cpu()


def _homogeneous(xyz: Tensor) -> Tensor:
    ones = torch.ones(len(xyz), 1, dtype=xyz.dtype, device=xyz.device)
    return torch.cat([xyz, ones], dim=1)


def _check_points(motion: Motion, points: PointCloud3D) -> None:
    """xyz moves by the map, feature columns stay."""
    out = _f64(motion(points))
    expected = motion.points(_f64(points)[:, :3])
    torch.testing.assert_close(out[:, :3], expected, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(out[:, 3:], _f64(points)[:, 3:])


def _check_boxes(motion: Motion, boxes: BoundingBoxes3D) -> None:
    """The moved box is the original box moved, heading included.

    Corners are compared as sets, since a reflection may reorder them. A
    corner set does not change under a 180 degree turn about the box's up
    axis, so the local +x axis (the heading) is compared as well: it follows
    the scene, and under a reflection the other local axes absorb the mirror.
    """
    out = motion(boxes)
    expected = motion.points(_f64(box3d_corners(boxes, boxes.format)).reshape(-1, 3))
    actual = _f64(box3d_corners(out, out.format)).reshape(-1, 3)
    gap = torch.cdist(actual.view(-1, 8, 3), expected.view(-1, 8, 3)).amin(dim=-1)
    assert gap.max() < 1e-3, f"box corners are off by up to {gap.max():.3g}"

    if BoundingBox3DFormat.is_rotated(boxes.format):
        eye = torch.eye(3, dtype=torch.float64, device="cpu")
        linear = motion.points(eye) - motion.points(torch.zeros_like(eye[:1]))
        _, _, rot = extract_box3d_params(_f64(boxes), boxes.format)
        _, _, rot_out = extract_box3d_params(_f64(out), out.format)
        heading = rot[..., 0] @ linear
        heading = heading / heading.norm(dim=-1, keepdim=True)
        cos = (heading * rot_out[..., 0]).sum(-1)
        assert cos.min() > 1 - 1e-4, (
            f"{int((cos < 0).sum())}/{len(cos)} headings reversed"
        )


def _check_extrinsics(motion: Motion, extrinsics: CameraExtrinsics) -> None:
    """A moved point keeps its camera coordinates, up to scale and reflection."""
    out = _f64(motion(extrinsics))
    xyz = torch.randn(32, 3, dtype=torch.float64, device="cpu") * 10
    before = (_homogeneous(xyz) @ _f64(extrinsics).mT)[..., :3]
    after = (_homogeneous(motion.points(xyz)) @ out.mT)[..., :3]
    reflection = torch.tensor(
        motion.camera_reflection, dtype=torch.float64, device="cpu"
    )
    torch.testing.assert_close(
        after, before * reflection * motion.scale, atol=1e-3, rtol=1e-4
    )
    rot = out[..., :3, :3]
    torch.testing.assert_close(
        rot @ rot.mT,
        torch.eye(3, dtype=torch.float64, device="cpu").expand_as(rot),
        atol=1e-4,
        rtol=0,
    )


def _cell_centers(grid: GridMask3D) -> Tensor:
    axes = [torch.arange(s, dtype=torch.float64, device="cpu") for s in grid.shape[1:]]
    index = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    return (_homogeneous(index) @ _f64(grid.affine).T)[:, :3]


def _check_grid(motion: Motion, grid: GridMask3D) -> None:
    """Each output cell sits on a moved input cell and carries its value."""
    out = motion(grid)
    gap = torch.cdist(_cell_centers(out), motion.points(_cell_centers(grid)))
    assert gap.amin(dim=1).max() < 1e-6, "output cells are not on moved cells"
    values_in = grid.as_subclass(Tensor).flatten(1).cpu()
    values_out = out.as_subclass(Tensor).flatten(1).cpu()
    assert torch.equal(values_out, values_in[:, gap.argmin(dim=1)])


AGREEMENT_CHECKS: dict[type, Callable[[Motion, Any], None]] = {
    PointCloud3D: _check_points,
    BoundingBoxes3D: _check_boxes,
    CameraExtrinsics: _check_extrinsics,
    GridMask3D: _check_grid,
}


def _has_kernel(functional: Callable[..., Any], cls: type) -> bool:
    return (functional, cls) in _REGISTERED_SET


_AGREEMENT = [
    pytest.param(name, cls, make, id=f"{name}-{cls.__name__}-{variant}")
    for name, m in MOTIONS.items()
    for cls in AGREEMENT_CHECKS
    if _has_kernel(m.functional, cls)
    for variant, make in INPUTS[cls].items()
]


def check_kernel_agrees_on_the_motion(
    motion: Motion, inpt: Any, check: Callable[[Motion, Any], None]
) -> None:
    """Check that the kernel for ``type(inpt)`` moves it as the motion says.

    Raises:
        AssertionError: If the moved input is not where the motion puts it.
    """  # noqa: DOC502
    if (refusal := motion.refuses(inpt)) is not None:
        _expect_refusal(lambda: motion(inpt), refusal)
        return
    check(motion, inpt)


@pytest.mark.parametrize(("name", "cls", "make"), _AGREEMENT)
def test_kernels_agree_on_the_motion(
    name: str, cls: type, make: Callable[[], Any]
) -> None:
    check_kernel_agrees_on_the_motion(MOTIONS[name], make(), AGREEMENT_CHECKS[cls])


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


@pytest.mark.only_device("cpu")
def test_every_registered_functional_has_a_case() -> None:
    missing = sorted({f.__name__ for f, _ in REGISTERED if f not in CASES})
    assert not missing, f"add a FunctionalCase to CASES for: {missing}"


@pytest.mark.only_device("cpu")
def test_every_registered_type_has_inputs() -> None:
    missing = sorted({c.__name__ for _, c in REGISTERED if c not in INPUTS})
    assert not missing, f"add inputs to INPUTS for: {missing}"


# Functionals with point kernels and other spatial kernels that do not move
# anything, with the reason.
NOT_MOTIONS: dict[Callable[..., Any], str] = {
    TVF.to_dtype: "changes the dtype, not positions",
}


@pytest.mark.only_device("cpu")
def test_every_geometric_functional_has_a_motion() -> None:
    """Kernels that move points and another spatial type must agree."""
    spatial = set(AGREEMENT_CHECKS) - {PointCloud3D}
    geometric = {
        f
        for f, _ in REGISTERED
        if _has_kernel(f, PointCloud3D) and any(_has_kernel(f, c) for c in spatial)
    }
    covered = {m.functional for m in MOTIONS.values()} | set(NOT_MOTIONS)
    missing = sorted(f.__name__ for f in geometric - covered)
    assert not missing, f"add a Motion to MOTIONS for: {missing}"


@pytest.mark.only_device("cpu")
def test_kernels_from_outside_are_not_listed() -> None:
    """The tables above stay complete when another package registers kernels."""
    with kernels_registered_from_outside() as pairs:
        assert registered_kernels("vision3d") == REGISTERED
        assert registered_kernels("common_utils") == pairs
