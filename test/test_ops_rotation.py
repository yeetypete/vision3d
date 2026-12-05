"""Tests for the quaternion operations and conversions in :mod:`vision3d.ops`."""

import math

import pytest
import torch
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pyquaternion import Quaternion
from torch import Tensor

from vision3d.ops._points_in_boxes_3d import _build_rotation_matrix
from vision3d.ops._rotation import (
    _GIMBAL_LOCK_EPS,
    _euler_to_quaternion,
    _quaternion_canonical,
    _quaternion_multiply,
    _quaternion_to_euler,
    _quaternion_to_rotation_matrix,
    _rotation_matrix_to_quaternion,
    _wrap_angle,
)

_unit_floats = st.floats(
    min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False
)
_quaternion_components = st.lists(_unit_floats, min_size=4, max_size=4)
_angle = st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False)
# Stay clear of gimbal lock, where yaw and roll are not unique.
_pitch = st.floats(min_value=-1.5, max_value=1.5, allow_nan=False)


def _unit_quaternion(components: list[float]) -> Tensor:
    q = torch.tensor(components, dtype=torch.float64)
    # A near-zero vector has no well-defined rotation.
    assume(float(q.norm()) > 1e-6)
    return q / q.norm()


class TestRotationMatrixConversions:
    @settings(deadline=None)
    @given(components=_quaternion_components)
    def test_matches_pyquaternion(self, components: list[float]) -> None:
        raw = torch.tensor(components, dtype=torch.float64)
        # A near-zero vector has no well-defined rotation.
        assume(float(raw.norm()) > 1e-6)
        q = raw / raw.norm()
        ref = torch.as_tensor(Quaternion(q.tolist()).rotation_matrix)

        # Non-unit quaternions are normalized.
        torch.testing.assert_close(_quaternion_to_rotation_matrix(raw), ref)

        # q and -q are the same rotation.
        back = _rotation_matrix_to_quaternion(ref)
        torch.testing.assert_close(back * torch.sign(back @ q), q)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
    def test_zero_quaternion_is_identity(self, dtype: torch.dtype) -> None:
        # Zero padding must not produce NaN.
        q = torch.zeros(2, 4, dtype=dtype)
        torch.testing.assert_close(
            _quaternion_to_rotation_matrix(q), torch.eye(3, dtype=dtype).expand(2, 3, 3)
        )


class TestQuaternionMultiply:
    @settings(deadline=None)
    @given(p=_quaternion_components, q=_quaternion_components)
    def test_matches_pyquaternion(self, p: list[float], q: list[float]) -> None:
        p_t, q_t = _unit_quaternion(p), _unit_quaternion(q)
        ref = (Quaternion(p_t.tolist()) * Quaternion(q_t.tolist())).elements
        torch.testing.assert_close(_quaternion_multiply(p_t, q_t), torch.as_tensor(ref))

    @settings(deadline=None)
    @given(p=_quaternion_components, q=_quaternion_components)
    def test_composes_rotation_matrices(self, p: list[float], q: list[float]) -> None:
        p_t, q_t = _unit_quaternion(p), _unit_quaternion(q)
        torch.testing.assert_close(
            _quaternion_to_rotation_matrix(_quaternion_multiply(p_t, q_t)),
            _quaternion_to_rotation_matrix(p_t) @ _quaternion_to_rotation_matrix(q_t),
        )


class TestQuaternionCanonical:
    @settings(deadline=None)
    @given(components=_quaternion_components)
    def test_is_sign_invariant(self, components: list[float]) -> None:
        q = _unit_quaternion(components)
        canonical = _quaternion_canonical(q)
        torch.testing.assert_close(canonical, _quaternion_canonical(-q))
        torch.testing.assert_close(canonical.abs(), q.abs())

    @pytest.mark.parametrize(
        ("q", "expected"),
        [
            ((-1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
            # w == 0 is a rotation by pi, so x, then y, then z set the sign.
            ((0.0, -1.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0)),
            ((0.0, 0.0, -0.6, 0.8), (0.0, 0.0, 0.6, -0.8)),
            ((0.0, 0.0, 0.0, -1.0), (0.0, 0.0, 0.0, 1.0)),
        ],
    )
    def test_first_nonzero_is_positive(
        self, q: tuple[float, ...], expected: tuple[float, ...]
    ) -> None:
        torch.testing.assert_close(
            _quaternion_canonical(torch.tensor(q)), torch.tensor(expected)
        )


class TestEulerToQuaternion:
    @settings(deadline=None)
    @given(yaw=_angle, pitch=_angle, roll=_angle)
    def test_matches_box_convention(
        self, yaw: float, pitch: float, roll: float
    ) -> None:
        angles = torch.tensor([[yaw, pitch, roll]], dtype=torch.float64)
        torch.testing.assert_close(
            _quaternion_to_rotation_matrix(_euler_to_quaternion(angles)),
            _build_rotation_matrix(*angles.T),
        )


class TestWrapAngle:
    @pytest.mark.parametrize("angle", [math.pi, -math.pi])
    def test_pi_endpoints(self, angle: float) -> None:
        actual = _wrap_angle(torch.tensor(angle, dtype=torch.float64))
        torch.testing.assert_close(actual, torch.tensor(math.pi, dtype=torch.float64))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_in_range_unchanged(self, dtype: torch.dtype) -> None:
        angle = torch.tensor([-3.0, -0.3, 1e-8, 0.3, 2.0, math.pi], dtype=dtype)
        assert torch.equal(_wrap_angle(angle), angle)

    def test_just_above_pi(self) -> None:
        # Taking a naive remainder rounds this down to -pi.
        pi = torch.tensor(math.pi, dtype=torch.float64)
        assert -math.pi < _wrap_angle(torch.nextafter(pi, pi + 1)) <= math.pi

    @settings(deadline=None)
    @given(angle=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False))
    def test_range_and_equivalence(self, angle: float) -> None:
        angle_t = torch.tensor(angle, dtype=torch.float64)
        wrapped = _wrap_angle(angle_t)
        assert -math.pi < wrapped <= math.pi
        torch.testing.assert_close(torch.cos(wrapped), torch.cos(angle_t))
        torch.testing.assert_close(torch.sin(wrapped), torch.sin(angle_t))


class TestQuaternionToEuler:
    @settings(deadline=None)
    @given(yaw=_angle, pitch=_pitch, roll=_angle)
    def test_roundtrip(self, yaw: float, pitch: float, roll: float) -> None:
        angles = torch.tensor([yaw, pitch, roll], dtype=torch.float64)
        recovered = _quaternion_to_euler(_euler_to_quaternion(angles))
        # Wrap the difference since -pi and pi are the same angle.
        diff = _wrap_angle(recovered - angles)
        torch.testing.assert_close(diff, torch.zeros_like(diff))

    @settings(deadline=None)
    @given(components=_quaternion_components)
    def test_preserves_rotation(self, components: list[float]) -> None:
        q = _unit_quaternion(components)
        angles = _quaternion_to_euler(q)
        assert bool(((angles > -math.pi) & (angles <= math.pi)).all())
        assert abs(float(angles[1])) <= math.pi / 2
        # Gimbal lock has its own tests.
        assume(abs(float(angles[1])) < math.pi / 2 - _GIMBAL_LOCK_EPS)
        torch.testing.assert_close(
            _build_rotation_matrix(*angles[:, None]).squeeze(0),
            _quaternion_to_rotation_matrix(q),
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    # Just inside and just outside the gimbal lock threshold.
    @pytest.mark.parametrize("offset", [_GIMBAL_LOCK_EPS / 10, _GIMBAL_LOCK_EPS * 10])
    @pytest.mark.parametrize("pitch", [math.pi / 2, -math.pi / 2])
    def test_near_gimbal_lock(
        self, pitch: float, offset: float, dtype: torch.dtype
    ) -> None:
        pitch -= math.copysign(offset, pitch)
        angles = torch.tensor([[0.7, pitch, 0.3]], dtype=dtype)
        recovered = _quaternion_to_euler(_euler_to_quaternion(angles))
        torch.testing.assert_close(
            _build_rotation_matrix(*recovered.T), _build_rotation_matrix(*angles.T)
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("pitch", [math.pi / 2, -math.pi / 2])
    def test_gimbal_lock_zeroes_roll(self, pitch: float, dtype: torch.dtype) -> None:
        yaw, roll = 0.7, 0.3
        angles = torch.tensor([yaw, pitch, roll], dtype=dtype)
        recovered = _quaternion_to_euler(_euler_to_quaternion(angles))
        # Only yaw - roll is defined at +pi/2 and yaw + roll at -pi/2.
        expected_yaw = yaw - math.copysign(roll, pitch)
        torch.testing.assert_close(
            recovered, torch.tensor([expected_yaw, pitch, 0.0], dtype=dtype)
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_zero_quaternion_is_identity(self, dtype: torch.dtype) -> None:
        q = torch.zeros(2, 4, dtype=dtype)
        torch.testing.assert_close(
            _quaternion_to_euler(q), torch.zeros(2, 3, dtype=dtype)
        )
