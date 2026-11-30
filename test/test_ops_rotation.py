"""Tests for the rotation conversions in :mod:`vision3d.ops`."""

import math

import pytest
import torch
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pyquaternion import Quaternion

from vision3d.ops._points_in_boxes_3d import _build_rotation_matrix
from vision3d.ops._rotation import (
    _quaternion_to_rotation_matrix,
    _rotation_matrix_to_euler,
    _rotation_matrix_to_quaternion,
)


@settings(deadline=None)
@given(
    components=st.lists(
        st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=4,
    )
)
def test_conversions_match_pyquaternion(components: list[float]) -> None:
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


_ANGLE = st.floats(
    min_value=-math.pi, max_value=math.pi, exclude_min=True, exclude_max=True
)
_PITCH = st.floats(min_value=-math.pi / 2 + 0.1, max_value=math.pi / 2 - 0.1)


@settings(deadline=None)
@given(yaw=_ANGLE, pitch=_PITCH, roll=_ANGLE)
def test_rotation_matrix_to_euler_roundtrip(
    yaw: float, pitch: float, roll: float
) -> None:
    angles = torch.tensor([yaw, pitch, roll], dtype=torch.float64)
    rotation = _build_rotation_matrix(*angles[:, None]).squeeze(0)
    torch.testing.assert_close(_rotation_matrix_to_euler(rotation), angles)


@pytest.mark.parametrize("pitch", [math.pi / 2, -math.pi / 2])
def test_rotation_matrix_to_euler_gimbal_lock(pitch: float) -> None:
    angles = torch.tensor([[0.7, pitch, 0.3]], dtype=torch.float64)
    rotation = _build_rotation_matrix(*angles.T)
    recovered = _rotation_matrix_to_euler(rotation)
    assert recovered[0, 2] == 0
    torch.testing.assert_close(_build_rotation_matrix(*recovered.T), rotation)
