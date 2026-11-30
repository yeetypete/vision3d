"""Conversions between rotation matrices, unit quaternions, and Euler angles."""

import torch
from torch import Tensor

_GIMBAL_LOCK_EPS = 1e-7


def _quaternion_to_rotation_matrix(rotation_wxyz: Tensor) -> Tensor:
    """Convert one or more quaternions ``(w, x, y, z)`` to rotation matrices.

    Args:
        rotation_wxyz: Quaternions ``[..., 4]``, scalar first.

    Returns:
        Rotation matrices ``[..., 3, 3]``.
    """
    w, x, y, z = rotation_wxyz.unbind(-1)
    s = 2 / (rotation_wxyz * rotation_wxyz).sum(-1)
    return torch.stack(
        [
            1 - s * (y * y + z * z),
            s * (x * y - w * z),
            s * (x * z + w * y),
            s * (x * y + w * z),
            1 - s * (x * x + z * z),
            s * (y * z - w * x),
            s * (x * z - w * y),
            s * (y * z + w * x),
            1 - s * (x * x + y * y),
        ],
        dim=-1,
    ).unflatten(-1, (3, 3))


def _rotation_matrix_to_quaternion(rotation_matrix: Tensor) -> Tensor:
    """Convert one or more rotation matrices to unit quaternions ``(w, x, y, z)``.

    Row ``i`` of the ``4x4`` candidate matrix is ``4 * q_i * q``. Picking the
    row with the largest diagonal ``4 * q_i**2`` avoids dividing by a value
    near zero.

    Args:
        rotation_matrix: Rotation matrices ``[..., 3, 3]``.

    Returns:
        Quaternions ``[..., 4]``, scalar first, with an arbitrary sign.
    """
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = rotation_matrix.flatten(-2).unbind(-1)
    candidates = torch.stack(
        [
            1 + m00 + m11 + m22,
            m21 - m12,
            m02 - m20,
            m10 - m01,
            m21 - m12,
            1 + m00 - m11 - m22,
            m01 + m10,
            m02 + m20,
            m02 - m20,
            m01 + m10,
            1 - m00 + m11 - m22,
            m12 + m21,
            m10 - m01,
            m02 + m20,
            m12 + m21,
            1 - m00 - m11 + m22,
        ],
        dim=-1,
    ).unflatten(-1, (4, 4))
    best = candidates.diagonal(dim1=-2, dim2=-1).argmax(-1)
    q = torch.take_along_dim(candidates, best[..., None, None], dim=-2).squeeze(-2)
    return q / q.norm(dim=-1, keepdim=True)


def _rotation_matrix_to_euler(rotation_matrix: Tensor) -> Tensor:
    """Convert one or more rotation matrices to intrinsic Tait-Bryan ZY'X'' angles.

    Follows the :class:`~vision3d.tensors.BoundingBox3DFormat` convention
    ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.

    Args:
        rotation_matrix: Rotation matrices ``[..., 3, 3]``.

    Returns:
        Angles ``[..., 3]`` as ``(yaw, pitch, roll)`` in radians.
    """
    m00, m01, _, m10, m11, _, m20, m21, m22 = rotation_matrix.flatten(-2).unbind(-1)
    cos_pitch = torch.hypot(m00, m10)
    pitch = torch.atan2(-m20, cos_pitch)
    # Set roll to zero at pitch = ±pi/2, where yaw and roll rotate about the same axis.
    locked = cos_pitch < _GIMBAL_LOCK_EPS
    yaw = torch.where(locked, torch.atan2(-m01, m11), torch.atan2(m10, m00))
    roll = torch.where(locked, torch.zeros_like(m21), torch.atan2(m21, m22))
    return torch.stack([yaw, pitch, roll], dim=-1)
