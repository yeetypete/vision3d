"""Quaternion operations and conversions to rotation matrices and Euler angles.

Quaternions are Hamilton quaternions stored scalar first as ``(w, x, y, z)``.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

# Treat pitch within this many radians of ±pi/2 as gimbal locked.
_GIMBAL_LOCK_EPS = 1e-7


def _wrap_angle(angle: Tensor) -> Tensor:
    """Wrap angles in radians to ``(-pi, pi]``.

    Args:
        angle: Angles of any shape.

    Returns:
        Wrapped angles with the same shape.
    """
    # Pass in-range angles through.
    in_range = (angle > -math.pi) & (angle <= math.pi)
    wrapped = math.pi - torch.remainder(math.pi - angle, 2 * math.pi)
    # Rounding can return -pi.
    wrapped = torch.where(wrapped <= -math.pi, wrapped + 2 * math.pi, wrapped)
    return torch.where(in_range, angle, wrapped)


def _quaternion_multiply(p: Tensor, q: Tensor) -> Tensor:
    """Compute the Hamilton product ``p * q`` of quaternions ``(w, x, y, z)``.

    For unit quaternions, the product is the rotation that applies ``q``
    first and then ``p``, matching the matrix product ``R(p) @ R(q)``.

    Args:
        p: Quaternions ``[..., 4]``.
        q: Quaternions ``[..., 4]``, broadcastable with ``p``.

    Returns:
        Quaternions ``[..., 4]``.
    """
    pw, px, py, pz = p.unbind(-1)
    qw, qx, qy, qz = q.unbind(-1)
    return torch.stack(
        [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ],
        dim=-1,
    )


def _quaternion_canonical(q: Tensor) -> Tensor:
    """Pick the unique sign of quaternions ``(w, x, y, z)``.

    ``q`` and ``-q`` encode the same rotation. The canonical quaternion has a
    positive first nonzero component in ``(w, x, y, z)`` order.

    Args:
        q: Quaternions ``[..., 4]``.

    Returns:
        Quaternions ``[..., 4]`` representing the same rotations as ``q``.
    """
    w, x, y, z = q.unbind(-1)
    flip = (w < 0) | (
        (w == 0) & ((x < 0) | ((x == 0) & ((y < 0) | ((y == 0) & (z < 0)))))
    )
    return torch.where(flip[..., None], -q, q)


def _euler_to_quaternion(angles: Tensor) -> Tensor:
    """Convert intrinsic Tait-Bryan ZY'X'' angles to quaternions ``(w, x, y, z)``.

    Follows the :class:`~vision3d.tensors.BoundingBox3DFormat` convention
    ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.

    Args:
        angles: Angles ``[..., 3]`` as ``(yaw, pitch, roll)`` in radians.

    Returns:
        Unit quaternions ``[..., 4]``.
    """
    cy, cp, cr = torch.cos(angles / 2).unbind(-1)
    sy, sp, sr = torch.sin(angles / 2).unbind(-1)
    return torch.stack(
        [
            cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr,
        ],
        dim=-1,
    )


def _zero_quaternion_to_identity(q: Tensor) -> Tensor:
    """Replace all-zero quaternions with the identity ``(1, 0, 0, 0)``.

    Zero padding has no defined rotation. Mapping it to the identity matches
    zero Euler angles and keeps any conversions free of NaN.

    Args:
        q: Quaternions ``[..., 4]``.

    Returns:
        Quaternions ``[..., 4]`` with all-zero rows set to the identity.
    """
    is_zero = (q == 0).all(-1, keepdim=True)
    return torch.where(is_zero, q.new_tensor([1.0, 0.0, 0.0, 0.0]), q)


def _quaternion_to_euler(q: Tensor) -> Tensor:
    """Convert quaternions ``(w, x, y, z)`` to intrinsic Tait-Bryan ZY'X'' angles.

    Uses the direct quaternion method of `Bernardes and Viollet (2022)
    <https://doi.org/10.1371/journal.pone.0276302>`_, which stays accurate near
    gimbal lock.

    Args:
        q: Quaternions ``[..., 4]``. They need not be unit length.

    Returns:
        Angles ``[..., 3]`` as ``(yaw, pitch, roll)`` in radians, with yaw and
        roll in ``(-pi, pi]`` and pitch in ``[-pi/2, pi/2]``.
    """
    w, x, y, z = _zero_quaternion_to_identity(q).unbind(-1)
    # Permute quaternion elements as in the paper. Theta is pitch + pi/2.
    a = w - y
    b = x + z
    c = y + w
    d = z - x
    theta = 2 * torch.atan2(torch.hypot(c, d), torch.hypot(a, b))
    half_sum = torch.atan2(b, a)
    half_diff = torch.atan2(d, c)

    # theta near 0 or pi is gimbal lock.
    locked_neg = theta <= _GIMBAL_LOCK_EPS
    locked_pos = theta >= math.pi - _GIMBAL_LOCK_EPS
    yaw = torch.where(
        locked_neg,
        2 * half_sum,
        torch.where(locked_pos, 2 * half_diff, half_sum + half_diff),
    )
    roll = torch.where(
        locked_neg | locked_pos, torch.zeros_like(theta), half_sum - half_diff
    )
    angles = torch.stack([yaw, theta - math.pi / 2, roll], dim=-1)
    return _wrap_angle(angles)


def _quaternion_to_rotation_matrix(rotation_wxyz: Tensor) -> Tensor:
    """Convert one or more quaternions ``(w, x, y, z)`` to rotation matrices.

    Args:
        rotation_wxyz: Quaternions ``[..., 4]``, scalar first.

    Returns:
        Rotation matrices ``[..., 3, 3]``.
    """
    q = _zero_quaternion_to_identity(rotation_wxyz)
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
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
