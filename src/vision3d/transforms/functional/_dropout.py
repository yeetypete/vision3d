"""Kernels for camera dropout."""

from collections.abc import Sequence

import torch
from torch import Tensor

from vision3d.tensors import CameraImages

from ._registry import _get_kernel, register_kernel


def drop_cameras(inpt: Tensor, *, indices: Sequence[int]) -> Tensor:
    """Zero-fill the images of the cameras at ``indices``.

    Dispatcher entry point. Type-specific kernels are registered below.

    Args:
        inpt: Input tensor.
        indices: Indices of the cameras to drop, e.g. a list or tuple of
            ints. May be empty.

    Returns:
        Tensor with the dropped cameras zero-filled.

    Raises:
        TypeError: If ``inpt`` is not an instance of
            :class:`~vision3d.tensors.CameraImages`.
    """  # noqa: DOC502
    kernel = _get_kernel(drop_cameras, type(inpt))
    return kernel(inpt, indices=indices)


def drop_cameras_camera_images(images: Tensor, *, indices: Sequence[int]) -> Tensor:
    """Zero-fill the images of the cameras at ``indices``.

    Shapes are unchanged, so dropped samples still collate with others.

    Args:
        images: Multi-camera images ``[N, C, H, W]``.
        indices: Indices of the cameras to drop, e.g. a list or tuple of
            ints. May be empty.

    Returns:
        Images ``[N, C, H, W]`` with the selected cameras set to zero.
    """
    out = images.clone()
    # Index with a tensor: a tuple would be read as a multi-dim index.
    idx = torch.as_tensor(indices, dtype=torch.long, device=images.device)
    out[idx] = 0
    return out


@register_kernel(drop_cameras, CameraImages)
def _drop_cameras_kernel(images: Tensor, *, indices: Sequence[int]) -> Tensor:
    return drop_cameras_camera_images(images, indices=indices)
