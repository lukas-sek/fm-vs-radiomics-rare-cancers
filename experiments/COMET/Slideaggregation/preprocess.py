"""Prepare three interior lesion slices for COMET Slideaggregation variants.

Expects a processed volume with **full in-plane FOV** (no lesion bbox crop).
Finds the lesion Z extent, excludes the first and last foreground slices, and
uniformly samples 3 interior indices. The legacy RGB-stack method encodes each
slice separately; the channel-image method stacks the slices for one pass.
"""

from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("MMM_LICENSE_ACCEPTED", "i accept")
os.environ.setdefault("LOGFIRE_IGNORE_NO_CONFIG", "1")

import numpy as np
import torch
from mmm.transforms import UnifySizes
from mmm.volume3d import Tomo3DProcessor

NUM_SLICES = 3


def lesion_z_extent(label: torch.Tensor) -> tuple[int, int]:
    """Inclusive ``(z_min, z_max)`` of foreground voxels along the last axis."""
    if label.ndim != 3:
        raise ValueError(f"Expected label (X, Y, Z), got shape {tuple(label.shape)}")
    foreground = label.nonzero()
    if foreground.numel() == 0:
        raise ValueError("The mask contains no lesion voxels")
    z = foreground[:, 2]
    return int(z.min()), int(z.max())


def select_interior_slice_indices(z_min: int, z_max: int, n: int = NUM_SLICES) -> list[int]:
    """Uniformly sample ``n`` slice indices between ``z_min`` and ``z_max`` (exclusive ends).

    When the lesion is too thin for an exclusive interior, fall back to linspace
    over the inclusive span (duplicates allowed).
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if z_max < z_min:
        raise ValueError(f"Invalid Z extent: z_min={z_min}, z_max={z_max}")
    depth = z_max - z_min + 1
    if depth < 3:
        indices = np.linspace(z_min, z_max, n)
    else:
        interior = list(range(z_min + 1, z_max))
        if len(interior) == 1:
            indices = np.full(n, interior[0], dtype=float)
        else:
            indices = np.linspace(interior[0], interior[-1], n)
    return [int(round(v)) for v in indices.tolist()]


def _selected_slices(
    processor: Tomo3DProcessor,
    processed: dict[str, Any],
) -> tuple[list[dict[str, torch.Tensor]], list[int]]:
    if "label" not in processed:
        raise ValueError("Three-slice preprocessing requires a segmentation mask")
    slices = processor.extract_slices(processed)
    if not slices:
        raise ValueError("Processed patch has no slices")
    lesion_indices = [i for i, s in enumerate(slices) if bool(s["label"].any())]
    if not lesion_indices:
        raise ValueError("The mask contains no lesion voxels")
    z_min, z_max = lesion_indices[0], lesion_indices[-1]
    slice_indices = select_interior_slice_indices(z_min, z_max, n=NUM_SLICES)
    for index in slice_indices:
        if index < 0 or index >= len(slices):
            raise ValueError(f"Selected slice index {index} out of range for {len(slices)} slices")
    return slices, slice_indices


def three_slice_rgb_stack(
    processor: Tomo3DProcessor,
    processed: dict[str, Any],
    max_edge_len: int = 512,
    divisable_by: int = 32,
) -> tuple[torch.Tensor, list[int]]:
    """Three interior lesion slices as separate RGB images: ``(3, 3, H, W)``."""
    slices, slice_indices = _selected_slices(processor, processed)
    images = torch.stack(
        [processor.repeat_channels(slices[index]["image"]) for index in slice_indices]
    ).float()
    resized = UnifySizes(divisable_by=divisable_by, max_edge_len=max_edge_len)(
        [{"image": img} for img in images]
    )
    images = torch.stack([torch.as_tensor(case["image"]) for case in resized]).float()
    if images.ndim != 4 or images.shape[:2] != (NUM_SLICES, 3):
        raise ValueError(f"Expected ({NUM_SLICES}, 3, H, W), got {tuple(images.shape)}")
    return images.contiguous(), slice_indices


def three_slice_channel_image(
    processor: Tomo3DProcessor,
    processed: dict[str, Any],
    max_edge_len: int = 512,
    divisable_by: int = 32,
) -> tuple[torch.Tensor, list[int]]:
    """Three interior lesion slices as channels in a ``(1, 3, H, W)`` image.

    Slice indices are chosen from the processed label (after augs), then each
    grayscale slice contributes one channel. Spatial resizing is shared so
    the three slices stay aligned and match the COMET Swin backbone contract.
    """
    slices, slice_indices = _selected_slices(processor, processed)
    channels = [processor.repeat_channels(slices[index]["image"])[0] for index in slice_indices]
    image = torch.stack(channels).float()
    resized = UnifySizes(divisable_by=divisable_by, max_edge_len=max_edge_len)(
        [{"image": image}]
    )
    image = torch.as_tensor(resized[0]["image"]).float().unsqueeze(0)
    if image.ndim != 4 or image.shape[:2] != (1, NUM_SLICES):
        raise ValueError(f"Expected (1, {NUM_SLICES}, H, W), got {tuple(image.shape)}")
    return image.contiguous(), slice_indices
