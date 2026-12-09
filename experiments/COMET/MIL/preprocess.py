"""Whole-scan bag sizing for COMET MIL: median depth, lesion-aware trim, zero-pad.

Bag size is the median axial depth over the dataset's full scans. Each bag is a
contiguous window of that length that covers the lesion when possible; excess
non-lesion slices are dropped from the end(s) farthest from the lesion, and
short scans are zero-padded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
import torch


@dataclass(frozen=True)
class BagWindow:
    """Inclusive slice window into a scan plus zero-token pad counts."""

    start: int
    end: int
    pad_before: int
    pad_after: int
    truncated_lesion: bool = False

    @property
    def n_content(self) -> int:
        return self.end - self.start + 1

    @property
    def bag_size(self) -> int:
        return self.pad_before + self.n_content + self.pad_after


def image_depth(image_path) -> int:
    """Axial slice count (SimpleITK Z = size[2]) without loading voxel data."""
    image = sitk.ReadImage(str(image_path))
    if image.GetDimension() != 3:
        raise ValueError(f"Expected a 3D image, got {image.GetDimension()}D: {image_path}")
    return int(image.GetSize()[2])


def compute_bag_size(depths: list[int] | np.ndarray) -> int:
    """Median whole-scan depth, rounded to the nearest integer (minimum 1)."""
    values = np.asarray(list(depths), dtype=np.int64)
    if values.size < 1:
        raise ValueError("compute_bag_size requires at least one depth")
    if (values < 1).any():
        raise ValueError(f"All depths must be >= 1, got min={int(values.min())}")
    return max(1, int(round(float(np.median(values)))))


def lesion_z_extent(label: torch.Tensor) -> tuple[int, int]:
    """Inclusive ``(z_min, z_max)`` of foreground voxels along the last axis."""
    if label.ndim != 3:
        raise ValueError(f"Expected label (X, Y, Z), got shape {tuple(label.shape)}")
    foreground = label.nonzero()
    if foreground.numel() == 0:
        raise ValueError("The mask contains no lesion voxels")
    z = foreground[:, 2]
    return int(z.min()), int(z.max())


def select_bag_window(
    n_slices: int,
    z_min: int,
    z_max: int,
    bag_size: int,
) -> BagWindow:
    """Choose a contiguous bag window covering the lesion when possible.

    * If ``n_slices <= bag_size``: keep every slice and center zero-pads.
    * If the scan is longer and the lesion fits: drop slices from the end(s)
      farthest from the lesion until length equals ``bag_size``.
    * If the lesion itself is longer than ``bag_size``: center-crop on the
      lesion (``truncated_lesion=True``).
    """
    if bag_size < 1:
        raise ValueError(f"bag_size must be >= 1, got {bag_size}")
    if n_slices < 1:
        raise ValueError(f"n_slices must be >= 1, got {n_slices}")
    if z_min < 0 or z_max >= n_slices or z_max < z_min:
        raise ValueError(
            f"Invalid lesion extent [{z_min}, {z_max}] for n_slices={n_slices}"
        )

    lesion_span = z_max - z_min + 1

    if n_slices <= bag_size:
        pad_total = bag_size - n_slices
        pad_before = pad_total // 2
        pad_after = pad_total - pad_before
        return BagWindow(0, n_slices - 1, pad_before, pad_after, truncated_lesion=False)

    if lesion_span > bag_size:
        center = 0.5 * (z_min + z_max)
        start = int(round(center - 0.5 * (bag_size - 1)))
        start = max(0, min(start, n_slices - bag_size))
        end = start + bag_size - 1
        return BagWindow(start, end, 0, 0, truncated_lesion=True)

    start, end = 0, n_slices - 1
    while (end - start + 1) > bag_size:
        can_top = start < z_min
        can_bot = end > z_max
        if can_top and can_bot:
            if (z_min - start) >= (end - z_max):
                start += 1
            else:
                end -= 1
        elif can_top:
            start += 1
        elif can_bot:
            end -= 1
        else:
            # Lesion already fills the remaining span; should not happen when
            # lesion_span <= bag_size, but keep a safe center crop.
            center = 0.5 * (z_min + z_max)
            start = int(round(center - 0.5 * (bag_size - 1)))
            start = max(0, min(start, n_slices - bag_size))
            end = start + bag_size - 1
            return BagWindow(start, end, 0, 0, truncated_lesion=True)
    return BagWindow(start, end, 0, 0, truncated_lesion=False)


def pack_bag_tokens(
    tokens: torch.Tensor,
    pad_before: int,
    pad_after: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad ``(S, D)`` tokens to ``(bag_size, D)`` with a boolean validity mask."""
    if tokens.ndim != 2:
        raise ValueError(f"Expected tokens (S, D), got shape {tuple(tokens.shape)}")
    if pad_before < 0 or pad_after < 0:
        raise ValueError("pad_before and pad_after must be non-negative")
    content = int(tokens.shape[0])
    bag_size = pad_before + content + pad_after
    packed = tokens.new_zeros((bag_size, tokens.shape[1]))
    mask = torch.zeros(bag_size, dtype=torch.bool)
    packed[pad_before : pad_before + content] = tokens
    mask[pad_before : pad_before + content] = True
    return packed, mask


def crop_volume_z(
    image: torch.Tensor,
    label: torch.Tensor,
    start: int,
    end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop ``(C, X, Y, Z)`` / ``(X, Y, Z)`` to inclusive Z ``[start, end]``."""
    if image.ndim != 4:
        raise ValueError(f"Expected image (C, X, Y, Z), got {tuple(image.shape)}")
    if label.ndim != 3:
        raise ValueError(f"Expected label (X, Y, Z), got {tuple(label.shape)}")
    if start < 0 or end < start or end >= label.shape[-1]:
        raise ValueError(
            f"Invalid Z crop [{start}, {end}] for depth {label.shape[-1]}"
        )
    return (
        image[:, :, :, start : end + 1].contiguous(),
        label[:, :, start : end + 1].contiguous(),
    )


def expand_z_window(
    start: int,
    end: int,
    n_slices: int,
    margin: int = 2,
) -> tuple[int, int]:
    """Expand an inclusive Z window by ``margin`` slices on each side (clamped)."""
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    return max(0, start - margin), min(n_slices - 1, end + margin)


def downsample_volume_xy(
    image: torch.Tensor,
    label: torch.Tensor,
    max_edge_len: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Downsample in-plane (X, Y) so ``max(X, Y) <= max_edge_len``; Z unchanged.

    Speeds up 3D volume augs on large WORC matrices (often 512-640 in-plane)
    before slice extraction / UnifySizes.
    """
    import torch.nn.functional as F

    if max_edge_len < 1:
        raise ValueError(f"max_edge_len must be >= 1, got {max_edge_len}")
    if image.ndim != 4:
        raise ValueError(f"Expected image (C, X, Y, Z), got {tuple(image.shape)}")
    if label.ndim != 3:
        raise ValueError(f"Expected label (X, Y, Z), got {tuple(label.shape)}")
    _, x, y, z = image.shape
    edge = max(x, y)
    if edge <= max_edge_len:
        return image, label
    scale = max_edge_len / float(edge)
    new_x = max(1, int(round(x * scale)))
    new_y = max(1, int(round(y * scale)))
    # F.interpolate expects (N, C, D, H, W) or (N, C, H, W). Use per-slice 2D.
    image_nczxy = image.permute(0, 3, 1, 2).unsqueeze(0).float()  # (1, C, Z, X, Y)
    # treat as (1, C*Z, X, Y) for 2D interpolate
    c = image.shape[0]
    flat = image_nczxy.reshape(1, c * z, x, y)
    flat = F.interpolate(flat, size=(new_x, new_y), mode="bilinear", align_corners=False)
    image_out = flat.reshape(1, c, z, new_x, new_y).squeeze(0).permute(0, 2, 3, 1).contiguous()
    label_flat = label.permute(2, 0, 1).unsqueeze(1).float()  # (Z, 1, X, Y)
    label_flat = F.interpolate(label_flat, size=(new_x, new_y), mode="nearest")
    label_out = label_flat.squeeze(1).permute(1, 2, 0).contiguous().long()
    return image_out, label_out


def window_rgb_stack(
    processor,
    processed: dict,
    start: int,
    end: int,
    max_edge_len: int = 512,
    divisable_by: int = 32,
) -> torch.Tensor:
    """Full in-plane RGB stack ``(S, 3, H, W)`` for slices ``[start, end]`` inclusive."""
    from mmm.transforms import UnifySizes

    if end < start:
        raise ValueError(f"Invalid window [{start}, {end}]")
    slices = processor.extract_slices(processed)
    if start < 0 or end >= len(slices):
        raise ValueError(
            f"Window [{start}, {end}] out of range for {len(slices)} slices"
        )
    images = torch.stack(
        [processor.repeat_channels(slices[index]["image"]) for index in range(start, end + 1)]
    ).float()
    resized = UnifySizes(divisable_by=divisable_by, max_edge_len=max_edge_len)(
        [{"image": img} for img in images]
    )
    images = torch.stack([torch.as_tensor(case["image"]) for case in resized]).float()
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected (S, 3, H, W), got {tuple(images.shape)}")
    return images.contiguous()
