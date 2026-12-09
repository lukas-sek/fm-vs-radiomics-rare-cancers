from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

MIL_DIR = Path(__file__).resolve().parents[1] / "experiments" / "COMET" / "MIL"
sys.path.insert(0, str(MIL_DIR))

import MIL_classification as mil  # noqa: E402
import preprocess as mil_preprocess  # noqa: E402


def test_compute_bag_size_is_median() -> None:
    assert mil_preprocess.compute_bag_size([2, 4, 10, 100]) == 7
    assert mil_preprocess.compute_bag_size([5, 5, 5]) == 5


def test_select_bag_window_pads_short_scan() -> None:
    window = mil_preprocess.select_bag_window(n_slices=4, z_min=1, z_max=2, bag_size=8)
    assert (window.start, window.end) == (0, 3)
    assert window.pad_before + window.n_content + window.pad_after == 8
    assert window.pad_before == 2
    assert window.pad_after == 2
    assert not window.truncated_lesion


def test_select_bag_window_trims_top_when_lesion_at_bottom() -> None:
    # Lesion near the end: excess should come off the top.
    window = mil_preprocess.select_bag_window(n_slices=20, z_min=14, z_max=18, bag_size=10)
    assert window.n_content == 10
    assert window.start <= 14
    assert window.end >= 18
    assert window.pad_before == window.pad_after == 0
    assert not window.truncated_lesion
    # Prefer removing more from the far (top) side.
    assert window.start >= 8


def test_select_bag_window_trims_bottom_when_lesion_at_top() -> None:
    window = mil_preprocess.select_bag_window(n_slices=20, z_min=1, z_max=5, bag_size=10)
    assert window.n_content == 10
    assert window.start <= 1
    assert window.end >= 5
    assert window.end <= 11
    assert not window.truncated_lesion


def test_select_bag_window_truncates_oversized_lesion() -> None:
    window = mil_preprocess.select_bag_window(n_slices=30, z_min=5, z_max=25, bag_size=8)
    assert window.n_content == 8
    assert window.truncated_lesion
    assert 5 <= window.start <= window.end <= 25


def test_pack_bag_tokens_mask() -> None:
    tokens = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    packed, mask = mil_preprocess.pack_bag_tokens(tokens, pad_before=1, pad_after=2)
    assert packed.shape == (6, 2)
    assert mask.tolist() == [False, True, True, True, False, False]
    assert torch.equal(packed[1:4], tokens)
    assert torch.count_nonzero(packed[0]) == 0


def test_crop_and_downsample_helpers() -> None:
    image = torch.randn(1, 64, 80, 10)
    label = torch.zeros(64, 80, 10, dtype=torch.long)
    label[20:40, 30:50, 3:7] = 1
    cropped_i, cropped_l = mil_preprocess.crop_volume_z(image, label, 2, 8)
    assert cropped_i.shape[-1] == 7
    assert cropped_l.shape[-1] == 7
    start, end = mil_preprocess.expand_z_window(3, 6, n_slices=10, margin=2)
    assert (start, end) == (1, 8)
    down_i, down_l = mil_preprocess.downsample_volume_xy(image, label, max_edge_len=40)
    assert max(down_i.shape[1], down_i.shape[2]) <= 40
    assert down_i.shape[-1] == 10
    assert down_l.shape[-1] == 10


def test_gated_attention_weights_sum_to_one_with_mask() -> None:
    model = mil.GatedAttentionPooling(in_dim=4, hidden_dim=6, attn_dim=3)
    tokens = torch.randn(2, 5, 4)
    mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, False, True, True, False],
        ]
    )
    logits, attention = model(tokens, mask=mask, return_attention=True)
    assert logits.shape == (2,)
    assert attention.shape == (2, 5)
    assert torch.allclose(attention.sum(dim=1), torch.ones(2), atol=1e-5)
    assert torch.all(attention[~mask] == 0)


def test_default_mil_head_is_parameter_light() -> None:
    model = mil.GatedAttentionPooling(in_dim=512)  # hidden_dim=None, attn_dim=32
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # V/U: 2*(512*32+32) + w(32+1) + clf(512+1) = 33,378
    assert n_params == 33_378
    assert isinstance(model.embed, torch.nn.Identity)
    assert isinstance(model.classifier, torch.nn.Linear)


def test_post_pool_mlp_head_param_count() -> None:
    model = mil.GatedAttentionPooling(
        in_dim=512, hidden_dim=None, attn_dim=64, head_dim=256
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # attn: 2*(512*64+64)+65 = 65,729; head: 512*256+256 + 256+1 = 131,585
    assert n_params == 197_314
    assert isinstance(model.classifier, torch.nn.Sequential)
    assert model.head_dim == 256


def test_channel_statistics_uses_valid_tokens_only() -> None:
    tokens_a = torch.zeros(3, 2)
    tokens_a[0] = torch.tensor([1.0, 3.0])
    tokens_a[1] = torch.tensor([5.0, 7.0])
    mask_a = torch.tensor([True, True, False])
    tokens_b = torch.zeros(3, 2)
    tokens_b[0] = torch.tensor([9.0, 11.0])
    mask_b = torch.tensor([True, False, False])
    groups = [([(tokens_a, mask_a), (tokens_b, mask_b)], 1.0, "P0")]
    mean, std = mil.channel_statistics(groups)
    valid = np.array([[1.0, 3.0], [5.0, 7.0], [9.0, 11.0]], dtype=np.float64)
    np.testing.assert_allclose(mean, valid.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(std, np.maximum(valid.std(axis=0), 1e-6), rtol=1e-4)
