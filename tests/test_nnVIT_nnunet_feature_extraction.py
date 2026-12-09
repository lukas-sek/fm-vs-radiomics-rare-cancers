from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

EXPERIMENT_DIR = (
    Path(__file__).resolve().parents[1] / "experiments" / "nnFoundation"
)
sys.path.insert(0, str(EXPERIMENT_DIR))

from nnVIT_nnunet_feature_extraction import (  # noqa: E402
    TokenCacheWriter,
    block_output_csv,
    build_default_nnunet_augmentation,
    component_centers,
    crop_or_pad,
    default_output_csv,
    extract_block_embeddings,
    extract_embedding,
    pool_token_grid,
    resolve_blocks,
    variant_seed,
)


def test_crop_or_pad_extracts_centered_patch() -> None:
    data = np.arange(5**3, dtype=np.float32).reshape(1, 5, 5, 5)

    patch = crop_or_pad(data, center=(2, 2, 2), patch_size=(3, 3, 3))

    np.testing.assert_array_equal(patch, data[:, 1:4, 1:4, 1:4])


def test_crop_or_pad_zero_pads_at_image_boundary() -> None:
    data = np.ones((1, 2, 2, 2), dtype=np.float32)

    patch = crop_or_pad(data, center=(0, 0, 0), patch_size=(3, 3, 3))

    assert patch.shape == (1, 3, 3, 3)
    assert int(patch.sum()) == 8
    np.testing.assert_array_equal(patch[:, 1:, 1:, 1:], data)


def test_crop_or_pad_supports_segmentation_padding() -> None:
    segmentation = np.ones((1, 2, 2, 2), dtype=np.int16)

    patch = crop_or_pad(
        segmentation,
        center=(0, 0, 0),
        patch_size=(3, 3, 3),
        padding_value=-1,
        dtype=np.int16,
    )

    assert patch.dtype == np.int16
    assert int(np.count_nonzero(patch == -1)) == 19


def test_component_centers_keeps_labels_and_separate_components() -> None:
    segmentation = np.zeros((1, 7, 7, 7), dtype=np.int16)
    segmentation[0, 1:3, 1:3, 1:3] = 1
    segmentation[0, 5, 5, 5] = 1
    segmentation[0, 3:5, 3:5, 3:5] = 2

    components = list(component_centers(segmentation))

    assert components == [
        (1, 1, (2, 2, 2), 8),
        (1, 2, (5, 5, 5), 1),
        (2, 1, (4, 4, 4), 8),
    ]


def test_component_centers_filters_small_components() -> None:
    segmentation = np.zeros((5, 5, 5), dtype=np.int16)
    segmentation[0, 0, 0] = 1
    segmentation[3:, 3:, 3:] = 1

    components = list(component_centers(segmentation, min_component_voxels=2))

    assert components == [(1, 2, (4, 4, 4), 8)]


def test_variant_seed_is_stable_and_variant_specific() -> None:
    first = variant_seed(42, "case", 1, 1, 1)

    assert first == variant_seed(42, "case", 1, 1, 1)
    assert first != variant_seed(42, "case", 1, 1, 2)


def test_default_output_csv_uses_dataset_cohort_name() -> None:
    output = default_output_csv("Dataset501_Melanoma")

    assert output.name == "Melanoma_nnvit_features.csv"
    assert output.parent.name == "nnFoundation"
    assert (
        default_output_csv("Dataset901_WORC_Melanoma").name
        == "Melanoma_nnvit_features.csv"
    )
    assert (
        default_output_csv("Dataset901_WORC_Melanoma", num_augmentations=3).name
        == "Melanoma_nnvit_augmented_features.csv"
    )


def test_default_augmentation_uses_imported_nnunet_geometry_method() -> None:
    calls: list[str] = []

    class FakeTrainer:
        @staticmethod
        def configure_rotation_dummyDA_mirroring_and_inital_patch_size(context):
            calls.append("geometry")
            assert context.configuration_manager.patch_size == [192, 192, 192]
            context.inference_allowed_mirroring_axes = (0, 1, 2)
            return (-0.5, 0.5), False, (220, 220, 220), (0, 1, 2)

        @staticmethod
        def get_training_transforms(**kwargs):
            calls.append("transforms")
            return kwargs

    configuration = SimpleNamespace(
        patch_size=[192, 192, 192],
        use_mask_for_norm=[False],
    )
    labels = SimpleNamespace(
        foreground_labels=(1,),
        foreground_regions=None,
        has_regions=False,
        ignore_label=None,
    )

    transform, initial_size = build_default_nnunet_augmentation(
        configuration,
        labels,
        {"PretrainedTrainer": FakeTrainer},
    )

    assert calls == ["geometry", "transforms"]
    assert initial_size == (220, 220, 220)
    assert transform["rotation_for_DA"] == (-0.5, 0.5)


def test_extract_embedding_mean_pools_stub_primus_tokens() -> None:
    class StubStem(torch.nn.Module):
        def forward(self, volume: torch.Tensor) -> torch.Tensor:
            batch = volume.shape[0]
            return torch.arange(batch * 4 * 2 * 2 * 2, dtype=torch.float32).reshape(
                batch, 4, 2, 2, 2
            )

    class StubEva(torch.nn.Module):
        def forward(self, tokens: torch.Tensor):
            return tokens, None

    model = SimpleNamespace(
        down_projection=StubStem(),
        eva=StubEva(),
        input_shape=(3, 3, 3),
        embed_dim=4,
    )
    patch = np.zeros((1, 3, 3, 3), dtype=np.float32)

    embedding = extract_embedding(
        model, patch, device=torch.device("cpu"), use_amp=False
    )

    assert embedding.shape == (4,)
    expected = (
        torch.arange(4 * 2 * 2 * 2, dtype=torch.float32)
        .reshape(4, 2, 2, 2)
        .flatten(1)
        .transpose(0, 1)
        .mean(dim=0)
        .numpy()
    )
    np.testing.assert_allclose(embedding, expected)


class _StubStem(torch.nn.Module):
    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        batch = volume.shape[0]
        return torch.arange(batch * 4 * 2 * 2 * 2, dtype=torch.float32).reshape(
            batch, 4, 2, 2, 2
        )


class _AddConstant(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.value


class _Double(torch.nn.Module):
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens * 2


class _StubBlockEva(torch.nn.Module):
    """Three blocks adding 1, 2, 3; final norm doubles (like Eva.forward)."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(_AddConstant(i + 1.0) for i in range(3))
        self.norm = _Double()

    def forward(self, tokens: torch.Tensor):
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens), None


def _stub_block_model() -> SimpleNamespace:
    return SimpleNamespace(
        down_projection=_StubStem(),
        eva=_StubBlockEva(),
        input_shape=(3, 3, 3),
        embed_dim=4,
    )


def _stub_token_mean() -> np.ndarray:
    return (
        torch.arange(4 * 2 * 2 * 2, dtype=torch.float32)
        .reshape(4, 8)
        .transpose(0, 1)
        .mean(dim=0)
        .numpy()
    )


def test_extract_block_embeddings_hooks_blocks_and_applies_norm() -> None:
    model = _stub_block_model()
    patch = np.zeros((1, 3, 3, 3), dtype=np.float32)

    pooled, tokens = extract_block_embeddings(
        model,
        patch,
        device=torch.device("cpu"),
        use_amp=False,
        blocks=[0, 1, 2],
    )

    assert tokens is None
    assert sorted(pooled) == [0, 1, 2]
    base = _stub_token_mean()
    np.testing.assert_allclose(pooled[0], 2 * (base + 1))
    np.testing.assert_allclose(pooled[1], 2 * (base + 3))
    np.testing.assert_allclose(pooled[2], 2 * (base + 6))
    np.testing.assert_allclose(
        pooled[2],
        extract_embedding(model, patch, device=torch.device("cpu"), use_amp=False),
    )
    assert all(not block._forward_hooks for block in model.eva.blocks)


def test_extract_block_embeddings_returns_pooled_token_grid() -> None:
    model = _stub_block_model()
    patch = np.zeros((1, 3, 3, 3), dtype=np.float32)

    pooled, tokens = extract_block_embeddings(
        model,
        patch,
        device=torch.device("cpu"),
        use_amp=False,
        blocks=[2],
        token_block=1,
        token_pool=2,
    )

    assert list(pooled) == [2]
    assert tokens is not None
    assert tokens.shape == (1, 4)
    assert tokens.dtype == np.float16
    np.testing.assert_allclose(
        tokens[0].astype(np.float32), 2 * (_stub_token_mean() + 3), rtol=1e-3
    )


def test_pool_token_grid_follows_flattened_spatial_order() -> None:
    volume = torch.arange(4 * 2 * 2, dtype=torch.float32).reshape(1, 1, 4, 2, 2)
    tokens = volume.flatten(2).transpose(1, 2)

    unpooled = pool_token_grid(tokens, (4, 2, 2), pool=1)
    pooled = pool_token_grid(tokens, (4, 2, 2), pool=2)

    np.testing.assert_array_equal(unpooled[:, 0], tokens[0, :, 0].numpy())
    assert pooled.shape == (2, 1)
    np.testing.assert_allclose(
        pooled[:, 0],
        [volume[0, 0, :2].mean().item(), volume[0, 0, 2:].mean().item()],
    )
    with pytest.raises(ValueError):
        pool_token_grid(tokens, (4, 2, 2), pool=3)


def test_token_cache_writer_produces_loadable_npy(tmp_path: Path) -> None:
    writer = TokenCacheWriter(tmp_path / "cache" / "tokens_b39.npy")
    rows = [np.full((5, 4), value, dtype=np.float32) for value in range(3)]
    indices = [writer.append(row) for row in rows]
    writer.close()

    loaded = np.load(writer.path, mmap_mode="r")

    assert indices == [0, 1, 2]
    assert loaded.shape == (3, 5, 4)
    assert loaded.dtype == np.float16
    np.testing.assert_array_equal(np.asarray(loaded), np.stack(rows).astype(np.float16))


def test_resolve_blocks_defaults_to_last_and_validates_range() -> None:
    model = _stub_block_model()

    assert resolve_blocks(model, None) == [2]
    assert resolve_blocks(model, [2, 0, 0]) == [0, 2]
    with pytest.raises(ValueError):
        resolve_blocks(model, [3])


def test_block_output_csv_inserts_block_tag() -> None:
    assert (
        block_output_csv(Path("Liver_nnvit_features.csv"), 29).name
        == "Liver_nnvit_b29_features.csv"
    )
    assert (
        block_output_csv(Path("Liver_nnvit_augmented_features.csv"), 29).name
        == "Liver_nnvit_b29_augmented_features.csv"
    )
    assert block_output_csv(Path("custom.csv"), 19).name == "custom_b19.csv"
