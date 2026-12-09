from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

EXPERIMENT_DIR = (
    Path(__file__).resolve().parents[1] / "experiments" / "nnFoundation"
)
sys.path.insert(0, str(EXPERIMENT_DIR))

from nnCNN_feature_extraction import (  # noqa: E402
    build_default_nnunet_augmentation,
    component_centers,
    crop_or_pad,
    default_output_csv,
    unwrap_encoder_outputs,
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


def test_unwrap_encoder_outputs_selects_deepest_feature_map() -> None:
    shallow = torch.zeros((1, 32, 8, 8, 8))
    deep = torch.ones((1, 320, 3, 3, 3))

    assert unwrap_encoder_outputs([shallow, deep]) is deep


def test_variant_seed_is_stable_and_variant_specific() -> None:
    first = variant_seed(42, "case", 1, 1, 1)

    assert first == variant_seed(42, "case", 1, 1, 1)
    assert first != variant_seed(42, "case", 1, 1, 2)


def test_default_output_csv_uses_dataset_cohort_name() -> None:
    output = default_output_csv("Dataset501_Melanoma")

    assert output.name == "Melanoma_nncnn_features.csv"
    assert output.parent.name == "nnFoundation"
    assert (
        default_output_csv("Dataset901_WORC_Melanoma").name
        == "Melanoma_nncnn_features.csv"
    )
    assert (
        default_output_csv("Dataset901_WORC_Melanoma", num_augmentations=3).name
        == "Melanoma_nncnn_augmented_features.csv"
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
