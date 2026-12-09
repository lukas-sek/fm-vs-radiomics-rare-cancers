from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXPERIMENT_DIR = (
    Path(__file__).resolve().parents[1] / "experiments" / "nnFoundation"
)
sys.path.insert(0, str(EXPERIMENT_DIR))

from Linear_classifier_nn import (  # noqa: E402
    REPO_ROOT,
    build_settings,
    default_feature_paths,
    feature_stem,
    get_feature_cols,
    patient_balanced_weights,
    select_folds,
)
from Linear_classifier_PCA_nn import patient_mean_features  # noqa: E402


def test_feature_stem_maps_backbone() -> None:
    assert feature_stem("CNN") == "nncnn"
    assert feature_stem("ViT") == "nnvit"


def test_default_feature_paths_for_cnn_and_vit() -> None:
    cnn_orig, cnn_aug = default_feature_paths("Melanoma", "CNN")
    vit_orig, vit_aug = default_feature_paths("Liver", "ViT")

    assert cnn_orig.name == "Melanoma_nncnn_features.csv"
    assert cnn_aug.name == "Melanoma_nncnn_augmented_features.csv"
    assert vit_orig.name == "Liver_nnvit_features.csv"
    assert vit_aug.name == "Liver_nnvit_augmented_features.csv"
    assert cnn_orig.parent == REPO_ROOT / "Results" / "nnFoundation"


def test_build_settings_resolves_dataset_and_backbone() -> None:
    args = argparse.Namespace(
        dataset="CRLM",
        backbone="ViT",
        orig_features=None,
        aug_features=None,
        splits=None,
        pinfo=None,
        output_dir=None,
        trials=10,
        n_jobs=1,
        max_splits=5,
    )

    settings = build_settings(args)

    assert settings["orig_features"].name == "CRLM_nnvit_features.csv"
    assert settings["aug_features"].name == "CRLM_nnvit_augmented_features.csv"
    assert settings["splits"].name == "crossvalidationsplits_CRLM.csv"
    assert settings["pinfo"].name == "pinfo_CRLM.csv"
    assert settings["output_dir"] == REPO_ROOT / "Results" / "nnFoundation"
    assert settings["max_splits"] == 5


def test_select_folds_limits_to_first_n() -> None:
    folds = [({f"tr{i}"}, {f"te{i}"}) for i in range(10)]

    assert len(select_folds(folds, None)) == 10
    assert len(select_folds(folds, 3)) == 3
    assert select_folds(folds, 3)[0][0] == {"tr0"}


def test_get_feature_cols_orders_feature_columns() -> None:
    frame = pd.DataFrame(
        {
            "patient_id": ["a"],
            "feature_2": [0.2],
            "feature_0": [0.0],
            "feature_1": [0.1],
            "augmentation_id": [0],
        }
    )

    assert get_feature_cols(frame) == ["feature_0", "feature_1", "feature_2"]


def test_patient_balanced_weights_equalize_total_patient_weight() -> None:
    patients = np.array(["a", "a", "a", "b"])

    weights = patient_balanced_weights(patients)

    assert weights[patients == "a"].sum() == pytest.approx(
        weights[patients == "b"].sum()
    )
    assert weights.mean() == pytest.approx(1.0)


def test_patient_mean_features_averages_rows_per_patient() -> None:
    x = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0]], dtype=np.float64)
    groups = np.array(["a", "a", "b"])

    means = patient_mean_features(x, groups)

    np.testing.assert_allclose(means[0], [2.0, 3.0])
    np.testing.assert_allclose(means[1], [10.0, 20.0])
