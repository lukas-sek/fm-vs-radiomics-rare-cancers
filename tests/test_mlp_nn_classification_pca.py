from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

EXPERIMENT_DIR = (
    Path(__file__).resolve().parents[1] / "experiments" / "nnFoundation"
)
sys.path.insert(0, str(EXPERIMENT_DIR))

from MLP_nn_classification import FEATURE_DIMS  # noqa: E402
from MLP_nn_classification_PCA import (  # noqa: E402
    MLP,
    aggregate_patient_predictions,
    build_settings,
    eligible_pca_components,
    fit_pca_projection,
    patient_mean_features,
    transform_features,
    validate_feature_frames,
)


def feature_frame(
    rows: int = 3, feature_dim: int = FEATURE_DIMS["CNN"]
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": [f"patient-{index}" for index in range(rows)],
            "augmentation_id": np.zeros(rows, dtype=int),
            **{
                f"feature_{index}": np.full(
                    rows, index, dtype=np.float32
                )
                for index in range(feature_dim)
            },
        }
    )


def test_patient_mean_features_gives_each_patient_one_row() -> None:
    features = np.array(
        [[0.0, 2.0], [2.0, 4.0], [10.0, 20.0]],
        dtype=np.float32,
    )
    patients = np.array(["a", "a", "b"])

    means = patient_mean_features(features, patients)

    np.testing.assert_allclose(means, [[1.0, 3.0], [10.0, 20.0]])


def test_fit_pca_projection_uses_patient_means() -> None:
    features = np.array(
        [[0.0, 0.0], [2.0, 2.0], [10.0, 10.0]],
        dtype=np.float32,
    )
    patients = np.array(["a", "a", "b"])

    scaler, pca, explained_variance = fit_pca_projection(
        features,
        patients,
        n_components=1,
    )
    transformed = transform_features(features, scaler, pca)

    np.testing.assert_allclose(scaler.mean_, [5.5, 5.5])
    assert transformed.shape == (3, 1)
    assert explained_variance == pytest.approx(1.0)


def test_eligible_pca_components_respects_patient_count() -> None:
    assert eligible_pca_components(21, feature_dim=320) == [5, 10, 20]

    with pytest.raises(ValueError, match="No PCA candidate"):
        eligible_pca_components(5, feature_dim=320)


def test_reduced_mlp_has_requested_architecture() -> None:
    model = MLP(20)

    assert model.fc.fc.in_features == 20
    assert model.fc.fc.out_features == 1
    assert model(torch.zeros(2, 20)).shape == (2,)


def test_build_settings_derives_dataset_paths(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "training:\n  epochs: 5\n  batch_size: 4\n  lr: 0.001\n",
        encoding="utf-8",
    )
    args = argparse.Namespace(
        dataset="CRLM",
        backbone="CNN",
        config=config,
        orig_features=None,
        aug_features=None,
        splits=None,
        pinfo=None,
        output_dir=None,
        epochs=None,
        batch_size=None,
        lr=None,
        seed=None,
        device="cpu",
        max_splits=None,
    )

    settings = build_settings(args)

    assert settings["backbone"] == "CNN"
    assert settings["feature_dim"] == 320
    assert settings["orig_features"].name == "CRLM_nncnn_features.csv"
    assert settings["aug_features"].name == "CRLM_nncnn_augmented_features.csv"
    assert settings["splits"].name == "crossvalidationsplits_CRLM.csv"
    assert settings["pinfo"].name == "pinfo_CRLM.csv"
    assert settings["epochs"] == 5
    assert settings["max_splits"] is None


def test_feature_validation_and_patient_aggregation() -> None:
    original = feature_frame()
    augmented = feature_frame()

    columns = validate_feature_frames(original, augmented)
    predictions = aggregate_patient_predictions(
        patient_ids=np.array(["a", "a", "b"]),
        labels=np.array([1, 1, 0]),
        probabilities=np.array([0.4, 0.8, 0.1]),
    )

    assert len(columns) == FEATURE_DIMS["CNN"]
    assert predictions.to_dict("records") == [
        {
            "patient_id": "a",
            "label": 1,
            "probability": pytest.approx(0.6),
        },
        {
            "patient_id": "b",
            "label": 0,
            "probability": pytest.approx(0.1),
        },
    ]
