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

from MLP_nn_classification import (  # noqa: E402
    FEATURE_DIMS,
    MLP,
    CachedCropDataset,
    aggregate_patient_predictions,
    binary_classification_metrics,
    build_settings,
    default_config_path,
    get_feature_cols,
    group_cached_crops,
    hidden_dim_for,
    lesion_keys,
    load_worc_splits,
    metric_summary,
    output_prefix,
    patient_balanced_weights,
    validate_feature_frames,
)


def feature_frame(rows: int = 2, feature_dim: int = FEATURE_DIMS["CNN"]) -> pd.DataFrame:
    values = {
        f"feature_{index}": np.full(rows, index, dtype=np.float32)
        for index in reversed(range(feature_dim))
    }
    return pd.DataFrame(
        {
            "patient_id": [f"patient-{index}" for index in range(rows)],
            "augmentation_id": np.zeros(rows, dtype=int),
            **values,
        }
    )


def test_get_feature_cols_returns_numeric_order() -> None:
    columns = get_feature_cols(feature_frame())

    assert columns[0] == "feature_0"
    assert columns[-1] == "feature_319"
    assert len(columns) == FEATURE_DIMS["CNN"]


def test_get_feature_cols_rejects_incomplete_embedding() -> None:
    frame = feature_frame().drop(columns="feature_17")

    with pytest.raises(ValueError, match="Expected exactly"):
        get_feature_cols(frame)


def test_validate_feature_frames_rejects_augmented_original_file() -> None:
    original = feature_frame()
    original.loc[0, "augmentation_id"] = 1

    with pytest.raises(ValueError, match="augmentation_id == 0"):
        validate_feature_frames(original, feature_frame())


def test_patient_balanced_weights_equalize_total_patient_weight() -> None:
    patients = np.array(["a", "a", "a", "b"])

    weights = patient_balanced_weights(patients)

    assert weights[patients == "a"].sum() == pytest.approx(
        weights[patients == "b"].sum()
    )
    assert weights.mean() == pytest.approx(1.0)


def test_aggregate_patient_predictions_averages_lesions() -> None:
    result = aggregate_patient_predictions(
        patient_ids=np.array(["a", "a", "b"]),
        labels=np.array([1, 1, 0]),
        probabilities=np.array([0.6, 0.8, 0.2]),
    )

    assert result.to_dict("records") == [
        {"patient_id": "a", "label": 1, "probability": pytest.approx(0.7)},
        {"patient_id": "b", "label": 0, "probability": pytest.approx(0.2)},
    ]


def test_load_worc_splits_normalizes_ids_and_rejects_overlap(
    tmp_path: Path,
) -> None:
    valid_path = tmp_path / "valid.csv"
    pd.DataFrame(
        {"0_train": [1.0, 2.0], "0_test": [3.0, np.nan]}
    ).to_csv(valid_path, index=False)

    folds = load_worc_splits(valid_path)

    assert folds == [({"1", "2"}, {"3"})]

    overlap_path = tmp_path / "overlap.csv"
    pd.DataFrame({"0_train": ["a"], "0_test": ["a"]}).to_csv(
        overlap_path, index=False
    )
    with pytest.raises(ValueError, match="overlap"):
        load_worc_splits(overlap_path)


def test_mlp_has_requested_architecture() -> None:
    model = MLP(in_features=FEATURE_DIMS["CNN"])

    assert model.fc.fc.in_features == 320
    assert model.fc.fc.out_features == 1
    assert model(torch.zeros(2, 320)).shape == (2,)


def test_mlp_accepts_vit_feature_dim() -> None:
    model = MLP(in_features=FEATURE_DIMS["ViT"])

    assert model.fc.fc.in_features == 1056
    assert model(torch.zeros(2, 1056)).shape == (2,)


@pytest.mark.parametrize(
    ("hidden_layer", "expected_hidden"), [("full", 1056), ("half", 528)]
)
def test_mlp_with_one_hidden_layer(
    hidden_layer: str, expected_hidden: int
) -> None:
    hidden_dim = hidden_dim_for(FEATURE_DIMS["ViT"], hidden_layer)
    model = MLP(in_features=FEATURE_DIMS["ViT"], hidden_dim=hidden_dim)

    assert hidden_dim == expected_hidden
    assert model.hidden[0].in_features == 1056
    assert model.hidden[0].out_features == expected_hidden
    assert model.fc.fc.in_features == expected_hidden
    assert model(torch.zeros(2, 1056)).shape == (2,)


@pytest.mark.parametrize(
    ("hidden_layer", "expected_hidden"), [("full", 320), ("half", 160)]
)
def test_mlp_with_two_hidden_layers(
    hidden_layer: str, expected_hidden: int
) -> None:
    model = MLP(
        in_features=FEATURE_DIMS["CNN"],
        hidden_dim=hidden_dim_for(FEATURE_DIMS["CNN"], hidden_layer),
        num_hidden_layers=2,
    )
    linears = [m for m in model.hidden if isinstance(m, torch.nn.Linear)]

    assert [(m.in_features, m.out_features) for m in linears] == [
        (320, expected_hidden),
        (expected_hidden, expected_hidden),
    ]
    assert model.fc.fc.in_features == expected_hidden
    assert model(torch.zeros(2, 320)).shape == (2,)


def test_hidden_dim_for_none_keeps_linear_head() -> None:
    assert hidden_dim_for(320, "none") is None
    with pytest.raises(ValueError):
        hidden_dim_for(320, "double")


def _settings_args(
    tmp_path: Path, *, dataset: str, backbone: str
) -> argparse.Namespace:
    config = tmp_path / "config.yaml"
    config.write_text(
        "training:\n  epochs: 5\n  batch_size: 4\n  lr: 0.001\n",
        encoding="utf-8",
    )
    return argparse.Namespace(
        dataset=dataset,
        backbone=backbone,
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


def test_default_config_path_depends_on_backbone() -> None:
    assert default_config_path("CNN").name == "mlp_CNN.yaml"
    assert default_config_path("ViT").name == "mlp_ViT.yaml"


def test_build_settings_derives_cnn_paths(tmp_path: Path) -> None:
    settings = build_settings(
        _settings_args(tmp_path, dataset="GIST", backbone="CNN")
    )

    assert settings["backbone"] == "CNN"
    assert settings["feature_dim"] == 320
    assert settings["config"].name == "config.yaml"
    assert settings["orig_features"].name == "GIST_nncnn_features.csv"
    assert settings["aug_features"].name == "GIST_nncnn_augmented_features.csv"
    assert settings["splits"].name == "crossvalidationsplits_GIST.csv"
    assert settings["pinfo"].name == "pinfo_GIST.csv"
    assert settings["epochs"] == 5
    assert settings["max_splits"] is None


def test_build_settings_derives_vit_paths(tmp_path: Path) -> None:
    settings = build_settings(
        _settings_args(tmp_path, dataset="Melanoma", backbone="ViT")
    )

    assert settings["backbone"] == "ViT"
    assert settings["feature_dim"] == 1056
    assert settings["config"].name == "config.yaml"
    assert settings["orig_features"].name == "Melanoma_nnvit_features.csv"
    assert (
        settings["aug_features"].name
        == "Melanoma_nnvit_augmented_features.csv"
    )


def test_build_settings_uses_backbone_default_config_when_unset(
    tmp_path: Path,
) -> None:
    args = _settings_args(tmp_path, dataset="Liver", backbone="ViT")
    args.config = None

    settings = build_settings(args)

    assert settings["config"].name == "mlp_ViT.yaml"


def test_output_prefix_includes_optional_tag(tmp_path: Path) -> None:
    args = _settings_args(tmp_path, dataset="Liver", backbone="ViT")
    assert output_prefix(build_settings(args)) == "Liver_nnvit_mlp"

    args.output_tag = "b29"
    assert output_prefix(build_settings(args)) == "Liver_nnvit_b29_mlp"


def _crop_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "case_id": ["a-l0", "a-l0", "a-l0", "b-l1", "b-l1"],
            "patient_id": ["a", "a", "a", "b", "b"],
            "lesion_id": ["l0", "l0", "l0", "l1", "l1"],
            "label": [1, 1, 1, 0, 0],
            "feature_0": [0.0, 1.0, 2.0, 10.0, 11.0],
            "feature_1": [0.0, 0.0, 0.0, 1.0, 1.0],
        }
    )


def test_lesion_keys_prefer_case_id() -> None:
    keys = lesion_keys(_crop_frame())

    assert list(keys) == ["a-l0", "a-l0", "a-l0", "b-l1", "b-l1"]


def test_group_cached_crops_one_entry_per_lesion() -> None:
    frame = _crop_frame()
    features = frame[["feature_0", "feature_1"]].to_numpy(dtype=np.float32)

    groups = group_cached_crops(features, frame)

    assert len(groups) == 2
    first_crops, first_label, first_patient = groups[0]
    second_crops, second_label, second_patient = groups[1]
    assert first_crops.shape == (3, 2)
    assert second_crops.shape == (2, 2)
    assert first_label == 1.0
    assert first_patient == "a"
    assert second_label == 0.0
    assert second_patient == "b"
    np.testing.assert_allclose(first_crops[:, 0], [0.0, 1.0, 2.0])


def test_group_cached_crops_falls_back_to_patient_and_lesion_id() -> None:
    frame = _crop_frame().drop(columns="case_id")
    features = frame[["feature_0", "feature_1"]].to_numpy(dtype=np.float32)

    groups = group_cached_crops(features, frame)

    assert len(groups) == 2
    assert groups[0][0].shape[0] == 3
    assert groups[1][0].shape[0] == 2


def test_group_cached_crops_falls_back_to_patient_id() -> None:
    frame = _crop_frame().drop(columns=["case_id", "lesion_id"])
    features = frame[["feature_0", "feature_1"]].to_numpy(dtype=np.float32)

    groups = group_cached_crops(features, frame)

    assert [patient for _, _, patient in groups] == ["a", "b"]
    assert groups[0][0].shape[0] == 3


def test_cached_crop_dataset_samples_from_lesion_pool() -> None:
    frame = _crop_frame()
    features = frame[["feature_0", "feature_1"]].to_numpy(dtype=np.float32)
    groups = group_cached_crops(features, frame)
    dataset = CachedCropDataset(groups, generator=torch.Generator().manual_seed(0))

    assert len(dataset) == 2
    allowed = {0.0, 1.0, 2.0}
    sampled = {float(dataset[0][0][0].item()) for _ in range(40)}

    assert sampled <= allowed
    assert len(sampled) > 1
    other = dataset[1][0]
    assert float(other[0].item()) in {10.0, 11.0}


def test_binary_classification_metrics_perfect_scores() -> None:
    metrics = binary_classification_metrics(
        y_true=np.array([0, 0, 1, 1]),
        y_score=np.array([0.1, 0.2, 0.8, 0.9]),
    )

    assert metrics["auc"] == pytest.approx(1.0)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["bca"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["npv"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["sensitivity"] == pytest.approx(1.0)
    assert metrics["specificity"] == pytest.approx(1.0)


def test_metric_summary_includes_worc_95_percent_intervals() -> None:
    per_split = pd.DataFrame(
        {
            "auc": [0.5, 0.7, 0.9],
            "accuracy": [0.4, 0.6, 0.8],
            "bca": [0.4, 0.6, 0.8],
            "f1": [0.4, 0.6, 0.8],
            "npv": [0.4, 0.6, 0.8],
            "precision": [0.4, 0.6, 0.8],
            "sensitivity": [0.4, 0.6, 0.8],
            "specificity": [0.4, 0.6, 0.8],
            "ap": [0.5, 0.6, 0.7],
        }
    )

    summary = metric_summary(per_split)

    assert list(summary["metric"]) == [
        "AUC",
        "Accuracy",
        "BCA",
        "F1-score",
        "NPV",
        "Precision",
        "Sensitivity",
        "Specificity",
        "AP",
    ]
    auc_row = summary.loc[summary["metric"] == "AUC"].iloc[0]
    assert auc_row["mean"] == pytest.approx(0.7)
    assert auc_row["ci_95_lower"] == pytest.approx(0.51)
    assert auc_row["ci_95_upper"] == pytest.approx(0.89)
