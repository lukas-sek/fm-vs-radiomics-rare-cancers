from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

EXPERIMENT_DIR = (
    Path(__file__).resolve().parents[1] / "experiments" / "nnFoundation"
)
sys.path.insert(0, str(EXPERIMENT_DIR))

from MLP_nn_hyperparam_sweep import (  # noqa: E402
    apply_trial_params,
    build_inner_evaluations,
    write_training_config,
)


def test_apply_trial_params_overrides_training_keys() -> None:
    settings = {
        "lr": 0.001,
        "weight_decay": 0.01,
        "dropout": 0.0,
        "batch_size": 32,
        "epochs": 40,
        "dataset": "Melanoma",
    }

    updated = apply_trial_params(
        settings,
        {"lr": 0.002, "dropout": 0.1, "epochs": 20},
    )

    assert updated["lr"] == 0.002
    assert updated["dropout"] == 0.1
    assert updated["epochs"] == 20
    assert updated["dataset"] == "Melanoma"
    assert settings["lr"] == 0.001


def test_build_inner_evaluations_uses_original_rows_for_validation() -> None:
    augmented = pd.DataFrame(
        {
            "patient_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "label": [0, 0, 0, 0, 1, 1, 1, 1],
            "augmentation_id": [0, 1, 0, 1, 0, 1, 0, 1],
            "feature_0": np.arange(8, dtype=np.float32),
        }
    )
    original = augmented[augmented["augmentation_id"] == 0].copy()
    folds = [( {"a", "b", "c", "d"}, {"held-out"} )]

    evaluations = build_inner_evaluations(
        folds, augmented, original, inner_folds=2, seed=0
    )

    assert len(evaluations) == 2
    for _, _, train_frame, val_frame in evaluations:
        assert set(val_frame["augmentation_id"]) == {0}
        assert set(train_frame["patient_id"]).isdisjoint(set(val_frame["patient_id"]))


def test_write_training_config_updates_training_block(tmp_path: Path) -> None:
    config = {
        "paths": {"output_dir": "Results/nnFoundation"},
        "training": {"epochs": 40, "lr": 0.001, "weight_decay": 0.01},
    }
    path = tmp_path / "mlp_nn_config.yaml"

    write_training_config(
        path,
        config,
        {"lr": 0.0004, "dropout": 0.1, "epochs": 20, "batch_size": 16},
    )

    written = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert written["paths"]["output_dir"] == "Results/nnFoundation"
    assert written["training"]["lr"] == pytest.approx(0.0004)
    assert written["training"]["dropout"] == pytest.approx(0.1)
    assert written["training"]["epochs"] == 20
    assert written["training"]["weight_decay"] == pytest.approx(0.01)
