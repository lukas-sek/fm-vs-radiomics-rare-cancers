from __future__ import annotations

import importlib.util
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]


class RecordingTrial:
    def __init__(self) -> None:
        self.categorical: dict[str, tuple[Any, ...]] = {}
        self.floats: dict[str, tuple[float, float, bool]] = {}

    def suggest_categorical(self, name: str, choices: list[Any]) -> Any:
        self.categorical[name] = tuple(choices)
        return choices[0]

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        *,
        log: bool = False,
    ) -> float:
        self.floats[name] = (low, high, log)
        return low


def load_sweep(relative_path: str) -> ModuleType:
    path = REPO_ROOT / relative_path
    sys.path.insert(0, str(path.parent))
    module_name = f"test_sweep_{path.stem}_{len(sys.modules)}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load sweep module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


COMMON_CATEGORICAL = {
    "weight_decay": (0.0, 1e-4, 1e-3, 1e-2, 1e-1),
    "dropout": (0.0, 0.1, 0.3),
    "batch_size": (16, 32, 64),
    "epochs": (20, 40),
    "scheduler_gamma": (1.0, 0.5),
}
COMMON_FLOATS = {"lr": (1e-4, 1e-2, True)}


def test_all_mlp_sweeps_use_shared_search_space() -> None:
    sweep_paths = (
        "experiments/FMCIB/MLP_fmcib_hyperparam_sweep.py",
        "experiments/nnFoundation/MLP_nn_hyperparam_sweep.py",
        "experiments/COMET/Slideaggregation/MLP_hyperparam_sweep.py",
    )
    for relative_path in sweep_paths:
        sweep = load_sweep(relative_path)
        trial = RecordingTrial()
        params = sweep.suggest_hyperparams(trial)

        assert trial.categorical == COMMON_CATEGORICAL
        assert trial.floats == COMMON_FLOATS
        assert set(params) == {
            "lr",
            "weight_decay",
            "dropout",
            "batch_size",
            "epochs",
            "scheduler_gamma",
            "scheduler_step_size",
        }


def test_pca_sweeps_add_component_count_to_shared_search_space() -> None:
    sweep_paths = (
        "experiments/FMCIB/MLP_fmcib_hyperparam_sweep_PCA.py",
        "experiments/nnFoundation/MLP_nn_hyperparam_sweep_PCA.py",
    )
    for relative_path in sweep_paths:
        sweep = load_sweep(relative_path)
        trial = RecordingTrial()
        params = sweep.suggest_hyperparams(trial, [5, 10, 20])

        assert {
            name: choices
            for name, choices in trial.categorical.items()
            if name != "n_components"
        } == COMMON_CATEGORICAL
        assert trial.categorical["n_components"] == (5, 10, 20)
        assert trial.floats == COMMON_FLOATS
        assert "dropout" in params


def test_comet_pca_sweeps_add_pca_components_to_shared_space() -> None:
    sweep_paths = (
        "experiments/COMET/Slideaggregation/MLP_hyperparam_sweep_PCA.py",
        "experiments/COMET/MIL/MIL_hyperparam_sweep_PCA.py",
    )
    for relative_path in sweep_paths:
        sweep = load_sweep(relative_path)
        trial = RecordingTrial()
        params = sweep.suggest_hyperparams(trial, [5, 10, 20])

        assert {
            name: choices
            for name, choices in trial.categorical.items()
            if name not in {"n_components", "attn_dim"}
        } == COMMON_CATEGORICAL
        assert trial.categorical["n_components"] == (5, 10, 20)
        assert trial.floats == COMMON_FLOATS
        assert "dropout" in params
        if "MIL" in relative_path:
            assert trial.categorical["attn_dim"] == (32, 64)
        else:
            assert "attn_dim" not in trial.categorical


def test_mil_adds_only_attention_dimension_to_shared_search_space() -> None:
    sweep = load_sweep("experiments/COMET/MIL/MIL_hyperparam_sweep.py")
    trial = RecordingTrial()
    params = sweep.suggest_hyperparams(trial)

    assert {
        name: choices
        for name, choices in trial.categorical.items()
        if name != "attn_dim"
    } == COMMON_CATEGORICAL
    assert trial.categorical["attn_dim"] == (32, 64)
    assert trial.floats == COMMON_FLOATS
    assert params["head_dim"] is None
    assert params["hidden_dim"] is None


def test_mil_pca_build_settings_allows_omitted_hidden_dim_argument() -> None:
    sweep = load_sweep("experiments/COMET/MIL/MIL_hyperparam_sweep_PCA.py")
    args = Namespace(
        dataset="Liver",
        config=None,
        orig_features=None,
        aug_features=None,
        cache_dir=None,
        splits=None,
        pinfo=None,
        output_dir=None,
        epochs=None,
        batch_size=None,
        lr=None,
        seed=None,
        attn_dim=None,
        dropout=None,
        device="cpu",
        max_splits=None,
    )

    settings = sweep.base.build_settings(args)

    assert settings["hidden_dim"] is None


def test_mil_pca_transform_preserves_padded_tokens() -> None:
    sweep = load_sweep("experiments/COMET/MIL/MIL_hyperparam_sweep_PCA.py")
    base = sweep.base
    groups = []
    for index in range(5):
        tokens = torch.tensor(
            [
                [float(index), 0.0, 1.0],
                [float(index) + 1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        )
        mask = torch.tensor([True, True, False])
        groups.append(([(tokens, mask)], float(index % 2), f"p{index}"))

    scaler, pca, _ = base.fit_pca_projection(groups, 2)
    transformed = base.transform_cached_bags(groups, scaler, pca)

    assert transformed[0][0][0][0].shape == (3, 2)
    assert torch.count_nonzero(transformed[0][0][0][0][2]) == 0


def test_fmcib_mlp_heads_are_single_linear_outputs() -> None:
    regular = load_sweep("experiments/FMCIB/MLP_fmcib_hyperparam_sweep.py")
    pca = load_sweep("experiments/FMCIB/MLP_fmcib_hyperparam_sweep_PCA.py")

    for model in (
        regular.base.MLP(in_features=4096, dropout=0.3),
        pca.pca_clf.MLP(in_features=20, dropout=0.3),
    ):
        linears = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
        dropouts = [layer for layer in model.modules() if isinstance(layer, nn.Dropout)]

        assert len(linears) == 1
        assert linears[0].out_features == 1
        assert [layer.p for layer in dropouts] == [0.3]
        assert model(torch.zeros(2, linears[0].in_features)).shape == (2,)


def test_fmcib_samples_cached_variants_per_lesion() -> None:
    sweep = load_sweep("experiments/FMCIB/MLP_fmcib_hyperparam_sweep.py")
    frame = pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p1", "p1"],
            "lesion_id": ["l1", "l1", "l2", "l2"],
            "label": [1, 1, 1, 1],
        }
    )
    features = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
    groups = sweep.base.group_cached_crops(features, frame)

    assert len(groups) == 2
    assert [group[0].shape[0] for group in groups] == [2, 2]

    generator = torch.Generator().manual_seed(7)
    dataset = sweep.base.CachedCropDataset(groups, generator)
    sampled = {float(dataset[0][0][0]) for _ in range(30)}

    assert len(dataset) == 2
    assert sampled == {1.0, 2.0}


def test_fmcib_sweep_settings_support_missing_cli_dropout_argument() -> None:
    sweep = load_sweep("experiments/FMCIB/MLP_fmcib_hyperparam_sweep.py")
    args = Namespace(
        config=REPO_ROOT / "does-not-exist.yaml",
        dataset="Liver",
        orig_features=None,
        aug_features=None,
        splits=None,
        pinfo=None,
        output_dir=None,
        epochs=None,
        batch_size=None,
        lr=None,
        weight_decay=None,
        seed=None,
        max_splits=None,
    )

    assert sweep.base.build_settings(args)["dropout"] == 0.0


def test_fmcib_classifiers_default_to_downloaded_feature_files() -> None:
    sweep = load_sweep("experiments/FMCIB/MLP_fmcib_hyperparam_sweep.py")
    regular_paths = sweep.base.default_paths("Liver")
    pca_sweep = load_sweep("experiments/FMCIB/MLP_fmcib_hyperparam_sweep_PCA.py")
    pca_paths = pca_sweep.pca_clf.default_paths("Liver")
    feature_dir = REPO_ROOT / "Results" / "fmcib" / "features"

    assert regular_paths["orig_features"] == (
        feature_dir / "Liver_fmcib_original_features.csv"
    )
    assert regular_paths["aug_features"] == (
        feature_dir / "Liver_fmcib_augmentation_features.csv"
    )
    assert pca_paths["orig_features"] == regular_paths["orig_features"]
    assert pca_paths["aug_features"] == regular_paths["aug_features"]

    desmoid_paths = sweep.base.default_paths("Desmoid")
    assert desmoid_paths["orig_features"] == (
        feature_dir / "Desmoid_fmcib_original_mri_znorm_features.csv"
    )
    assert desmoid_paths["aug_features"] == (
        feature_dir / "Desmoid_fmcib_augmentation_mri_znorm_features.csv"
    )
