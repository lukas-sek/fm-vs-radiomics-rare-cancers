"""Optuna sweep for PCA-reduced COMET Slideaggregation MLPs.

The shared MLP hyperparameter space is searched alongside PCA component count.
Scores are mean patient-level AUROC on patient-grouped inner folds, using only
patients from the corresponding outer training split.

Example:
    python experiments/COMET/Slideaggregation/MLP_hyperparam_sweep_PCA.py \
      --dataset Liver --trials 30
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
import yaml
from sklearn.model_selection import StratifiedGroupKFold

SWEEP_DIR = Path(__file__).resolve().parent
if str(SWEEP_DIR) not in sys.path:
    sys.path.insert(0, str(SWEEP_DIR))

import MLP_classification as base  # noqa: E402
import MLP_hyperparam_sweep as shared_sweep  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)

PCA_COMPONENTS = (5, 10, 20, 40, 60)
INNER_FOLDS = 3
DEFAULT_TRIALS = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Nested Optuna sweep for PCA-reduced COMET Slideaggregation MLPs."
        )
    )
    parser.add_argument("--dataset", required=True, choices=base.DATASETS)
    parser.add_argument(
        "--variant",
        choices=tuple(base.VARIANTS),
        default="concat",
        help="Embedding method: original per-slice concat or slices-as-channels.",
    )
    parser.add_argument("--fov", choices=base.FOV_CHOICES, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--orig-features", type=Path, default=None)
    parser.add_argument("--aug-features", type=Path, default=None)
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--pinfo", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--max-splits", type=int, default=None)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--inner-folds", type=int, default=INNER_FOLDS)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--update-config", action="store_true")
    return parser.parse_args()


def suggest_hyperparams(
    trial: optuna.Trial, pca_candidates: list[int]
) -> dict[str, Any]:
    params = shared_sweep.suggest_hyperparams(trial)
    params["n_components"] = trial.suggest_categorical(
        "n_components", pca_candidates
    )
    return params


def build_inner_evaluations(
    folds: list[tuple[set[str], set[str]]],
    augmented: pd.DataFrame,
    original: pd.DataFrame,
    inner_folds: int,
    seed: int,
) -> list[tuple[int, int, pd.DataFrame, pd.DataFrame]]:
    if inner_folds < 2:
        raise SystemExit("--inner-folds must be at least 2")
    evaluations = []
    for outer_index, (train_patients, _) in enumerate(folds):
        training_frame = augmented[
            augmented["patient_id"].isin(train_patients)
        ].copy()
        if training_frame.empty:
            raise RuntimeError(f"Outer split {outer_index:02d} has empty training data")
        labels = training_frame["label"].to_numpy(dtype=np.int64)
        groups = training_frame["patient_id"].to_numpy(dtype=str)
        splitter = StratifiedGroupKFold(
            n_splits=inner_folds,
            shuffle=True,
            random_state=seed + outer_index,
        )
        for inner_index, (train_indices, validation_indices) in enumerate(
            splitter.split(training_frame, labels, groups=groups)
        ):
            inner_training = training_frame.iloc[train_indices].copy()
            validation_patients = set(groups[validation_indices])
            inner_validation = original[
                original["patient_id"].isin(validation_patients)
            ].copy()
            if not inner_training.empty and not inner_validation.empty:
                evaluations.append(
                    (outer_index, inner_index, inner_training, inner_validation)
                )
    if not evaluations:
        raise SystemExit("No inner train/validation evaluations could be constructed")
    return evaluations


def eligible_components(
    evaluations: list[tuple[int, int, pd.DataFrame, pd.DataFrame]],
    feature_dim: int,
) -> list[int]:
    minimum_training_patients = min(
        train_frame["patient_id"].nunique()
        for _, _, train_frame, _ in evaluations
    )
    candidates = [
        component_count
        for component_count in PCA_COMPONENTS
        if component_count < minimum_training_patients
        and component_count <= feature_dim
    ]
    if not candidates:
        raise ValueError(
            "No PCA component candidate is smaller than the minimum "
            f"inner-training patient count ({minimum_training_patients})"
        )
    return candidates


def write_best_config(
    path: Path,
    config: dict[str, Any],
    best_params: dict[str, Any],
) -> None:
    output = copy.deepcopy(config)
    training = dict(output.get("training") or {})
    training.update(
        {
            key: value
            for key, value in best_params.items()
            if key != "n_components"
        }
    )
    if training.get("hidden_layer", "none") == "none":
        training.pop("num_hidden_layers", None)
    output["training"] = training
    output["pca"] = {"n_components": int(best_params["n_components"])}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(output, handle, sort_keys=False, default_flow_style=False)


def main() -> None:
    args = parse_args()
    if args.trials < 1:
        raise SystemExit("--trials must be at least 1")
    settings = base.build_settings(args)
    device = torch.device(settings["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")

    config_path = Path(settings["config"])
    source_config = base.load_yaml_config(config_path)
    pinfo = base.load_pinfo(settings["pinfo"])
    original = base.attach_pinfo_labels(
        base.load_file(settings["orig_features"]), pinfo
    )
    augmented = base.attach_pinfo_labels(
        base.load_file(settings["aug_features"]), pinfo
    )
    feature_columns = base.validate_feature_frames(
        original, augmented, expected_features=int(settings["feature_dim"])
    )
    folds = base.select_folds(
        base.load_worc_splits(settings["splits"]), settings["max_splits"]
    )
    evaluations = build_inner_evaluations(
        folds, augmented, original, args.inner_folds, int(settings["seed"])
    )
    pca_candidates = eligible_components(
        evaluations, int(settings["feature_dim"])
    )

    print(f"Dataset:        {settings['dataset']}")
    print(f"Variant:        {settings['variant']}")
    print(f"PCA candidates: {pca_candidates}")
    print(f"Inner evals:    {len(evaluations)}")
    print(f"Trials:         {args.trials}")

    def objective(trial: optuna.Trial) -> float:
        params = suggest_hyperparams(trial, pca_candidates)
        trial_settings = copy.deepcopy(settings)
        trial_settings.update(params)
        aucs = []
        for outer_index, inner_index, train_frame, validation_frame in evaluations:
            result = base.run_split(
                train_frame,
                validation_frame,
                feature_columns,
                trial_settings,
                fold_seed=int(settings["seed"]) + 1000 * outer_index + inner_index,
            )
            if not np.isnan(result[0]):
                aucs.append(float(result[0]))
        if not aucs:
            return 0.5
        trial.set_user_attr("n_eval_folds", len(aucs))
        trial.set_user_attr("std_auc", float(np.std(aucs)))
        return float(np.mean(aucs))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=int(settings["seed"])),
    )
    study.optimize(objective, n_trials=args.trials, n_jobs=args.n_jobs)

    best_params = dict(study.best_params)
    best_params["scheduler_step_size"] = (
        int(best_params["epochs"])
        if float(best_params["scheduler_gamma"]) == 1.0
        else max(1, int(best_params["epochs"]) // 2)
    )
    output_dir = settings["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{settings['dataset']}_{settings['backbone']}_mlp_pca_hparam_sweep"
    trials_path = output_dir / f"{prefix}_trials.csv"
    best_config_path = output_dir / f"{prefix}_best.yaml"
    study.trials_dataframe().to_csv(trials_path, index=False)
    write_best_config(best_config_path, source_config, best_params)
    if args.update_config:
        write_best_config(config_path, source_config, best_params)

    print(f"Best mean inner-CV AUROC: {study.best_value:.4f}")
    print(f"Wrote {trials_path}")
    print(f"Wrote {best_config_path}")
    print(
        "Run PCA classification with:\n"
        f"  python experiments/COMET/Slideaggregation/MLP_classification.py "
        f"--dataset {settings['dataset']} --variant {settings['variant']} "
        f"--config {best_config_path}"
    )


if __name__ == "__main__":
    main()
