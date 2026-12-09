"""Label-permutation test for a cross-validated mean AUROC.

Takes a ``*_cv_patient_predictions*.csv`` file (columns ``split``,
``patient_id``, ``label`` and a probability column), recomputes the mean
per-split AUROC and compares it with the distribution obtained when labels are
shuffled. The test is one-sided: it asks whether the observed mean AUROC
exceeds what is achievable when predictions carry no information about labels.

Two null schemes are reported:

``within_split``
    Labels are shuffled among the test patients of every split independently.
    This is the textbook per-split permutation.
``patient``
    One shuffle of the patient -> label mapping is applied to every split.
    The cross-validation splits resample the same patients, so their test sets
    overlap; permuting at patient level keeps that dependence structure and is
    the more conservative scheme.

The default input is the FMCIB MLP Melanoma result from
``Results/fmcib/MLP_Results``.

Example::

    python scripts/permutation_test_auc.py
    python scripts/permutation_test_auc.py --predictions \\
        Results/fmcib/MLP_Results/Liver_mlp_cv_patient_predictions.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = (
    REPO_ROOT
    / "Results"
    / "fmcib"
    / "MLP_Results"
    / "Melanoma_mlp_cv_patient_predictions.csv"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "Results"
    / "benchmark_summary"
    / "permutation_test_fmcib_mlp_melanoma.csv"
)
PROBABILITY_COLUMNS = ("probability", "prob")
DEFAULT_PERMUTATIONS = 1000
DEFAULT_SEED = 42


def auc_from_ranks(ranks: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """AUROC via the Mann-Whitney rank-sum for a batch of label vectors.

    ``ranks`` are the (tie-averaged) ranks of the scores of one split, shape
    ``(n,)``; ``labels`` is ``(B, n)`` with entries 0/1. Rows with a single
    class return NaN.
    """
    labels = np.atleast_2d(labels).astype(float)
    n = ranks.shape[0]
    n_pos = labels.sum(axis=1)
    n_neg = n - n_pos
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = (labels @ ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    auc[(n_pos == 0) | (n_neg == 0)] = np.nan
    return auc


def load_predictions(path: Path) -> tuple[pd.DataFrame, str]:
    frame = pd.read_csv(path)
    probability = next((c for c in PROBABILITY_COLUMNS if c in frame.columns), None)
    required = {"split", "patient_id", "label"}
    if probability is None or not required.issubset(frame.columns):
        raise SystemExit(
            f"{path} needs columns {sorted(required)} plus one of "
            f"{PROBABILITY_COLUMNS}; found {list(frame.columns)}"
        )
    frame = frame.dropna(subset=[probability, "label"]).copy()
    frame["label"] = frame["label"].astype(int)
    per_patient = frame.groupby("patient_id")["label"].nunique()
    if (per_patient > 1).any():
        raise SystemExit("A patient has inconsistent labels across splits")
    return frame, probability


def prepare_splits(
    frame: pd.DataFrame, probability: str
) -> tuple[list[dict[str, np.ndarray]], np.ndarray]:
    patients = sorted(frame["patient_id"].unique())
    index = {patient: i for i, patient in enumerate(patients)}
    patient_labels = (
        frame.drop_duplicates("patient_id")
        .set_index("patient_id")
        .loc[patients, "label"]
        .to_numpy(dtype=float)
    )
    splits = []
    for _, group in frame.groupby("split", sort=True):
        splits.append(
            {
                "ranks": rankdata(group[probability].to_numpy(dtype=float)),
                "labels": group["label"].to_numpy(dtype=float),
                "patient_index": group["patient_id"].map(index).to_numpy(),
            }
        )
    return splits, patient_labels


def observed_auc(splits: list[dict[str, np.ndarray]]) -> tuple[float, np.ndarray]:
    aucs = np.array(
        [float(auc_from_ranks(s["ranks"], s["labels"])[0]) for s in splits]
    )
    return float(np.nanmean(aucs)), aucs


def null_within_split(
    splits: list[dict[str, np.ndarray]], n_perm: int, rng: np.random.Generator
) -> np.ndarray:
    aucs = np.empty((n_perm, len(splits)))
    for i, split in enumerate(splits):
        n = split["labels"].shape[0]
        order = rng.random((n_perm, n)).argsort(axis=1)
        aucs[:, i] = auc_from_ranks(split["ranks"], split["labels"][order])
    return np.nanmean(aucs, axis=1)


def null_patient_level(
    splits: list[dict[str, np.ndarray]],
    patient_labels: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray:
    order = rng.random((n_perm, patient_labels.shape[0])).argsort(axis=1)
    shuffled = patient_labels[order]
    aucs = np.empty((n_perm, len(splits)))
    for i, split in enumerate(splits):
        aucs[:, i] = auc_from_ranks(
            split["ranks"], shuffled[:, split["patient_index"]]
        )
    return np.nanmean(aucs, axis=1)


def summarise(scheme: str, observed: float, null: np.ndarray) -> dict[str, Any]:
    n_perm = int(null.shape[0])
    exceed = int(np.sum(null >= observed))
    return {
        "scheme": scheme,
        "observed_mean_auc": observed,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
        "null_p95": float(np.quantile(null, 0.95)),
        "null_p99": float(np.quantile(null, 0.99)),
        "n_permutations": n_perm,
        "n_null_ge_observed": exceed,
        # Add-one correction so p is never exactly 0.
        "p_value_one_sided": (exceed + 1) / (n_perm + 1),
    }


def run_test(
    predictions: Path, n_perm: int = DEFAULT_PERMUTATIONS, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    frame, probability = load_predictions(predictions)
    splits, patient_labels = prepare_splits(frame, probability)
    observed, _ = observed_auc(splits)
    rng = np.random.default_rng(seed)
    rows = [
        summarise("within_split", observed, null_within_split(splits, n_perm, rng)),
        summarise(
            "patient",
            observed,
            null_patient_level(splits, patient_labels, n_perm, rng),
        ),
    ]
    result = pd.DataFrame(rows)
    result.insert(0, "predictions", str(predictions))
    result.insert(1, "n_splits", len(splits))
    result.insert(2, "n_patients", int(patient_labels.shape[0]))
    result["seed"] = seed
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_permutations < 1:
        raise SystemExit("--n-permutations must be at least 1")
    result = run_test(args.predictions, args.n_permutations, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    first = result.iloc[0]
    print(f"Predictions: {args.predictions}")
    print(
        f"Splits: {first['n_splits']}  Patients: {first['n_patients']}  "
        f"Permutations: {first['n_permutations']}"
    )
    print(f"Observed mean AUROC: {first['observed_mean_auc']:.4f}\n")
    for _, row in result.iterrows():
        print(
            f"[{row['scheme']}] null {row['null_mean']:.4f} +/- {row['null_sd']:.4f} "
            f"(95th pct {row['null_p95']:.4f}, 99th pct {row['null_p99']:.4f}); "
            f"{row['n_null_ge_observed']}/{row['n_permutations']} >= observed; "
            f"one-sided p = {row['p_value_one_sided']:.4f}"
        )
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
