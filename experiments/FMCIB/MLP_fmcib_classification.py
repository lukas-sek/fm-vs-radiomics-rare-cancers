"""Classify WORC cohorts from FMCIB features across CV splits.

Train: <Dataset>_fmcib_augmentation_features.csv (one random cached variant per
       lesion on each training access)
Test:  <Dataset>_fmcib_original_features.csv (test patients only)
Labels: metadata/pinfo_<Dataset>.csv (Patient -> Diagnosis)
Splits: crossvalidationsplits/crossvalidationsplits_<Dataset>.csv

Parameters are loaded from a YAML config (default: mlp_config.yaml next to this script).
CLI flags override individual YAML values when provided.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset, TensorDataset

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE.parents[1]
PATH_ROOT = Path.home()
DEFAULT_CONFIG = _HERE / "mlp_config.yaml"
DATASETS = ("Lipo", "Desmoid", "Liver", "GIST", "CRLM", "Melanoma")
DEFAULT_FEATURES_DIR = REPO_ROOT / "Results" / "fmcib" / "MLP_Results"
DEFAULT_INPUT_FEATURES_DIR = REPO_ROOT / "Results" / "fmcib" / "features"
DEFAULT_SPLITS_DIR = PATH_ROOT / "crossvalidationsplits"
DEFAULT_PINFO_DIR = PATH_ROOT / "metadata"
SEED = 42
DECISION_THRESHOLD = 0.5
SUMMARY_METRICS = (
    ("AUC", "auc"),
    ("Accuracy", "accuracy"),
    ("BCA", "bca"),
    ("F1-score", "f1"),
    ("NPV", "npv"),
    ("Precision", "precision"),
    ("Sensitivity", "sensitivity"),
    ("Specificity", "specificity"),
    ("AP", "ap"),
)


class MLP(nn.Module):
    def __init__(self, in_features: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def default_paths(dataset: str) -> dict[str, Path]:
    def feature_path(kind: str) -> Path:
        standard = DEFAULT_INPUT_FEATURES_DIR / f"{dataset}_fmcib_{kind}_features.csv"
        mri_znorm = (
            DEFAULT_INPUT_FEATURES_DIR
            / f"{dataset}_fmcib_{kind}_mri_znorm_features.csv"
        )
        return mri_znorm if not standard.is_file() and mri_znorm.is_file() else standard

    return {
        "orig_features": feature_path("original"),
        "aug_features": feature_path("augmentation"),
        "splits": DEFAULT_SPLITS_DIR / f"crossvalidationsplits_{dataset}.csv",
        "pinfo": DEFAULT_PINFO_DIR / f"pinfo_{dataset}.csv",
        "output_dir": DEFAULT_FEATURES_DIR,
    }


def load_file(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    pred_cols = [c for c in df.columns if c.startswith("pred_")]
    if pred_cols:
        return sorted(pred_cols, key=lambda c: int(c.split("_", 1)[1]))

    feature_cols = [c for c in df.columns if c.startswith("feature_") or c.startswith("emb_")]
    if feature_cols:
        return feature_cols

    metadata_cols = {
        "patient_id",
        "lesion_id",
        "aug_id",
        "aug_type",
        "label",
        "image_path",
        "coordX",
        "coordY",
        "coordZ",
        "dataset",
        "mask_source",
        "augmentation_seed",
    }
    return [c for c in df.columns if c not in metadata_cols]


def load_pinfo(path: Path) -> dict[str, int]:
    pinfo = pd.read_csv(path)
    if "Patient" not in pinfo.columns or "Diagnosis" not in pinfo.columns:
        raise SystemExit(f"pinfo CSV must have Patient and Diagnosis columns: {path}")
    return {str(row["Patient"]): int(row["Diagnosis"]) for _, row in pinfo.iterrows()}


def attach_pinfo_labels(df: pd.DataFrame, pinfo: dict[str, int]) -> pd.DataFrame:
    out = df.copy()
    if "patient_id" not in out.columns:
        raise SystemExit("Feature CSV must contain patient_id")
    missing = sorted(set(out["patient_id"].astype(str)) - set(pinfo))
    if missing:
        raise SystemExit(f"Missing pinfo labels for {len(missing)} patients (e.g. {missing[:5]})")
    out["label"] = out["patient_id"].astype(str).map(pinfo).astype(int)
    return out


def load_worc_splits(path: Path) -> list[tuple[set[str], set[str]]]:
    """Parse WORC wide CV CSV into (train_pids, test_pids) per fold."""
    splits_df = pd.read_csv(path)
    fold_ids = sorted(
        {
            int(m.group(1))
            for col in splits_df.columns
            if (m := re.fullmatch(r"(\d+)_train", str(col)))
        }
    )
    if not fold_ids:
        raise SystemExit(f"No '{{i}}_train' columns found in {path}")

    folds: list[tuple[set[str], set[str]]] = []
    for i in fold_ids:
        train_col, test_col = f"{i}_train", f"{i}_test"
        if test_col not in splits_df.columns:
            raise SystemExit(f"Missing column {test_col} in {path}")
        train_pids = {str(x) for x in splits_df[train_col].dropna() if str(x).strip()}
        test_pids = {str(x) for x in splits_df[test_col].dropna() if str(x).strip()}
        folds.append((train_pids, test_pids))
    return folds


def lesion_keys(frame: pd.DataFrame) -> np.ndarray:
    """Return a stable identity for each row's lesion / input."""
    if "case_id" in frame.columns:
        return frame["case_id"].map(lambda value: str(value).strip()).to_numpy()
    if "lesion_id" in frame.columns:
        return np.array(
            [
                f"{patient}\0{lesion}"
                for patient, lesion in zip(
                    frame["patient_id"].astype(str),
                    frame["lesion_id"].astype(str),
                )
            ],
            dtype=object,
        )
    return frame["patient_id"].astype(str).to_numpy()


def group_cached_crops(
    features: np.ndarray,
    frame: pd.DataFrame,
) -> list[tuple[np.ndarray, float, str]]:
    """Group cached embeddings, label, and patient id per unique lesion."""
    features = np.asarray(features)
    if features.ndim != 2:
        raise ValueError(f"Expected 2D features, got shape {features.shape}")
    if features.shape[0] != len(frame):
        raise ValueError("features and frame must have the same number of rows")
    if "patient_id" not in frame.columns or "label" not in frame.columns:
        raise ValueError("frame must contain patient_id and label")
    if len(frame) < 1:
        raise ValueError("Cached crop grouping requires at least one row")

    keys = lesion_keys(frame)
    labels = frame["label"].to_numpy()
    patients = frame["patient_id"].to_numpy(dtype=str)
    _, first_index, inverse = np.unique(keys, return_index=True, return_inverse=True)
    groups: list[tuple[np.ndarray, float, str]] = []
    for group_id in np.argsort(first_index):
        indices = np.flatnonzero(inverse == group_id)
        group_labels = labels[indices]
        group_patients = patients[indices]
        if np.unique(group_labels).size != 1:
            raise ValueError(f"Inconsistent labels for lesion {keys[indices[0]]!r}")
        if np.unique(group_patients).size != 1:
            raise ValueError(
                f"Inconsistent patient_id for lesion {keys[indices[0]]!r}"
            )
        groups.append(
            (
                np.ascontiguousarray(features[indices], dtype=np.float32),
                float(group_labels[0]),
                str(group_patients[0]),
            )
        )
    return groups


class CachedCropDataset(Dataset):
    """One training example per lesion; each access samples one cached crop."""

    def __init__(
        self,
        groups: list[tuple[np.ndarray, float, str]],
        generator: torch.Generator,
        sample_weights: np.ndarray | None = None,
    ):
        if not groups:
            raise ValueError("CachedCropDataset requires at least one lesion")
        self.crops = [
            torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
            for features, _, _ in groups
        ]
        self.labels = torch.tensor(
            [label for _, label, _ in groups], dtype=torch.float32
        )
        if sample_weights is not None and len(sample_weights) != len(groups):
            raise ValueError("sample_weights must contain one value per lesion")
        self.sample_weights = (
            torch.as_tensor(sample_weights, dtype=torch.float32)
            if sample_weights is not None
            else None
        )
        self.generator = generator

    def __len__(self) -> int:
        return len(self.crops)

    def __getitem__(self, index: int):
        crops = self.crops[index]
        crop_index = (
            int(torch.randint(crops.shape[0], (1,), generator=self.generator).item())
            if crops.shape[0] > 1
            else 0
        )
        if self.sample_weights is None:
            return crops[crop_index], self.labels[index]
        return crops[crop_index], self.labels[index], self.sample_weights[index]


def make_cached_crop_loader(
    groups: list[tuple[np.ndarray, float, str]],
    batch_size: int,
    seed: int,
    sample_weights: np.ndarray | None = None,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        CachedCropDataset(groups, generator, sample_weights),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )


def resolve_path(value: str | Path, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"Config not found: {path}")
    with open(path, encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp) or {}
    if not isinstance(cfg, dict):
        raise SystemExit(f"Config must be a mapping: {path}")
    return cfg


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for x_b, y_b in loader:
        x_b, y_b = x_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        logits = model(x_b)
        loss = criterion(logits, y_b)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_b)
    return total_loss / len(loader.dataset)


def _safe_rate(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return float("nan")
    return float(numerator) / float(denominator)


def binary_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = DECISION_THRESHOLD,
) -> dict[str, float]:
    """Patient-level ranking and 0.5-threshold metrics used in WORC reporting."""
    labels = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(y_score, dtype=np.float64)
    predicted = (scores >= threshold).astype(np.int64)
    true_negatives, false_positives, false_negatives, true_positives = (
        confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    )
    sensitivity = _safe_rate(true_positives, true_positives + false_negatives)
    specificity = _safe_rate(true_negatives, true_negatives + false_positives)
    precision = _safe_rate(true_positives, true_positives + false_positives)
    npv = _safe_rate(true_negatives, true_negatives + false_negatives)
    if np.isnan(precision) or np.isnan(sensitivity):
        f1 = float("nan")
    else:
        f1 = _safe_rate(2.0 * precision * sensitivity, precision + sensitivity)
    if len(np.unique(labels)) < 2:
        auc = float("nan")
        ap = float("nan")
    else:
        auc = float(roc_auc_score(labels, scores))
        ap = float(average_precision_score(labels, scores))
    return {
        "auc": auc,
        "auroc": auc,
        "ap": ap,
        "accuracy": _safe_rate(true_positives + true_negatives, labels.size),
        "bca": (
            float("nan")
            if np.isnan(sensitivity) or np.isnan(specificity)
            else 0.5 * (sensitivity + specificity)
        ),
        "f1": f1,
        "npv": npv,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
    }


def aggregate_patient_predictions(
    patient_ids: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    predictions = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "label": labels.astype(np.int64),
            "probability": probabilities.astype(np.float64),
        }
    )
    inconsistent = predictions.groupby("patient_id")["label"].nunique()
    if (inconsistent > 1).any():
        patients = inconsistent[inconsistent > 1].index.tolist()
        raise ValueError(f"Inconsistent labels for patients {patients[:5]}")
    return (
        predictions.groupby("patient_id", as_index=False)
        .agg(label=("label", "first"), probability=("probability", "mean"))
        .sort_values("patient_id")
        .reset_index(drop=True)
    )


def metrics_from_patient_predictions(predictions: pd.DataFrame) -> dict[str, float]:
    return binary_classification_metrics(
        predictions["label"].to_numpy(dtype=np.int64),
        predictions["probability"].to_numpy(dtype=np.float64),
    )


def metric_summary(per_split: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for display_name, column in SUMMARY_METRICS:
        if column not in per_split.columns:
            continue
        values = per_split[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size:
            lower, upper = np.percentile(finite, [2.5, 97.5])
        else:
            lower, upper = float("nan"), float("nan")
        rows.append(
            {
                "metric": display_name,
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values)),
                "median": float(np.nanmedian(values)),
                "ci_95_lower": float(lower),
                "ci_95_upper": float(upper),
                "n_splits": len(per_split),
            }
        )
    return pd.DataFrame(rows)


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    x: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x.astype(np.float32, copy=False))),
        batch_size=batch_size,
        shuffle=False,
    )
    preds: list[np.ndarray] = []
    for (x_b,) in loader:
        logits = model(x_b.to(device))
        preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(preds, axis=0)


def run_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    epochs: int,
    batch_size: int,
    lr: float,
    scheduler_step_size: int,
    scheduler_gamma: float,
    weight_decay: float,
    device: torch.device,
    seed: int = SEED,
    dropout: float = 0.0,
) -> tuple[float, float, pd.DataFrame, dict[str, float]]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_df[feature_cols].to_numpy(dtype=np.float32))
    x_test = scaler.transform(test_df[feature_cols].to_numpy(dtype=np.float32))

    y_test = test_df["label"].to_numpy(dtype=np.float32)
    test_pids = test_df["patient_id"].astype(str).to_numpy()

    train_groups = group_cached_crops(x_train, train_df)
    train_loader = make_cached_crop_loader(
        train_groups,
        batch_size=batch_size,
        seed=seed,
    )

    model = MLP(in_features=len(feature_cols), dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = StepLR(optimizer, step_size=scheduler_step_size, gamma=scheduler_gamma)
    criterion = nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        train_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

    probabilities = predict_probabilities(model, x_test, device, batch_size)
    patient_predictions = aggregate_patient_predictions(test_pids, y_test, probabilities)
    metrics = metrics_from_patient_predictions(patient_predictions)
    return metrics["auc"], metrics["ap"], patient_predictions, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WORC MLP on FMCIB features with CV splits."
    )
    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        default=None,
        help="WORC dataset (default: Melanoma, or paths from YAML).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"YAML config path (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument("--orig-features", type=Path, default=None)
    parser.add_argument("--aug-features", type=Path, default=None)
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--pinfo", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--max-splits",
        type=int,
        default=None,
        help="Run only the first N WORC CV splits (default: all).",
    )
    return parser.parse_args()


def select_folds(folds, max_splits: int | None):
    if max_splits is None:
        return folds
    if max_splits < 1:
        raise SystemExit("--max-splits must be at least 1")
    return folds[:max_splits]


def build_settings(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_yaml_config(args.config) if Path(args.config).is_file() else {}
    training = cfg.get("training") or {}
    dataset = args.dataset or cfg.get("dataset") or "Melanoma"
    if dataset not in DATASETS:
        raise SystemExit(f"Unknown dataset {dataset!r}; choose from {DATASETS}")
    defaults = default_paths(dataset)

    # Paths follow --dataset (or CLI overrides), never stale Melanoma entries
    # left in a shared/base YAML when sweeping another cohort.
    def pick_path(cli_val: Any, key: str) -> Any:
        if cli_val is not None:
            return cli_val
        return defaults[key]

    def pick_training(cli_val: Any, key: str, default: Any = None) -> Any:
        if cli_val is not None:
            return cli_val
        if key in training and training[key] is not None:
            return training[key]
        return default

    settings = {
        "dataset": dataset,
        "config": Path(args.config),
        "orig_features": resolve_path(pick_path(args.orig_features, "orig_features"), PATH_ROOT),
        "aug_features": resolve_path(pick_path(args.aug_features, "aug_features"), PATH_ROOT),
        "splits": resolve_path(pick_path(args.splits, "splits"), PATH_ROOT),
        "pinfo": resolve_path(pick_path(args.pinfo, "pinfo"), PATH_ROOT),
        "output_dir": resolve_path(pick_path(args.output_dir, "output_dir"), PATH_ROOT),
        "epochs": int(pick_training(args.epochs, "epochs", 100)),
        "batch_size": int(pick_training(args.batch_size, "batch_size", 32)),
        "lr": float(pick_training(args.lr, "lr", 0.0125)),
        "weight_decay": float(pick_training(args.weight_decay, "weight_decay", 0.0)),
        "dropout": float(
            pick_training(getattr(args, "dropout", None), "dropout", 0.0)
        ),
        "scheduler_step_size": int(training.get("scheduler_step_size", 30)),
        "scheduler_gamma": float(training.get("scheduler_gamma", 0.1)),
        "seed": int(args.seed if args.seed is not None else training.get("seed", SEED)),
        "max_splits": args.max_splits,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    return settings


def main() -> None:
    args = parse_args()
    cfg = build_settings(args)
    device = torch.device(cfg["device"])
    print(f"Dataset:        {cfg['dataset']}")
    print(f"Config:         {cfg['config']}")
    print(f"Device:         {device}")
    print(f"pinfo:          {cfg['pinfo']}")
    print(f"orig_features:  {cfg['orig_features']}")
    print(f"aug_features:   {cfg['aug_features']}")
    print(f"splits:         {cfg['splits']}")
    print(f"output_dir:     {cfg['output_dir']}")
    print(
        f"Training: epochs={cfg['epochs']} batch_size={cfg['batch_size']} "
        f"lr={cfg['lr']} weight_decay={cfg['weight_decay']} "
        f"step={cfg['scheduler_step_size']} gamma={cfg['scheduler_gamma']}"
    )

    pinfo = load_pinfo(cfg["pinfo"])
    df_orig = attach_pinfo_labels(load_file(cfg["orig_features"]), pinfo)
    df_aug = attach_pinfo_labels(load_file(cfg["aug_features"]), pinfo)

    feature_cols = get_feature_cols(df_orig)
    aug_cols = get_feature_cols(df_aug)
    if feature_cols != aug_cols:
        raise SystemExit("Feature column mismatch between original and augmented files")
    if len(feature_cols) != 4096:
        print(f"Warning: expected 4096 pred_* features, got {len(feature_cols)}")

    folds = select_folds(load_worc_splits(cfg["splits"]), cfg["max_splits"])
    print(f"Loaded {len(folds)} WORC folds from {cfg['splits']}")
    print(f"Train source: {cfg['aug_features']}")
    print(f"Test source:  {cfg['orig_features']}")

    per_split_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []

    for split_idx, (train_pids, test_pids) in enumerate(folds):
        train_data = df_aug[df_aug["patient_id"].astype(str).isin(train_pids)].copy()
        test_data = df_orig[df_orig["patient_id"].astype(str).isin(test_pids)].copy()

        if train_data.empty or test_data.empty:
            print(f"Split {split_idx:02d}: skipped (empty train/test)")
            continue

        auc, ap, predictions, metrics = run_split(
            train_df=train_data,
            test_df=test_data,
            feature_cols=feature_cols,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            scheduler_step_size=cfg["scheduler_step_size"],
            scheduler_gamma=cfg["scheduler_gamma"],
            weight_decay=cfg["weight_decay"],
            device=device,
            seed=cfg["seed"] + split_idx,
            dropout=cfg["dropout"],
        )
        predictions = predictions.copy()
        predictions.insert(0, "split", split_idx)
        prediction_frames.append(predictions)
        per_split_rows.append(
            {
                "split": split_idx,
                "n_train": len(train_data),
                "n_test": len(test_data),
                "n_train_patients": len(train_pids),
                "n_test_patients": len(test_pids),
                "auroc": auc,
                **metrics,
            }
        )
        print(
            f"Split {split_idx:02d}: AUROC={auc:.4f} AP={ap:.4f} "
            f"Acc={metrics['accuracy']:.4f} BCA={metrics['bca']:.4f} "
            f"F1={metrics['f1']:.4f}"
        )

    if not per_split_rows:
        raise SystemExit("No splits produced results")

    per_split_df = pd.DataFrame(per_split_rows)
    summary_df = metric_summary(per_split_df)
    patient_predictions = pd.concat(prediction_frames, ignore_index=True)

    out_dir = cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{cfg['dataset']}_mlp"
    per_split_path = out_dir / f"{prefix}_cv_per_split.csv"
    summary_path = out_dir / f"{prefix}_cv_summary.csv"
    predictions_path = out_dir / f"{prefix}_cv_patient_predictions.csv"
    per_split_df.to_csv(per_split_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    patient_predictions.to_csv(predictions_path, index=False)

    print("\n--- Summary across splits ---")
    for _, row in summary_df.iterrows():
        print(
            f"{row['metric']}: {row['mean']:.4f} ± {row['std']:.4f} "
            f"(Median: {row['median']:.4f})"
        )
    print(f"Wrote {per_split_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {predictions_path}")


if __name__ == "__main__":
    main()
