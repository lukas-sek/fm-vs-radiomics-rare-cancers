"""Classify WORC outcomes with gated-attention MIL over COMET whole-scan bags.

Loads fixed-size ``(bag_size, 512)`` token bags from the MIL feature cache
(index CSV + ``.pt`` files). Training samples one cached augmentation per lesion
each epoch; evaluation uses original bags and aggregates lesion probabilities
per patient.

Example:
    python experiments/COMET/MIL/MIL_classification.py --dataset Liver
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset

DATASETS = ("Lipo", "Desmoid", "Liver", "GIST", "CRLM", "Melanoma")
FEATURE_STEM = "mil"
TOKEN_DIM = 512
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
CONFIG_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = CONFIG_DIR / "mil.yaml"


def discover_repo_root() -> Path:
    script_path = Path(__file__).resolve()
    for parent in script_path.parents:
        if (parent / "crossvalidationsplits").is_dir() and (parent / "metadata").is_dir():
            return parent
    return script_path.parents[2]


REPO_ROOT = discover_repo_root()
FEATURES_DIR = REPO_ROOT / "Results" / "COMET" / "MIL"
DEFAULT_OUTPUT_DIR = FEATURES_DIR / "MIL_Results"
DEFAULT_CACHE_ROOT = REPO_ROOT / "data" / "comet" / "cache"


def output_prefix(settings: dict[str, Any], model_name: str = "attnmil") -> str:
    parts = [str(settings["dataset"]), FEATURE_STEM]
    tag = str(settings.get("output_tag") or "")
    if tag:
        parts.append(tag)
    if settings.get("n_components") is not None:
        parts.append("pca")
    parts.append(model_name)
    return "_".join(parts)


def default_feature_paths(dataset: str) -> tuple[Path, Path]:
    return (
        FEATURES_DIR / f"{dataset}_mil_features.csv",
        FEATURES_DIR / f"{dataset}_mil_augmented_features.csv",
    )


def default_cache_dir(dataset: str) -> Path:
    return DEFAULT_CACHE_ROOT / f"{dataset}_mil_bags"


class GatedAttentionPooling(nn.Module):
    """Ilse et al. gated attention MIL head with optional pad masking.

    Defaults keep capacity low for small WORC cohorts: no 512→512 pre-attention
    embed, a narrow gated-attention bottleneck (``attn_dim``), and an optional
    post-pool MLP (``head_dim``) similar to Slideaggregation ``h1half``.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int | None = None,
        attn_dim: int | None = None,
        head_dim: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        if in_dim < 1:
            raise ValueError(f"in_dim must be positive, got {in_dim}")
        # None = no projection (Identity). Set hidden_dim explicitly only if you
        # want an extra Linear+GELU before attention.
        if hidden_dim is None:
            hidden = in_dim
            self.embed: nn.Module = nn.Identity()
        else:
            hidden = int(hidden_dim)
            if hidden < 1:
                raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
            self.embed = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        attn = 32 if attn_dim is None else int(attn_dim)
        if attn < 1:
            raise ValueError("attn_dim must be positive")
        self.in_dim = in_dim
        self.hidden_dim = hidden
        self.head_dim = None if head_dim is None else int(head_dim)
        if self.head_dim is not None and self.head_dim < 1:
            raise ValueError(f"head_dim must be positive, got {head_dim}")
        self.register_buffer("token_mean", torch.zeros(in_dim))
        self.register_buffer("token_std", torch.ones(in_dim))
        self.attention_v = nn.Linear(hidden, attn)
        self.attention_u = nn.Linear(hidden, attn)
        self.attention_w = nn.Linear(attn, 1)
        if self.head_dim is None:
            self.classifier: nn.Module = nn.Linear(hidden, 1)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(hidden, self.head_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.head_dim, 1),
            )

    def set_normalization(self, mean: np.ndarray | torch.Tensor, std: np.ndarray | torch.Tensor) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32)
        std_t = torch.as_tensor(std, dtype=torch.float32)
        if mean_t.shape != (self.in_dim,) or std_t.shape != (self.in_dim,):
            raise ValueError(
                f"Expected mean/std shape ({self.in_dim},), "
                f"got {tuple(mean_t.shape)} / {tuple(std_t.shape)}"
            )
        self.token_mean.copy_(mean_t)
        self.token_std.copy_(torch.clamp(std_t, min=1e-6))

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ):
        # tokens: (B, S, D); mask: (B, S) True = valid
        hidden = self.embed((tokens - self.token_mean) / self.token_std)
        scores = self.attention_w(
            torch.tanh(self.attention_v(hidden)) * torch.sigmoid(self.attention_u(hidden))
        ).squeeze(-1)
        if mask is not None:
            if mask.shape != scores.shape:
                raise ValueError(
                    f"mask shape {tuple(mask.shape)} != scores shape {tuple(scores.shape)}"
                )
            scores = scores.masked_fill(~mask.bool(), float("-inf"))
        attention = torch.softmax(scores, dim=-1)
        if mask is not None:
            attention = torch.nan_to_num(attention, nan=0.0)
        pooled = torch.einsum("bs,bsd->bd", attention, hidden)
        logits = self.classifier(pooled).squeeze(-1)
        if return_attention:
            return logits, attention
        return logits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Gated-attention MIL over COMET whole-scan bags on WORC CV splits."
        )
    )
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"YAML training config. Default: {DEFAULT_CONFIG.name}.",
    )
    parser.add_argument("--orig-features", type=Path, default=None)
    parser.add_argument("--aug-features", type=Path, default=None)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory with bag .pt files (default: data/comet/cache/<dataset>_mil_bags).",
    )
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--pinfo", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--output-tag",
        default=None,
        help="Optional tag inserted into output names.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--attn-dim", type=int, default=None)
    parser.add_argument(
        "--head-dim",
        type=int,
        default=None,
        help=(
            "Post-pool MLP hidden width (e.g. 256). Default: linear probe on "
            "the pooled vector (null / omit)."
        ),
    )
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--n-components", type=int, default=None)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device (default: cuda when available, otherwise cpu).",
    )
    parser.add_argument(
        "--max-splits",
        type=int,
        default=None,
        help="Run only the first N WORC CV splits (default: all).",
    )
    parser.add_argument(
        "--save-attention",
        action="store_true",
        help="Save per-split attention weights for test bags.",
    )
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return (
        candidate.resolve()
        if candidate.is_absolute()
        else (REPO_ROOT / candidate).resolve()
    )


def load_yaml_config(path: Path) -> dict[str, Any]:
    path = resolve_path(path)
    if not path.is_file():
        raise SystemExit(f"Config not found: {path}")
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise SystemExit(f"Config must contain a YAML mapping: {path}")
    return config


def build_settings(args: argparse.Namespace) -> dict[str, Any]:
    dataset = args.dataset
    config_path = (
        resolve_path(args.config) if getattr(args, "config", None) is not None else DEFAULT_CONFIG
    )
    config = load_yaml_config(config_path)
    training = config.get("training") or {}
    if not isinstance(training, dict):
        raise SystemExit("The config 'training' entry must be a mapping")
    pca_config = config.get("pca") or {}
    if not isinstance(pca_config, dict):
        raise SystemExit("The config 'pca' entry must be a mapping")

    def training_value(cli_value: Any, key: str, default: Any) -> Any:
        return cli_value if cli_value is not None else training.get(key, default)

    orig_default, aug_default = default_feature_paths(dataset)
    settings = {
        "dataset": dataset,
        "backbone": FEATURE_STEM,
        "config": config_path,
        "token_dim": TOKEN_DIM,
        "n_components": (
            int(
                getattr(args, "n_components", None)
                if getattr(args, "n_components", None) is not None
                else pca_config["n_components"]
            )
            if getattr(args, "n_components", None) is not None
            or pca_config.get("n_components") is not None
            else None
        ),
        "orig_features": resolve_path(args.orig_features or orig_default),
        "aug_features": resolve_path(args.aug_features or aug_default),
        "cache_dir": resolve_path(args.cache_dir or default_cache_dir(dataset)),
        "splits": resolve_path(
            args.splits
            or REPO_ROOT / "crossvalidationsplits" / f"crossvalidationsplits_{dataset}.csv"
        ),
        "pinfo": resolve_path(args.pinfo or REPO_ROOT / "metadata" / f"pinfo_{dataset}.csv"),
        "output_dir": resolve_path(args.output_dir or DEFAULT_OUTPUT_DIR),
        "output_tag": getattr(args, "output_tag", None) or "",
        "epochs": int(training_value(args.epochs, "epochs", 40)),
        "batch_size": int(training_value(args.batch_size, "batch_size", 16)),
        "lr": float(training_value(args.lr, "lr", 1e-4)),
        "scheduler_step_size": int(training.get("scheduler_step_size", 40)),
        "scheduler_gamma": float(training.get("scheduler_gamma", 1.0)),
        "weight_decay": float(training.get("weight_decay", 0.001)),
        "dropout": float(training_value(args.dropout, "dropout", 0.0)),
        "hidden_dim": training_value(
            getattr(args, "hidden_dim", None), "hidden_dim", None
        ),
        "attn_dim": training_value(args.attn_dim, "attn_dim", None),
        "head_dim": training_value(getattr(args, "head_dim", None), "head_dim", None),
        "seed": int(training_value(args.seed, "seed", 42)),
        "device": args.device,
        "max_splits": None if args.max_splits is None else int(args.max_splits),
        "save_attention": bool(getattr(args, "save_attention", False)),
    }
    if settings["hidden_dim"] is not None:
        settings["hidden_dim"] = int(settings["hidden_dim"])
    if settings["attn_dim"] is not None:
        settings["attn_dim"] = int(settings["attn_dim"])
    if settings["head_dim"] is not None:
        settings["head_dim"] = int(settings["head_dim"])
        if settings["head_dim"] < 1:
            raise SystemExit("head_dim must be positive when set")
    if settings["hidden_dim"] is not None or settings["head_dim"] is not None:
        raise SystemExit(
            "The MIL classifier uses no embedding or post-pooling hidden layer"
        )
    if settings["max_splits"] is not None and settings["max_splits"] < 1:
        raise SystemExit("--max-splits must be at least 1")
    if settings["epochs"] < 1:
        raise SystemExit("epochs must be at least 1")
    if settings["batch_size"] < 1:
        raise SystemExit("batch_size must be at least 1")
    if settings["lr"] <= 0:
        raise SystemExit("lr must be positive")
    if not 0.0 <= settings["dropout"] < 1.0:
        raise SystemExit("dropout must be in [0, 1)")
    if settings["n_components"] is not None and not (
        1 <= settings["n_components"] < settings["token_dim"]
    ):
        raise SystemExit(
            "n_components must be positive and smaller than the token dimension"
        )
    return settings


def load_file(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"Feature file not found: {path}")
    return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)


def normalize_pid(value: object) -> str:
    patient_id = str(value).strip()
    return patient_id[:-2] if patient_id.endswith(".0") else patient_id


def load_pinfo(path: Path) -> dict[str, int]:
    if not path.is_file():
        raise SystemExit(f"pinfo file not found: {path}")
    pinfo = pd.read_csv(path)
    required = {"Patient", "Diagnosis"}
    if not required.issubset(pinfo.columns):
        raise SystemExit(f"pinfo must contain {sorted(required)}: {path}")
    labels = {
        normalize_pid(row["Patient"]): int(row["Diagnosis"]) for _, row in pinfo.iterrows()
    }
    if not set(labels.values()).issubset({0, 1}):
        raise SystemExit("MIL classification requires binary pinfo labels")
    return labels


def attach_pinfo_labels(frame: pd.DataFrame, pinfo: dict[str, int]) -> pd.DataFrame:
    if "patient_id" not in frame.columns:
        raise SystemExit("Feature CSV must contain patient_id")
    output = frame.copy()
    output["patient_id"] = output["patient_id"].map(normalize_pid)
    missing = sorted(set(output["patient_id"]) - set(pinfo))
    if missing:
        raise SystemExit(
            f"Missing pinfo labels for {len(missing)} patients "
            f"(for example {missing[:5]})"
        )
    output["label"] = output["patient_id"].map(pinfo).astype(np.int64)
    return output


def validate_index_frames(original: pd.DataFrame, augmented: pd.DataFrame) -> None:
    required = {"case_id", "patient_id", "file", "augmentation_id", "bag_size", "feature_dim"}
    for name, frame in (("original", original), ("augmented", augmented)):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{name} index CSV missing columns: {missing}")
        if frame["feature_dim"].nunique() != 1 or int(frame["feature_dim"].iloc[0]) != TOKEN_DIM:
            raise ValueError(f"{name} feature_dim must be {TOKEN_DIM}")
        if frame["bag_size"].nunique() != 1:
            raise ValueError(f"{name} index mixes multiple bag_size values")
    if int(original["bag_size"].iloc[0]) != int(augmented["bag_size"].iloc[0]):
        raise ValueError("Original and augmented CSVs have different bag_size")
    augmentation_ids = pd.to_numeric(original["augmentation_id"], errors="coerce")
    if augmentation_ids.isna().any() or (augmentation_ids != 0).any():
        raise ValueError("Original feature CSV must contain only augmentation_id == 0")


def load_worc_splits(path: Path) -> list[tuple[set[str], set[str]]]:
    if not path.is_file():
        raise SystemExit(f"Split file not found: {path}")
    split_frame = pd.read_csv(path)
    fold_ids = sorted(
        {
            int(match.group(1))
            for column in split_frame.columns
            if (match := re.fullmatch(r"(\d+)_train", str(column)))
        }
    )
    if not fold_ids:
        raise SystemExit(f"No '{{i}}_train' columns found in {path}")

    folds: list[tuple[set[str], set[str]]] = []
    for fold_id in fold_ids:
        test_column = f"{fold_id}_test"
        if test_column not in split_frame.columns:
            raise SystemExit(f"Missing {test_column} in {path}")
        train_patients = {
            normalize_pid(value)
            for value in split_frame[f"{fold_id}_train"].dropna()
            if str(value).strip()
        }
        test_patients = {
            normalize_pid(value)
            for value in split_frame[test_column].dropna()
            if str(value).strip()
        }
        overlap = train_patients & test_patients
        if overlap:
            raise ValueError(f"Fold {fold_id} has train/test overlap: {sorted(overlap)[:5]}")
        folds.append((train_patients, test_patients))
    return folds


def select_folds(
    folds: list[tuple[set[str], set[str]]],
    max_splits: int | None,
) -> list[tuple[set[str], set[str]]]:
    if max_splits is None:
        return folds
    if max_splits < 1:
        raise SystemExit("--max-splits must be at least 1")
    return folds[:max_splits]


def lesion_keys(frame: pd.DataFrame) -> np.ndarray:
    if "case_id" in frame.columns:
        return frame["case_id"].map(lambda value: str(value).strip()).to_numpy()
    return frame["patient_id"].astype(str).to_numpy()


def load_bag(cache_dir: Path, file_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    path = cache_dir / file_name
    if not path.is_file():
        raise FileNotFoundError(f"Missing bag file: {path}")
    entry = torch.load(path, map_location="cpu", weights_only=True)
    tokens = entry["tokens"].float()
    if "mask" in entry:
        mask = entry["mask"].bool()
    else:
        mask = tokens.abs().sum(dim=-1) > 0
    if tokens.ndim != 2 or mask.ndim != 1 or mask.shape[0] != tokens.shape[0]:
        raise ValueError(f"Invalid bag shapes in {path}: tokens={tuple(tokens.shape)}")
    return tokens, mask


def group_cached_bags(
    frame: pd.DataFrame,
    cache_dir: Path,
) -> list[tuple[list[tuple[torch.Tensor, torch.Tensor]], float, str]]:
    """Group K cached bags, label, and patient id per unique lesion."""
    if "patient_id" not in frame.columns or "label" not in frame.columns:
        raise ValueError("frame must contain patient_id and label")
    if "file" not in frame.columns:
        raise ValueError("frame must contain file")
    if len(frame) < 1:
        raise ValueError("Cached bag grouping requires at least one row")

    keys = lesion_keys(frame)
    labels = frame["label"].to_numpy()
    patients = frame["patient_id"].to_numpy(dtype=str)
    files = frame["file"].astype(str).to_numpy()
    _, first_index, inverse = np.unique(keys, return_index=True, return_inverse=True)
    groups: list[tuple[list[tuple[torch.Tensor, torch.Tensor]], float, str]] = []
    for group_id in np.argsort(first_index):
        indices = np.flatnonzero(inverse == group_id)
        group_labels = labels[indices]
        group_patients = patients[indices]
        if np.unique(group_labels).size != 1:
            raise ValueError(f"Inconsistent labels for lesion {keys[indices[0]]!r}")
        if np.unique(group_patients).size != 1:
            raise ValueError(f"Inconsistent patient_id for lesion {keys[indices[0]]!r}")
        bags = [load_bag(cache_dir, files[index]) for index in indices]
        bag_sizes = {int(tokens.shape[0]) for tokens, _ in bags}
        if len(bag_sizes) != 1:
            raise ValueError(f"Mixed bag sizes for lesion {keys[indices[0]]!r}: {bag_sizes}")
        groups.append((bags, float(group_labels[0]), str(group_patients[0])))
    return groups


class CachedBagDataset(Dataset):
    """One training example per lesion; each access samples one of K bags."""

    def __init__(
        self,
        groups: list[tuple[list[tuple[torch.Tensor, torch.Tensor]], float, str]],
        generator: torch.Generator | None = None,
    ):
        if not groups:
            raise ValueError("CachedBagDataset requires at least one lesion")
        self.bags = [bags for bags, _, _ in groups]
        self.labels = torch.tensor([label for _, label, _ in groups], dtype=torch.float32)
        patients = np.array([patient for _, _, patient in groups], dtype=str)
        self.weights = torch.from_numpy(patient_balanced_weights(patients))
        self.generator = generator

    def __len__(self) -> int:
        return len(self.bags)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bags = self.bags[index]
        if len(bags) == 1:
            bag_index = 0
        else:
            bag_index = int(
                torch.randint(len(bags), (1,), generator=self.generator).item()
            )
        tokens, mask = bags[bag_index]
        return tokens, mask, self.labels[index], self.weights[index]


def collate_bags(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = torch.stack([item[0] for item in batch], dim=0)
    masks = torch.stack([item[1] for item in batch], dim=0)
    labels = torch.stack([item[2] for item in batch], dim=0)
    weights = torch.stack([item[3] for item in batch], dim=0)
    return tokens, masks, labels, weights


def make_cached_bag_loader(
    groups: list[tuple[list[tuple[torch.Tensor, torch.Tensor]], float, str]],
    batch_size: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        CachedBagDataset(groups, generator=generator),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate_bags,
    )


def patient_balanced_weights(patient_ids: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(patient_ids, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return (weights / weights.mean()).astype(np.float32)


def channel_statistics(
    groups: list[tuple[list[tuple[torch.Tensor, torch.Tensor]], float, str]],
) -> tuple[np.ndarray, np.ndarray]:
    """Mean/std over all valid tokens in every cached bag of the training groups."""
    chunks: list[np.ndarray] = []
    for bags, _, _ in groups:
        for tokens, mask in bags:
            valid = tokens[mask.bool()].numpy().astype(np.float64, copy=False)
            if valid.size:
                chunks.append(valid)
    if not chunks:
        raise ValueError("No valid tokens available to fit normalization")
    stacked = np.concatenate(chunks, axis=0)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = stacked.std(axis=0).astype(np.float32)
    std = np.maximum(std, 1e-6)
    return mean, std


def _safe_rate(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return float("nan")
    return float(numerator) / float(denominator)


def binary_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = DECISION_THRESHOLD,
) -> dict[str, float]:
    labels = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(y_score, dtype=np.float64)
    predicted = (scores >= threshold).astype(np.int64)
    true_negatives, false_positives, false_negatives, true_positives = confusion_matrix(
        labels, predicted, labels=[0, 1]
    ).ravel()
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


def metrics_from_patient_predictions(predictions: pd.DataFrame) -> dict[str, float]:
    return binary_classification_metrics(
        predictions["label"].to_numpy(dtype=np.int64),
        predictions["probability"].to_numpy(dtype=np.float64),
    )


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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    weighted_loss = 0.0
    total_weight = 0.0
    for tokens, masks, labels, weights in loader:
        tokens = tokens.to(device)
        masks = masks.to(device)
        labels = labels.to(device)
        weights = weights.to(device)
        optimizer.zero_grad()
        losses = criterion(model(tokens, masks), labels)
        loss = (losses * weights).sum() / weights.sum()
        loss.backward()
        optimizer.step()
        weighted_loss += float((losses.detach() * weights).sum().item())
        total_weight += float(weights.sum().item())
    return weighted_loss / total_weight


@torch.inference_mode()
def predict(
    model: nn.Module,
    groups: list[tuple[list[tuple[torch.Tensor, torch.Tensor]], float, str]],
    batch_size: int,
    device: torch.device,
    return_attention: bool = False,
    case_ids: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Predict using the first cached bag of each lesion group."""
    model.eval()
    tokens_list = []
    masks_list = []
    labels = []
    patients = []
    for bags, label, patient in groups:
        tokens, mask = bags[0]
        tokens_list.append(tokens)
        masks_list.append(mask)
        labels.append(label)
        patients.append(patient)

    probabilities: list[np.ndarray] = []
    attention_chunks: list[np.ndarray] = []
    for start in range(0, len(tokens_list), batch_size):
        batch_tokens = torch.stack(tokens_list[start : start + batch_size]).to(device)
        batch_masks = torch.stack(masks_list[start : start + batch_size]).to(device)
        if return_attention:
            logits, attention = model(batch_tokens, batch_masks, return_attention=True)
            attention_chunks.append(attention.cpu().numpy())
        else:
            logits = model(batch_tokens, batch_masks)
        probabilities.append(torch.sigmoid(logits).cpu().numpy())

    probs = np.concatenate(probabilities).astype(np.float64, copy=False)
    attention_out = None if not return_attention else np.concatenate(attention_chunks, axis=0)
    case_out = None if case_ids is None else np.asarray(case_ids, dtype=str)
    return (
        np.asarray(patients, dtype=str),
        np.asarray(labels, dtype=np.float64),
        probs,
        attention_out,
        case_out,
    )


def fit_pca_projection(
    groups: list[tuple[list[tuple[torch.Tensor, torch.Tensor]], float, str]],
    n_components: int,
) -> tuple[StandardScaler, PCA, float]:
    patient_sums: dict[str, np.ndarray] = {}
    patient_counts: dict[str, int] = {}
    for bags, _, patient in groups:
        for tokens, mask in bags:
            valid = tokens[mask.bool()].numpy().astype(np.float64, copy=False)
            if not valid.size:
                continue
            patient_sums[patient] = patient_sums.get(
                patient, np.zeros(valid.shape[1], dtype=np.float64)
            ) + valid.sum(axis=0)
            patient_counts[patient] = patient_counts.get(patient, 0) + len(valid)
    if not patient_sums:
        raise ValueError("No valid training tokens available to fit PCA")
    patient_means = np.stack(
        [
            patient_sums[patient] / patient_counts[patient]
            for patient in sorted(patient_sums)
        ]
    )
    if n_components >= len(patient_means):
        raise ValueError(
            f"PCA components ({n_components}) must be smaller than the number "
            f"of training patients ({len(patient_means)})"
        )
    scaler = StandardScaler()
    standardized_means = scaler.fit_transform(patient_means)
    pca = PCA(n_components=n_components, svd_solver="full")
    pca.fit(standardized_means)
    return scaler, pca, float(pca.explained_variance_ratio_.sum())


def transform_cached_bags(
    groups: list[tuple[list[tuple[torch.Tensor, torch.Tensor]], float, str]],
    scaler: StandardScaler,
    pca: PCA,
) -> list[tuple[list[tuple[torch.Tensor, torch.Tensor]], float, str]]:
    transformed_groups = []
    for bags, label, patient in groups:
        transformed_bags = []
        for tokens, mask in bags:
            transformed = torch.zeros(
                (tokens.shape[0], pca.n_components_), dtype=torch.float32
            )
            valid = mask.bool()
            if valid.any():
                features = tokens[valid].numpy().astype(np.float64, copy=False)
                projected = pca.transform(scaler.transform(features)).astype(
                    np.float32
                )
                transformed[valid] = torch.from_numpy(projected)
            transformed_bags.append((transformed, mask))
        transformed_groups.append((transformed_bags, label, patient))
    return transformed_groups


def run_split(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    cache_dir: Path,
    settings: dict[str, Any],
    fold_seed: int,
) -> tuple[float, float, pd.DataFrame, dict[str, float], dict[str, Any] | None]:
    seed_everything(fold_seed)
    train_groups = group_cached_bags(train_frame, cache_dir)
    test_groups = group_cached_bags(test_frame, cache_dir)
    n_components = settings.get("n_components")
    pca_explained_variance: float | None = None
    if n_components is not None:
        scaler, pca, pca_explained_variance = fit_pca_projection(
            train_groups, int(n_components)
        )
        train_groups = transform_cached_bags(train_groups, scaler, pca)
        test_groups = transform_cached_bags(test_groups, scaler, pca)
    # Align case ids with group_cached_bags ordering (first-occurrence order).
    keys = lesion_keys(test_frame)
    _, first_index, _inverse = np.unique(keys, return_index=True, return_inverse=True)
    test_case_ids = [str(keys[first_index[group_id]]) for group_id in np.argsort(first_index)]
    mean, std = channel_statistics(train_groups)
    loader = make_cached_bag_loader(
        train_groups,
        batch_size=int(settings["batch_size"]),
        seed=fold_seed,
    )
    device = torch.device(settings["device"])
    model = GatedAttentionPooling(
        in_dim=(
            int(n_components)
            if n_components is not None
            else int(settings["token_dim"])
        ),
        hidden_dim=settings.get("hidden_dim"),
        attn_dim=settings.get("attn_dim"),
        head_dim=settings.get("head_dim"),
        dropout=float(settings.get("dropout", 0.0)),
    ).to(device)
    model.set_normalization(mean, std)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
    )
    scheduler = StepLR(
        optimizer,
        step_size=settings["scheduler_step_size"],
        gamma=settings["scheduler_gamma"],
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(settings["epochs"]):
        train_epoch(model, loader, optimizer, criterion, device)
        scheduler.step()

    patients, labels, probabilities, attention, case_ids = predict(
        model,
        test_groups,
        settings["batch_size"],
        device,
        return_attention=bool(settings.get("save_attention")),
        case_ids=test_case_ids,
    )
    patient_predictions = aggregate_patient_predictions(patients, labels, probabilities)
    metrics = metrics_from_patient_predictions(patient_predictions)
    if pca_explained_variance is not None:
        metrics["pca_explained_variance"] = pca_explained_variance
    attention_payload = None
    if attention is not None:
        attention_payload = {
            "attention": attention,
            "case_id": case_ids,
            "patient_id": patients,
            "label": labels,
            "probability": probabilities,
        }
    return metrics["auc"], metrics["ap"], patient_predictions, metrics, attention_payload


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


def main() -> None:
    args = parse_args()
    settings = build_settings(args)
    device = torch.device(settings["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")

    pinfo = load_pinfo(settings["pinfo"])
    original = attach_pinfo_labels(load_file(settings["orig_features"]), pinfo)
    if settings["aug_features"].is_file():
        augmented = attach_pinfo_labels(load_file(settings["aug_features"]), pinfo)
    else:
        # Fall back to originals only when no augmented index exists.
        augmented = original.copy()
    validate_index_frames(original, augmented)
    bag_size = int(original["bag_size"].iloc[0])
    settings["bag_size"] = bag_size

    meta_path = FEATURES_DIR / f"{settings['dataset']}_mil_bag_meta.json"
    if meta_path.is_file():
        bag_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        bag_meta = {"bag_size": bag_size}

    print(f"Dataset:        {settings['dataset']}")
    print(f"Bag size:      {bag_size}")
    print(
        f"Token dim:      {settings['token_dim']}"
        + (
            f" -> PCA {settings['n_components']}"
            if settings["n_components"] is not None
            else ""
        )
    )
    print(f"Config:         {settings['config']}")
    print(f"Device:         {device}")
    print(f"Original:       {settings['orig_features']}")
    print(f"Augmented:      {settings['aug_features']}")
    print(f"Cache:          {settings['cache_dir']}")
    print(f"Splits:         {settings['splits']}")
    print(f"Labels:         {settings['pinfo']}")
    print(f"Output:         {settings['output_dir']}")
    print(
        f"Training: epochs={settings['epochs']} "
        f"batch_size={settings['batch_size']} lr={settings['lr']} "
        f"step={settings['scheduler_step_size']} "
        f"gamma={settings['scheduler_gamma']} "
        f"weight_decay={settings['weight_decay']} "
        f"dropout={settings['dropout']} "
        f"hidden_dim={settings['hidden_dim']} "
        f"attn_dim={settings['attn_dim']} "
        f"head_dim={settings['head_dim']} "
        f"seed={settings['seed']}"
    )

    folds = select_folds(load_worc_splits(settings["splits"]), settings["max_splits"])
    print(f"Running splits: {len(folds)}")

    per_split_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    for split_index, (train_patients, test_patients) in enumerate(folds):
        train_frame = augmented[augmented["patient_id"].isin(train_patients)].copy()
        test_frame = original[original["patient_id"].isin(test_patients)].copy()
        if train_frame.empty or test_frame.empty:
            raise RuntimeError(f"Split {split_index:02d} has empty training or test data")
        auc, ap, predictions, metrics, attention_payload = run_split(
            train_frame,
            test_frame,
            settings["cache_dir"],
            settings,
            fold_seed=settings["seed"] + split_index,
        )
        predictions.insert(0, "split", split_index)
        prediction_frames.append(predictions)
        per_split_rows.append(
            {
                "split": split_index,
                "bag_size": bag_size,
                "n_train_rows": len(train_frame),
                "n_test_rows": len(test_frame),
                "n_train_patients": train_frame["patient_id"].nunique(),
                "n_test_patients": test_frame["patient_id"].nunique(),
                "auroc": auc,
                **metrics,
            }
        )
        if attention_payload is not None:
            attention_path = (
                settings["output_dir"]
                / f"{output_prefix(settings)}_attention_split{split_index:02d}.npz"
            )
            settings["output_dir"].mkdir(parents=True, exist_ok=True)
            np.savez_compressed(attention_path, **attention_payload)
            print(f"Wrote {attention_path}")
        print(
            f"Split {split_index:02d}: AUROC={auc:.4f} AP={ap:.4f} "
            f"BCA={metrics['bca']:.4f} "
            f"({train_frame['patient_id'].nunique()} train / "
            f"{test_frame['patient_id'].nunique()} test patients)"
        )

    per_split = pd.DataFrame(per_split_rows)
    summary = metric_summary(per_split)
    summary.insert(0, "bag_size", bag_size)
    patient_predictions = pd.concat(prediction_frames, ignore_index=True)
    output_dir = settings["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_prefix(settings)
    per_split_path = output_dir / f"{prefix}_cv_per_split.csv"
    summary_path = output_dir / f"{prefix}_cv_summary.csv"
    predictions_path = output_dir / f"{prefix}_cv_patient_predictions.csv"
    settings_path = output_dir / f"{prefix}_run_settings.json"
    per_split.to_csv(per_split_path, index=False)
    summary.to_csv(summary_path, index=False)
    patient_predictions.to_csv(predictions_path, index=False)
    settings_path.write_text(
        json.dumps(
            {
                **{k: (str(v) if isinstance(v, Path) else v) for k, v in settings.items()},
                "bag_meta": bag_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n--- Summary across splits ---")
    print(f"bag_size: {bag_size}")
    for _, row in summary.iterrows():
        print(
            f"{row['metric']} 95%: {row['mean']:.4f} "
            f"({row['ci_95_lower']:.4f}-{row['ci_95_upper']:.4f}); "
            f"mean ± SD {row['mean']:.4f} ± {row['std']:.4f}"
        )
    print(f"Wrote {per_split_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {predictions_path}")


if __name__ == "__main__":
    main()
