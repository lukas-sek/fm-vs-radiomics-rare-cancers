#!/usr/bin/env python
"""Run WORC AutoML on nnFoundation features (nncnn / nnvit).

Uses augmented features for training and original features for testing.
Disables all WORC feature-selection methods. Writes a pastperformance-
style JSON per split plus one aggregate summary over all selected splits.

Requires a separate environment with WORC (e.g. ``pip install "WORC==3.6.3"``).
Do not install WORC into the main project venv.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import tempfile
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEATURE_DIRECTORY = REPO_ROOT / "Results" / "nnFoundation" / "Features"
DEFAULT_SPLIT_DIRECTORY = REPO_ROOT / "crossvalidationsplits"
DEFAULT_METADATA_DIRECTORY = REPO_ROOT / "metadata"
DEFAULT_OUTPUT_DIRECTORY = (
    REPO_ROOT / "Results" / "nnFoundation" / "nnFoundation-WORC"
)
DEFAULT_MAX_SPLITS = 5
VALID_DATASETS = ("Lipo", "Desmoid", "GIST", "Liver", "CRLM", "Melanoma")
VALID_BACKBONES = ("nncnn", "nnvit")
CT_DATASETS = ("HN", "GIST", "CRLM", "Melanoma")
MRI_DATASETS = ("Lipo", "Desmoid", "Liver")
LABEL_NAME = "Diagnosis"
KNOWN_METADATA_COLUMNS = {
    "case_id",
    "segmentation_label",
    "component_id",
    "component_voxels",
    "center_x",
    "center_y",
    "center_z",
    "augmentation_id",
    "augmentation_type",
    "augmentation_seed",
    "dataset",
    "patient_id",
    "lesion_id",
    "label",
    "mask_source",
    "source_image_path",
    "source_mask_path",
}
# Custom feature_* labels are not PREDICT groups; disable all feature selection.
FEATURE_SELECTION_OVERRIDES = {
    "GroupwiseSearch": "False",
    "Variance": "0.0",
    "SelectFromModel": "0.0",
    "UsePCA": "0.0",
    "StatisticalTestUse": "0.0",
    "ReliefUse": "0.0",
    "RFE": "0.0",
}
STATISTIC_MEAN_PATTERN = re.compile(
    r"^\s*(?P<mean>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
)


@dataclass(frozen=True)
class FeatureRecord:
    """A single feature vector and its WORC sample identity."""

    sample_id: str
    patient_id: str
    lesion_id: str
    label: int
    feature_file: Path


@dataclass(frozen=True)
class PatientSplit:
    """Patient membership for one published outer split."""

    number: int
    train_patients: tuple[str, ...]
    test_patients: tuple[str, ...]


def _safe_id(value: object) -> str:
    """Return a filesystem-safe, non-empty identifier."""
    identifier = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    if not identifier:
        raise ValueError(f"Cannot create an identifier from {value!r}.")
    return identifier


def parse_patient_id(case_id: object, patient_id: object | None = None) -> str:
    """Return the WORC patient ID from an explicit column or case_id."""
    if patient_id is not None and not (isinstance(patient_id, float) and np.isnan(patient_id)):
        text = str(patient_id).strip()
        if text:
            return text
    match = re.match(r"^([A-Za-z]+-\d+)", str(case_id))
    if not match:
        raise ValueError(f"Cannot parse patient ID from case_id {case_id!r}.")
    return match.group(1)


def feature_selection_overrides() -> dict[str, str]:
    """Return WORC Featsel overrides with every feature-selection method disabled."""
    return dict(FEATURE_SELECTION_OVERRIDES)


def resolve_feature_files(
    feature_directory: Path, dataset: str, backbone: str
) -> tuple[Path, Path]:
    """Resolve original and augmented nnFoundation CSV paths."""
    if dataset not in VALID_DATASETS:
        raise ValueError(
            f"Unknown dataset {dataset!r}; expected one of {VALID_DATASETS}."
        )
    if backbone not in VALID_BACKBONES:
        raise ValueError(
            f"Unknown backbone {backbone!r}; expected one of {VALID_BACKBONES}."
        )
    original = feature_directory / f"{dataset}_{backbone}_features.csv"
    augmented = feature_directory / f"{dataset}_{backbone}_augmented_features.csv"
    return original, augmented


def load_pinfo_labels(metadata_directory: Path, dataset: str) -> dict[str, int]:
    """Load official WORC patient labels from metadata/pinfo_{dataset}.csv."""
    if dataset not in VALID_DATASETS:
        raise ValueError(
            f"Unknown dataset {dataset!r}; expected one of {VALID_DATASETS}."
        )
    pinfo_file = Path(metadata_directory) / f"pinfo_{dataset}.csv"
    if not pinfo_file.is_file():
        raise FileNotFoundError(f"WORC pinfo file does not exist: {pinfo_file}")
    table = pd.read_csv(pinfo_file)
    if "Patient" not in table.columns or "Diagnosis" not in table.columns:
        raise ValueError(f"{pinfo_file} must contain Patient and Diagnosis columns.")
    labels = pd.to_numeric(table["Diagnosis"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError(f"{pinfo_file} contains labels other than 0 and 1.")
    mapping = {
        str(patient).strip(): int(label)
        for patient, label in zip(table["Patient"], labels)
    }
    if len(mapping) != len(table):
        raise ValueError(f"{pinfo_file} contains duplicate Patient IDs.")
    return mapping


def apply_pinfo_labels(table: pd.DataFrame, pinfo_labels: dict[str, int]) -> pd.DataFrame:
    """Override feature-row labels with official WORC patient Diagnosis values."""
    missing = sorted(set(table["patient_id"].astype(str)) - set(pinfo_labels))
    if missing:
        raise ValueError(
            "Feature table has patients missing from WORC pinfo labels: "
            f"{missing[:5]}."
        )
    table = table.copy()
    table["label"] = [pinfo_labels[str(patient)] for patient in table["patient_id"]]
    return table


def load_feature_table(csv_file: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load an nnFoundation CSV and validate feature columns and values."""
    if not csv_file.is_file():
        raise FileNotFoundError(f"Feature file does not exist: {csv_file}")

    table = pd.read_csv(csv_file)
    if "case_id" not in table.columns and "patient_id" not in table.columns:
        raise ValueError(f"{csv_file} is missing case_id and patient_id columns.")
    if "label" not in table.columns:
        raise ValueError(f"{csv_file} is missing required column: label.")
    if table.empty:
        raise ValueError(f"{csv_file} contains no samples.")

    feature_columns = [
        column for column in table.columns if str(column).startswith("feature_")
    ]
    if not feature_columns:
        raise ValueError(f"{csv_file} does not contain any feature_* columns.")

    unexpected = set(table.columns).difference(KNOWN_METADATA_COLUMNS, feature_columns)
    if unexpected:
        raise ValueError(
            f"{csv_file} contains unsupported columns: {sorted(unexpected)}."
        )

    if "patient_id" not in table.columns:
        table["patient_id"] = [
            parse_patient_id(case_id) for case_id in table["case_id"]
        ]
    else:
        table["patient_id"] = [
            parse_patient_id(
                row["case_id"] if "case_id" in table.columns else row["patient_id"],
                row["patient_id"],
            )
            for _, row in table.iterrows()
        ]

    if "lesion_id" not in table.columns:
        if "case_id" not in table.columns:
            raise ValueError(f"{csv_file} is missing lesion_id and case_id.")
        table["lesion_id"] = [
            str(case_id).split("--")[1] if "--" in str(case_id) else str(index)
            for index, case_id in enumerate(table["case_id"])
        ]

    if table[["patient_id", "lesion_id", "label"]].isna().any().any():
        raise ValueError(f"{csv_file} contains missing patient, lesion, or label values.")

    labels = pd.to_numeric(table["label"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError(f"{csv_file} contains labels other than 0 and 1.")
    table["label"] = labels.astype(int)
    table["lesion_id"] = table["lesion_id"].astype(str)

    if "component_id" not in table.columns:
        table["component_id"] = 1
    else:
        components = pd.to_numeric(table["component_id"], errors="raise")
        if components.isna().any():
            raise ValueError(f"{csv_file} contains missing component_id values.")
        table["component_id"] = components.astype(int)

    feature_values = table[feature_columns].apply(pd.to_numeric, errors="coerce")
    invalid = ~np.isfinite(feature_values.to_numpy(dtype=float))
    if invalid.any():
        row, column = np.argwhere(invalid)[0]
        raise ValueError(
            f"{csv_file} contains a non-finite feature at row {row + 2}, "
            f"column {feature_columns[column]}."
        )
    table.loc[:, feature_columns] = feature_values
    return table, feature_columns


def instance_key_columns() -> list[str]:
    """Columns that uniquely identify one feature instance (lesion component)."""
    return ["patient_id", "lesion_id", "component_id"]


def validate_feature_tables(
    original: pd.DataFrame,
    augmented: pd.DataFrame,
    original_columns: Sequence[str],
    augmented_columns: Sequence[str],
) -> None:
    """Validate compatibility and label consistency between both feature sets."""
    if list(original_columns) != list(augmented_columns):
        raise ValueError("Original and augmented feature schemas do not match.")

    key_columns = instance_key_columns()
    if original.duplicated(key_columns).any():
        raise ValueError(
            "Original features must contain exactly one row per lesion component."
        )

    original_keys = set(map(tuple, original[key_columns].to_numpy()))
    augmented_keys = set(map(tuple, augmented[key_columns].to_numpy()))
    if original_keys != augmented_keys:
        missing_augmented = sorted(original_keys - augmented_keys)
        missing_original = sorted(augmented_keys - original_keys)
        raise ValueError(
            "Original and augmented lesion sets differ. "
            f"Missing augmented: {missing_augmented[:5]}; "
            f"missing original: {missing_original[:5]}."
        )

    combined = pd.concat(
        [
            original[key_columns + ["label"]],
            augmented[key_columns + ["label"]],
        ],
        ignore_index=True,
    )
    inconsistent = combined.groupby(key_columns, sort=False)["label"].nunique()
    if (inconsistent > 1).any():
        bad_keys = inconsistent[inconsistent > 1].index.tolist()
        raise ValueError(f"Inconsistent labels for lesions: {bad_keys[:5]}.")


def write_worc_feature_file(
    output_file: Path, feature_values: Sequence[float], feature_labels: Sequence[str]
) -> None:
    """Write one feature vector in the HDF5 structure expected by WORC."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    feature_series = pd.Series(
        [list(feature_values), list(feature_labels)],
        index=["feature_values", "feature_labels"],
        name="Image features",
    )
    try:
        feature_series.to_hdf(output_file, key="image_features", mode="w")
    except ImportError as exc:
        raise RuntimeError(
            "Writing WORC feature files requires PyTables. Install WORC and its "
            "dependencies in the environment used to run this script."
        ) from exc


def convert_table(
    table: pd.DataFrame,
    feature_columns: Sequence[str],
    output_directory: Path,
    *,
    augmented: bool,
    overwrite: bool = False,
) -> list[FeatureRecord]:
    """Convert all rows in one nnFoundation table to WORC feature files."""
    output_directory.mkdir(parents=True, exist_ok=True)

    records: list[FeatureRecord] = []
    sample_ids: set[str] = set()
    # Keep patient ID as prefix (WORC patient-level labels) with a compact suffix
    # so fastr command lines stay under OS ARG_MAX.
    per_patient_index: dict[str, int] = {}

    for _, row in table.iterrows():
        patient_id = str(row["patient_id"])
        lesion_id = str(row["lesion_id"])
        serial = per_patient_index.get(patient_id, 0)
        per_patient_index[patient_id] = serial + 1
        # Example: Lipo-073_a0003 or Lipo-073_o0000
        kind = "a" if augmented else "o"
        sample_id = f"{_safe_id(patient_id)}_{kind}{serial:04d}"
        if sample_id in sample_ids:
            raise ValueError(f"Generated duplicate sample ID: {sample_id}")
        sample_ids.add(sample_id)

        feature_file = output_directory / f"{sample_id}.hdf5"
        if overwrite or not feature_file.is_file():
            write_worc_feature_file(
                feature_file,
                row[list(feature_columns)].to_numpy(dtype=float),
                feature_columns,
            )
        records.append(
            FeatureRecord(
                sample_id=sample_id,
                patient_id=patient_id,
                lesion_id=lesion_id,
                label=int(row["label"]),
                feature_file=feature_file.resolve(),
            )
        )
    return records


def prepare_feature_cache(
    feature_directory: Path,
    dataset: str,
    backbone: str,
    cache_directory: Path,
    *,
    metadata_directory: Path = DEFAULT_METADATA_DIRECTORY,
    rebuild: bool = False,
) -> tuple[list[FeatureRecord], list[FeatureRecord]]:
    """Validate both source CSVs and create reusable WORC HDF5 features."""
    original_path, augmented_path = resolve_feature_files(
        feature_directory, dataset, backbone
    )
    original, original_columns = load_feature_table(original_path)
    augmented, augmented_columns = load_feature_table(augmented_path)
    pinfo_labels = load_pinfo_labels(metadata_directory, dataset)
    original = apply_pinfo_labels(original, pinfo_labels)
    augmented = apply_pinfo_labels(augmented, pinfo_labels)
    validate_feature_tables(
        original, augmented, original_columns, augmented_columns
    )

    original_records = convert_table(
        original,
        original_columns,
        cache_directory / "original",
        augmented=False,
        overwrite=rebuild,
    )
    augmented_records = convert_table(
        augmented,
        augmented_columns,
        cache_directory / "augmented",
        augmented=True,
        overwrite=rebuild,
    )
    return original_records, augmented_records


def load_patient_splits(split_file: Path) -> list[PatientSplit]:
    """Read the paired N_train/N_test columns in a WORC split CSV."""
    if not split_file.is_file():
        raise FileNotFoundError(f"Split file does not exist: {split_file}")
    table = pd.read_csv(split_file, index_col=0)
    split_numbers: set[int] = set()
    for column in table.columns:
        match = re.fullmatch(r"(\d+)_(train|test)", str(column))
        if not match:
            raise ValueError(f"Unexpected split column: {column}")
        split_numbers.add(int(match.group(1)))

    splits: list[PatientSplit] = []
    for number in sorted(split_numbers):
        train_column = f"{number}_train"
        test_column = f"{number}_test"
        if train_column not in table or test_column not in table:
            raise ValueError(f"Split {number} is missing a train or test column.")
        train = tuple(table[train_column].dropna().astype(str))
        test = tuple(table[test_column].dropna().astype(str))
        if not train or not test:
            raise ValueError(f"Split {number} has an empty train or test set.")
        if len(train) != len(set(train)) or len(test) != len(set(test)):
            raise ValueError(f"Split {number} contains duplicate patient IDs.")
        overlap = set(train).intersection(test)
        if overlap:
            raise ValueError(
                f"Split {number} has patients in train and test: {sorted(overlap)}."
            )
        splits.append(PatientSplit(number, train, test))
    return splits


def _select_records(
    records: Iterable[FeatureRecord], patient_ids: Sequence[str]
) -> list[FeatureRecord]:
    selected_patients = set(patient_ids)
    selected = [record for record in records if record.patient_id in selected_patients]
    found_patients = {record.patient_id for record in selected}
    missing = selected_patients - found_patients
    if missing:
        raise ValueError(f"No features found for patients: {sorted(missing)}.")
    return selected


def write_label_file(records: Sequence[FeatureRecord], output_file: Path) -> Path:
    """Write one label per patient so WORC groups that patient's samples."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    patient_labels: dict[str, int] = {}
    for record in records:
        previous = patient_labels.setdefault(record.patient_id, record.label)
        if previous != record.label:
            raise ValueError(f"Inconsistent labels for patient {record.patient_id}.")
    labels = pd.DataFrame(
        {
            "Patient": list(patient_labels),
            LABEL_NAME: list(patient_labels.values()),
        }
    )
    labels.to_csv(output_file, index=False)
    return output_file.resolve()


def materialize_split(
    split: PatientSplit,
    augmented_records: Sequence[FeatureRecord],
    original_records: Sequence[FeatureRecord],
    split_directory: Path,
) -> tuple[dict[str, str], dict[str, str], Path, Path]:
    """Create WORC sources for augmented training and original testing."""
    training = _select_records(augmented_records, split.train_patients)
    testing = _select_records(original_records, split.test_patients)
    train_patients = {record.patient_id for record in training}
    test_patients = {record.patient_id for record in testing}
    if train_patients.intersection(test_patients):
        raise ValueError(f"Patient leakage detected in split {split.number}.")

    train_features = {
        record.sample_id: str(record.feature_file) for record in training
    }
    test_features = {
        record.sample_id: str(record.feature_file) for record in testing
    }
    split_directory = split_directory / f"split_{split.number:03d}"
    train_labels = write_label_file(training, split_directory / "train_labels.csv")
    test_labels = write_label_file(testing, split_directory / "test_labels.csv")
    return train_features, test_features, train_labels, test_labels


def image_types_for_dataset(dataset: str) -> list[str]:
    """Return WORC image types used for fingerprinting."""
    if dataset in CT_DATASETS:
        return ["CT"]
    if dataset in MRI_DATASETS:
        return ["MRI"]
    raise ValueError(f"No image type configured for dataset {dataset}.")


def parse_statistic_mean(value: object) -> float:
    """Extract the mean from a WORC Statistics string like '0.8 (0.1, 0.9)'."""
    match = STATISTIC_MEAN_PATTERN.match(str(value))
    if not match:
        raise ValueError(f"Cannot parse statistic mean from {value!r}.")
    return float(match.group("mean"))


def mean_and_ci(values: Sequence[float]) -> str:
    """Format mean and 95% CI across split-level metrics."""
    array = np.asarray(list(values), dtype=float)
    mean = float(np.mean(array))
    if len(array) < 2:
        return f"{mean} ({mean}, {mean})"
    std = float(np.std(array, ddof=1))
    half_width = 1.96 * std / np.sqrt(len(array))
    return f"{mean} ({mean - half_width}, {mean + half_width})"


def aggregate_split_statistics(per_split: Sequence[dict]) -> dict[str, str]:
    """Aggregate per-split Statistics into pastperformance-style means and CIs."""
    if not per_split:
        raise ValueError("Cannot summarize an empty list of split performances.")

    metric_names = list(per_split[0]["Statistics"].keys())
    aggregated: dict[str, str] = {}
    for metric in metric_names:
        means = [
            parse_statistic_mean(entry["Statistics"][metric]) for entry in per_split
        ]
        aggregated[metric] = mean_and_ci(means)
    return aggregated


def write_json(path: Path, payload: dict) -> Path:
    """Write a UTF-8 JSON file with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=4, sort_keys=True)
        handle.write("\n")
    return path.resolve()


def run_split(
    split: PatientSplit,
    augmented_records: Sequence[FeatureRecord],
    original_records: Sequence[FeatureRecord],
    cache_directory: Path,
    *,
    dataset: str,
    name_prefix: str,
    coarse: bool,
    add_evaluation: bool,
) -> dict:
    """Run one explicit outer train/test split through BasicWORC."""
    try:
        import fastr  # pyright: ignore[reportMissingImports]
        from WORC import BasicWORC  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise RuntimeError(
            "Running the experiment requires WORC and fastr. Install the WORC "
            "package in the active Python environment."
        ) from exc

    train_features, test_features, train_labels, test_labels = materialize_split(
        split,
        augmented_records,
        original_records,
        cache_directory / "splits",
    )
    experiment_name = f"{name_prefix}_split{split.number:03d}"
    print(
        f"Running {experiment_name}: {len(train_features)} augmented training "
        f"samples, {len(test_features)} original test samples."
    )

    experiment = BasicWORC(experiment_name)
    # Must be set before execute()/build(): thousands of augmented HDF5 paths
    # otherwise exceed OS ARG_MAX ("Argument list too long").
    experiment._worc.WindowsCharacterLimitHack = True
    experiment.binary_classification(coarse=coarse)
    experiment.set_image_types(image_types_for_dataset(dataset))
    experiment.add_config_overrides(
        {
            "CrossValidation": {"fixed_seed": "True"},
            "Featsel": feature_selection_overrides(),
        }
    )
    experiment.features_train.append(train_features)
    experiment.features_test.append(test_features)
    experiment.labels_file_train = str(train_labels)
    experiment.labels_file_test = str(test_labels)
    experiment.predict_labels([LABEL_NAME])
    if add_evaluation:
        experiment.add_evaluation()

    output_directory = Path(fastr.config.mounts["output"]) / f"WORC_{experiment_name}"
    performance_file = output_directory / "performance_all_0.json"
    # WindowsCharacterLimitHack jobs can start before their inputs exist; WORC
    # documents re-running the same experiment name until sinks succeed.
    max_attempts = 3 if add_evaluation else 1
    for attempt in range(1, max_attempts + 1):
        print(f"Executing {experiment_name} (attempt {attempt}/{max_attempts})...")
        experiment.execute()
        if not add_evaluation or performance_file.is_file():
            break
        print(
            f"Performance file missing after attempt {attempt}; "
            "retrying same experiment name so fastr can resume."
        )
    else:
        raise RuntimeError(
            f"No performance file found after split {split.number} "
            f"({max_attempts} attempts): {performance_file}"
        )

    if add_evaluation:
        with performance_file.open(encoding="utf-8") as handle:
            return json.load(handle)
    return {"output_directory": str(output_directory)}


def run_experiment(
    dataset: str,
    backbone: str,
    feature_directory: Path = DEFAULT_FEATURE_DIRECTORY,
    split_directory: Path = DEFAULT_SPLIT_DIRECTORY,
    metadata_directory: Path = DEFAULT_METADATA_DIRECTORY,
    cache_directory: Path | None = None,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    max_splits: int = DEFAULT_MAX_SPLITS,
    *,
    name: str | None = None,
    coarse: bool = False,
    add_evaluation: bool = True,
    rebuild_cache: bool = False,
) -> dict:
    """Run the first max_splits published folds and write performance summaries."""
    if max_splits < 1:
        raise ValueError("--max-splits must be at least 1.")

    feature_directory = Path(feature_directory).resolve()
    split_directory = Path(split_directory).resolve()
    metadata_directory = Path(metadata_directory).resolve()
    output_directory = Path(output_directory).resolve()
    if name is None:
        name = f"nnFoundation_{dataset}_{backbone}"
    if cache_directory is None:
        # Short absolute paths reduce fastr argv size (ARG_MAX).
        cache_directory = Path(tempfile.gettempdir()) / "nf" / f"{dataset}_{backbone}"
    cache_directory = Path(cache_directory).resolve()

    original_records, augmented_records = prepare_feature_cache(
        feature_directory,
        dataset,
        backbone,
        cache_directory,
        metadata_directory=metadata_directory,
        rebuild=rebuild_cache,
    )
    split_file = split_directory / f"crossvalidationsplits_{dataset}.csv"
    available_splits = load_patient_splits(split_file)
    available_by_number = {split.number: split for split in available_splits}
    selected_numbers = [
        number for number in sorted(available_by_number) if number < max_splits
    ]
    if not selected_numbers:
        raise ValueError(
            f"No splits available under max_splits={max_splits} in {split_file}."
        )

    per_split: list[dict] = []
    for number in selected_numbers:
        split_output = output_directory / (
            f"{name}_{dataset}_{backbone}_split{number:03d}_performance.json"
        )
        if split_output.is_file():
            print(f"Skipping split {number}: found existing {split_output}")
            with split_output.open(encoding="utf-8") as handle:
                performance = json.load(handle)
        else:
            performance = run_split(
                available_by_number[number],
                augmented_records,
                original_records,
                cache_directory,
                dataset=dataset,
                name_prefix=name,
                coarse=coarse,
                add_evaluation=add_evaluation,
            )
            write_json(split_output, performance)
        per_split.append(
            {
                "split": number,
                "path": str(split_output),
                "Statistics": performance.get("Statistics", {}),
                "performance": performance,
            }
        )
        statistics = performance.get("Statistics", {})
        summary = ", ".join(f"{key}: {value}" for key, value in statistics.items())
        print(f"Completed split {number}" + (f" ({summary})" if summary else "."))
    summary_payload = {
        "dataset": dataset,
        "backbone": backbone,
        "n_splits": len(per_split),
        "max_splits": max_splits,
        "split_files": [entry["path"] for entry in per_split],
        "per_split": [
            {
                "split": entry["split"],
                "path": entry["path"],
                "Statistics": entry["Statistics"],
            }
            for entry in per_split
        ],
        "Statistics": aggregate_split_statistics(per_split)
        if add_evaluation
        else {},
    }
    summary_path = output_directory / (
        f"{name}_{dataset}_{backbone}_summary_performance.json"
    )
    write_json(summary_path, summary_payload)
    print(f"Wrote summary to {summary_path}")
    return summary_payload


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Run WORC classification with nnFoundation features. Uses augmented "
            "features for training and original features for testing. Disables "
            "all feature selection. Writes per-split and summary "
            "performance JSON files."
        )
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=DEFAULT_FEATURE_DIRECTORY,
        help=f"nnFoundation feature CSVs (default: {DEFAULT_FEATURE_DIRECTORY}).",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=VALID_DATASETS,
        help="WORC database dataset name.",
    )
    parser.add_argument(
        "--backbone",
        required=True,
        choices=VALID_BACKBONES,
        help="nnFoundation backbone used to extract features.",
    )
    parser.add_argument(
        "--max-splits",
        type=int,
        default=DEFAULT_MAX_SPLITS,
        help="Run splits 0 .. max_splits-1 (default: 5).",
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=DEFAULT_SPLIT_DIRECTORY,
        help=f"Directory containing crossvalidationsplits_*.csv (default: {DEFAULT_SPLIT_DIRECTORY}).",
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=DEFAULT_METADATA_DIRECTORY,
        help=(
            "Directory with official WORC pinfo_{dataset}.csv labels "
            f"(default: {DEFAULT_METADATA_DIRECTORY})."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=(
            "HDF5 cache directory "
            f"(default: {Path(tempfile.gettempdir()) / 'nf'}/<dataset>_<backbone>)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help=f"Directory for performance JSON outputs (default: {DEFAULT_OUTPUT_DIRECTORY}).",
    )
    parser.add_argument("--name", default=None)
    parser.add_argument("--coarse", action="store_true")
    parser.add_argument(
        "--no-evaluation", dest="evaluation", action="store_false", default=True
    )
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser


def main() -> None:
    """Parse command-line arguments and run the experiment."""
    args = build_argument_parser().parse_args()
    run_experiment(
        dataset=args.dataset,
        backbone=args.backbone,
        feature_directory=args.feature_dir,
        split_directory=args.split_dir,
        metadata_directory=args.metadata_dir,
        cache_directory=args.cache_dir,
        output_directory=args.output_dir,
        max_splits=args.max_splits,
        name=args.name,
        coarse=args.coarse,
        add_evaluation=args.evaluation,
        rebuild_cache=args.rebuild_cache,
    )


if __name__ == "__main__":
    main()
