"""Find lesions always misclassified across main benchmark methods.

Sources:

* FM MLP / COMET: ``*_cv_patient_predictions.csv`` — always wrong if
  ``(probability >= 0.5) == label`` never holds across CV test appearances
* FMCIB MLP / MLP+PCA: patient prediction files under
  ``Results/fmcib/MLP_Results/``, using the same threshold rule
* WORC radiomics: ``Rankings["Always wrong"]`` in
  ``Results/WORC/pastperformance/WORCDatabase_performance_*_WORC371.json``
* nnFoundation features + WORC algorithm (IDs ``CNN+WORC`` /
  ``VIT+WORC``, not NN finetuning): aggregate
  ``Rankings["Percentages"]`` across the five
  ``Results/nnFoundation/nnFoundation-WORC/*_split*_performance.json``
  files — always wrong if every outer-split appearance has 0% correct

Writes under ``Results/benchmark_summary/``:

* ``always_wrong_per_method.csv``
* ``always_wrong_method_counts.csv``
* ``always_wrong_intersection.csv``

Example:

    python scripts/analyze_always_wrong_patients.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "Results" / "benchmark_summary"
DEFAULT_NNF_WORC_DIR = REPO_ROOT / "Results" / "nnFoundation" / "nnFoundation-WORC"

DATASETS = ("Lipo", "Desmoid", "Liver", "GIST", "CRLM", "Melanoma")

METHOD_SOURCES: dict[str, tuple[str, str]] = {
    "CNN_mlp": (
        "Results/nnFoundation/MLP_Results",
        "{dataset}_nncnn_mlp_cv_patient_predictions.csv",
    ),
    "CNN_mlp_pca": (
        "Results/nnFoundation/MLP_Results",
        "{dataset}_nncnn_mlp_pca_cv_patient_predictions.csv",
    ),
    "ViT_mlp": (
        "Results/nnFoundation/MLP_Results",
        "{dataset}_nnvit_mlp_cv_patient_predictions.csv",
    ),
    "ViT_mlp_pca": (
        "Results/nnFoundation/MLP_Results",
        "{dataset}_nnvit_mlp_pca_cv_patient_predictions.csv",
    ),
    "COMET_slideagg": (
        "Results/COMET/Slideaggregation/MLP_Results",
        "{dataset}_slideagg_full_mlp_cv_patient_predictions.csv",
    ),
    "COMET_slideagg_pca": (
        "Results/COMET/Slideaggregation/MLP_Results",
        "{dataset}_slideagg_full_mlp_pca_cv_patient_predictions.csv",
    ),
    "COMET_MIL": (
        "Results/COMET/MIL/MIL_Results",
        "{dataset}_mil_attnmil_cv_patient_predictions.csv",
    ),
    "COMET_MIL_pca": (
        "Results/COMET/MIL/MIL_Results",
        "{dataset}_mil_pca_attnmil_cv_patient_predictions.csv",
    ),
    "FMCIB_mlp": (
        "Results/fmcib/MLP_Results",
        "{dataset}_mlp_cv_patient_predictions.csv",
    ),
    "FMCIB_mlp_pca": (
        "Results/fmcib/MLP_Results",
        "{dataset}_mlp_pca_cv_patient_predictions.csv",
    ),
    "FMCIB_paper_architecture": (
        "Results/fmcib/paper_architecture",
        "{dataset}_mlp_cv_patient_predictions_adj.csv",
    ),
    "FMCIB_paper_architecture_pca": (
        "Results/fmcib/paper_architecture",
        "{dataset}_mlp_pca_cv_patient_predictions.csv",
    ),
}

NNF_WORC_METHODS: dict[str, str] = {
    "CNN+WORC": "nncnn",
    "VIT+WORC": "nnvit",
}

METHODS = (
    "CNN_mlp",
    "CNN_mlp_pca",
    "ViT_mlp",
    "ViT_mlp_pca",
    "FMCIB_mlp",
    "FMCIB_mlp_pca",
    "FMCIB_paper_architecture",
    "FMCIB_paper_architecture_pca",
    "CNN+WORC",
    "VIT+WORC",
    "COMET_slideagg",
    "COMET_slideagg_pca",
    "COMET_MIL",
    "COMET_MIL_pca",
    "WORC_radiomics",
)
DECISION_THRESHOLD = 0.5

_PCT_RE = re.compile(
    r"^\s*(?P<label>[01](?:\.0)?)\s*:\s*(?P<correct>[-+]?\d*\.?\d+)\s*%\s*$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--worc-dir",
        type=Path,
        default=REPO_ROOT / "Results" / "WORC" / "pastperformance",
    )
    parser.add_argument("--nnf-worc-dir", type=Path, default=DEFAULT_NNF_WORC_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--threshold",
        type=float,
        default=DECISION_THRESHOLD,
        help="Decision threshold for FM patient predictions (default: 0.5).",
    )
    return parser.parse_args()


def parse_percentage(raw: str) -> tuple[int, float]:
    match = _PCT_RE.match(str(raw))
    if match is None:
        raise SystemExit(f"Unparseable Rankings Percentages entry: {raw!r}")
    return int(float(match.group("label"))), float(match.group("correct"))


def always_wrong_from_predictions(
    path: Path, threshold: float
) -> pd.DataFrame:
    """Return patient_id / label rows that are wrong in every test appearance."""
    frame = pd.read_csv(path)
    required = {"patient_id", "label", "probability"}
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"{path} missing columns: {sorted(missing)}")

    work = frame.copy()
    work["correct"] = (
        (work["probability"] >= threshold).astype(int) == work["label"].astype(int)
    ).astype(int)
    grouped = work.groupby("patient_id", as_index=False).agg(
        label=("label", "first"),
        n_correct=("correct", "sum"),
    )
    always_wrong = grouped.loc[grouped["n_correct"] == 0, ["patient_id", "label"]]
    return always_wrong.reset_index(drop=True)


def always_wrong_from_worc(path: Path) -> pd.DataFrame:
    """Return patient_id / label from WORC Rankings['Always wrong']."""
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    try:
        always_wrong = payload["Rankings"]["Always wrong"]
    except KeyError as exc:
        raise SystemExit(f"{path} missing Rankings['Always wrong']") from exc

    rows = [
        {"patient_id": str(patient_id), "label": float(label)}
        for patient_id, label in always_wrong.items()
    ]
    return pd.DataFrame(rows, columns=["patient_id", "label"])


def always_wrong_from_nnf_worc(
    nnf_worc_dir: Path, dataset: str, stem: str
) -> pd.DataFrame:
    """Aggregate Always-wrong across outer splits from nnFoundation-WORC JSONs.

    A patient is always wrong if every outer-split appearance has 0% correct in
    ``Rankings["Percentages"]``.
    """
    pattern = f"nnFoundation_{dataset}_{stem}_{dataset}_{stem}_split*_performance.json"
    paths = sorted(nnf_worc_dir.glob(pattern))
    if not paths:
        raise SystemExit(f"No nnFoundation-WORC split JSONs matching {pattern}")

    correct_rates: dict[str, list[float]] = {}
    labels: dict[str, int] = {}
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        try:
            percentages = payload["Rankings"]["Percentages"]
        except KeyError as exc:
            raise SystemExit(f"{path} missing Rankings['Percentages']") from exc
        for patient_id, raw in percentages.items():
            label, correct = parse_percentage(raw)
            pid = str(patient_id)
            labels[pid] = label
            correct_rates.setdefault(pid, []).append(correct)

    rows = [
        {"patient_id": pid, "label": labels[pid]}
        for pid, rates in correct_rates.items()
        if rates and all(rate == 0.0 for rate in rates)
    ]
    return pd.DataFrame(rows, columns=["patient_id", "label"])


def collect_per_method(
    worc_dir: Path, nnf_worc_dir: Path, threshold: float
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for dataset in DATASETS:
        for method, (rel_dir, name_tmpl) in METHOD_SOURCES.items():
            path = REPO_ROOT / rel_dir / name_tmpl.format(dataset=dataset)
            if not path.is_file():
                raise SystemExit(f"Missing patient predictions: {path}")
            aw = always_wrong_from_predictions(path, threshold=threshold)
            for _, row in aw.iterrows():
                rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "patient_id": str(row["patient_id"]),
                        "label": int(row["label"]),
                    }
                )

        for method, stem in NNF_WORC_METHODS.items():
            aw_ft = always_wrong_from_nnf_worc(nnf_worc_dir, dataset, stem)
            for _, row in aw_ft.iterrows():
                rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "patient_id": str(row["patient_id"]),
                        "label": int(row["label"]),
                    }
                )

        worc_path = worc_dir / f"WORCDatabase_performance_{dataset}_WORC371.json"
        if not worc_path.is_file():
            raise SystemExit(f"Missing WORC performance JSON: {worc_path}")
        aw_worc = always_wrong_from_worc(worc_path)
        for _, row in aw_worc.iterrows():
            rows.append(
                {
                    "dataset": dataset,
                    "method": "WORC_radiomics",
                    "patient_id": str(row["patient_id"]),
                    "label": int(row["label"]),
                }
            )

    frame = pd.DataFrame(rows, columns=["dataset", "method", "patient_id", "label"])
    method_order = {name: i for i, name in enumerate(METHODS)}
    dataset_order = {name: i for i, name in enumerate(DATASETS)}
    frame["_m"] = frame["method"].map(method_order)
    frame["_d"] = frame["dataset"].map(dataset_order)
    frame = (
        frame.sort_values(["_d", "_m", "patient_id"])
        .drop(columns=["_m", "_d"])
        .reset_index(drop=True)
    )
    return frame


def build_method_counts(per_method: pd.DataFrame, n_methods: int) -> pd.DataFrame:
    """Per patient: how many methods mark them always wrong."""
    grouped = (
        per_method.groupby(["dataset", "patient_id"], as_index=False)
        .agg(
            label=("label", "first"),
            n_methods_always_wrong=("method", "nunique"),
            methods=("method", lambda s: ";".join(sorted(s, key=METHODS.index))),
        )
    )
    dataset_order = {name: i for i, name in enumerate(DATASETS)}
    grouped["_d"] = grouped["dataset"].map(dataset_order)
    grouped = (
        grouped.sort_values(
            ["_d", "n_methods_always_wrong", "patient_id"],
            ascending=[True, False, True],
        )
        .drop(columns=["_d"])
        .reset_index(drop=True)
    )
    grouped.attrs["n_methods"] = n_methods
    return grouped


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    per_method = collect_per_method(
        args.worc_dir, args.nnf_worc_dir, threshold=args.threshold
    )
    n_methods = len(METHODS)
    counts = build_method_counts(per_method, n_methods=n_methods)
    intersection = counts.loc[
        counts["n_methods_always_wrong"] == n_methods
    ].reset_index(drop=True)

    per_method_path = output_dir / "always_wrong_per_method.csv"
    counts_path = output_dir / "always_wrong_method_counts.csv"
    intersection_path = output_dir / "always_wrong_intersection.csv"

    per_method.to_csv(per_method_path, index=False)
    counts.to_csv(counts_path, index=False)
    intersection.to_csv(intersection_path, index=False)

    print(f"Wrote {per_method_path.relative_to(REPO_ROOT)} ({len(per_method)} rows)")
    print(f"Wrote {counts_path.relative_to(REPO_ROOT)} ({len(counts)} rows)")
    print(
        f"Wrote {intersection_path.relative_to(REPO_ROOT)} ({len(intersection)} rows)"
    )

    for dataset in DATASETS:
        n_inter = int((intersection["dataset"] == dataset).sum())
        n_per = int((per_method["dataset"] == dataset).sum())
        print(f"{dataset}: per-method rows={n_per}, intersection={n_inter}")


if __name__ == "__main__":
    main()
