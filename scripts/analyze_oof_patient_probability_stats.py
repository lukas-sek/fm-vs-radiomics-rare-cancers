"""Per-patient OOF probability mean and SD from test-set appearances.

Sources:

* FM MLP / COMET: ``*_cv_patient_predictions.csv`` — mean/SD of ``probability``
  over CV folds where the patient was in the test set
* FMCIB MLP / MLP+PCA: ``Results/fmcib/MLP_Results/*_cv_patient_predictions.csv``
* nnFoundation features + WORC algorithm (IDs ``CNN+WORC`` /
  ``VIT+WORC``, not NN finetuning): per outer-split
  ``Rankings["Percentages"]`` entry ``label: correct%`` is converted to an
  estimated class-1 score
  ``p = correct/100`` if label==1 else ``p = 1 - correct/100``, then mean/SD
  over outer-split appearances

WORC radiomics is omitted: the aggregate pastperformance JSON does not store
per-split class scores beyond Always right/wrong summaries.

Writes under ``Results/benchmark_summary/``:

* ``oof_patient_probability_stats.csv``
  columns: dataset, method, patient_id, label, n_oof, prob_mean, prob_std

Example:

    python scripts/analyze_oof_patient_probability_stats.py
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
)

_PCT_RE = re.compile(
    r"^\s*(?P<label>[01](?:\.0)?)\s*:\s*(?P<correct>[-+]?\d*\.?\d+)\s*%\s*$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nnf-worc-dir", type=Path, default=DEFAULT_NNF_WORC_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def parse_percentage(raw: str) -> tuple[int, float]:
    match = _PCT_RE.match(str(raw))
    if match is None:
        raise SystemExit(f"Unparseable Rankings Percentages entry: {raw!r}")
    return int(float(match.group("label"))), float(match.group("correct"))


def class1_score_from_percentage(label: int, correct_pct: float) -> float:
    """Map WORC Percentages to an estimated P(class=1) for one appearance."""
    correct = correct_pct / 100.0
    if label == 1:
        return correct
    return 1.0 - correct


def oof_stats_from_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"patient_id", "label", "probability"}
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"{path} missing columns: {sorted(missing)}")

    return (
        frame.groupby("patient_id", as_index=False)
        .agg(
            label=("label", "first"),
            n_oof=("probability", "size"),
            prob_mean=("probability", "mean"),
            prob_std=("probability", "std"),
        )
    )


def oof_stats_from_nnf_worc(
    nnf_worc_dir: Path, dataset: str, stem: str
) -> pd.DataFrame:
    pattern = f"nnFoundation_{dataset}_{stem}_{dataset}_{stem}_split*_performance.json"
    paths = sorted(nnf_worc_dir.glob(pattern))
    if not paths:
        raise SystemExit(f"No nnFoundation-WORC split JSONs matching {pattern}")

    rows: list[dict[str, object]] = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        try:
            percentages = payload["Rankings"]["Percentages"]
        except KeyError as exc:
            raise SystemExit(f"{path} missing Rankings['Percentages']") from exc
        for patient_id, raw in percentages.items():
            label, correct_pct = parse_percentage(raw)
            rows.append(
                {
                    "patient_id": str(patient_id),
                    "label": label,
                    "probability": class1_score_from_percentage(label, correct_pct),
                }
            )

    frame = pd.DataFrame(rows)
    return (
        frame.groupby("patient_id", as_index=False)
        .agg(
            label=("label", "first"),
            n_oof=("probability", "size"),
            prob_mean=("probability", "mean"),
            prob_std=("probability", "std"),
        )
    )


def collect_oof_stats(nnf_worc_dir: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for dataset in DATASETS:
        for method, (rel_dir, name_tmpl) in METHOD_SOURCES.items():
            path = REPO_ROOT / rel_dir / name_tmpl.format(dataset=dataset)
            if not path.is_file():
                raise SystemExit(f"Missing patient predictions: {path}")
            stats = oof_stats_from_predictions(path)
            stats.insert(0, "method", method)
            stats.insert(0, "dataset", dataset)
            rows.append(stats)

        for method, stem in NNF_WORC_METHODS.items():
            stats_ft = oof_stats_from_nnf_worc(nnf_worc_dir, dataset, stem)
            stats_ft.insert(0, "method", method)
            stats_ft.insert(0, "dataset", dataset)
            rows.append(stats_ft)

    frame = pd.concat(rows, ignore_index=True)
    method_order = {name: i for i, name in enumerate(METHODS)}
    dataset_order = {name: i for i, name in enumerate(DATASETS)}
    frame["_m"] = frame["method"].map(method_order)
    frame["_d"] = frame["dataset"].map(dataset_order)
    frame = (
        frame.sort_values(["_d", "_m", "patient_id"])
        .drop(columns=["_m", "_d"])
        .reset_index(drop=True)
    )
    return frame[
        ["dataset", "method", "patient_id", "label", "n_oof", "prob_mean", "prob_std"]
    ]


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = collect_oof_stats(args.nnf_worc_dir)
    out_path = output_dir / "oof_patient_probability_stats.csv"
    stats.to_csv(out_path, index=False)

    print(f"Wrote {out_path.relative_to(REPO_ROOT)} ({len(stats)} rows)")
    for dataset in DATASETS:
        n = int((stats["dataset"] == dataset).sum())
        n_patients = int(stats.loc[stats["dataset"] == dataset, "patient_id"].nunique())
        print(f"{dataset}: rows={n}, unique patients={n_patients}")


if __name__ == "__main__":
    main()
