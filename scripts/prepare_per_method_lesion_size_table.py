"""Prepare a LaTeX table from per-method lesion-size analysis results."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    REPO_ROOT
    / "Results"
    / "benchmark_summary"
    / "per_method_lesion_size_tests.csv"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "Results"
    / "benchmark_summary"
    / "tab_per_method_lesion_size.tex"
)
FEATURES = ("volume_cm3", "max_extent_mm")
METHOD_LABELS = {
    "CNN_mlp": "CNN (MLP)",
    "CNN_mlp_pca": "CNN (MLP + PCA)",
    "ViT_mlp": "ViT (MLP)",
    "ViT_mlp_pca": "ViT (MLP + PCA)",
    "FMCIB_mlp": "FMCIB (MLP)",
    "FMCIB_mlp_pca": "FMCIB (MLP + PCA)",
    "FMCIB_paper_architecture": "FMCIB (paper architecture)",
    "FMCIB_paper_architecture_pca": "FMCIB (paper architecture + PCA)",
    "CNN+WORC": "CNN + WORC",
    "VIT+WORC": "ViT + WORC",
    "COMET_slideagg": "COMET (slide aggregation)",
    "COMET_slideagg_pca": "COMET (slide aggregation + PCA)",
    "COMET_MIL": "COMET (MIL)",
    "COMET_MIL_pca": "COMET (MIL + PCA)",
}
REQUIRED_COLUMNS = {
    "dataset",
    "method",
    "feature",
    "n_wrong",
    "n_correct",
    "rank_biserial_wrong_greater",
    "p_value",
    "odds_ratio_per_cohort_sd",
    "odds_ratio_ci_lower",
    "odds_ratio_ci_upper",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(text))


def _fmt_number(value: object, *, decimals: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "---"
    if not np.isfinite(number):
        return "---"
    return f"{number:.{decimals}f}"


def _fmt_p(value: object) -> str:
    try:
        p_value = float(value)
    except (TypeError, ValueError):
        return "---"
    if not np.isfinite(p_value):
        return "---"
    if p_value < 0.001:
        return r"\lt 0.001"
    return f"{p_value:.3f}"


def _fmt_odds_ratio(row: pd.Series) -> str:
    odds_ratio = _fmt_number(row["odds_ratio_per_cohort_sd"], decimals=2)
    lower = _fmt_number(row["odds_ratio_ci_lower"], decimals=2)
    upper = _fmt_number(row["odds_ratio_ci_upper"], decimals=2)
    if "---" in {odds_ratio, lower, upper}:
        return r"$\mathrm{OR}={---}$"
    return (
        rf"$\mathrm{{OR}}={odds_ratio}$ (${lower}$--${upper}$)"
    )


def _fmt_size_cell(row: pd.Series) -> str:
    effect = _fmt_number(row["rank_biserial_wrong_greater"], decimals=2)
    p_value = _fmt_p(row["p_value"])
    return (
        rf"$r_{{\mathrm{{rb}}}}={effect}$, {_fmt_odds_ratio(row)}, "
        rf"$p={p_value}$"
    )


def make_latex_table(results: pd.DataFrame) -> str:
    missing = REQUIRED_COLUMNS - set(results.columns)
    if missing:
        raise ValueError(f"Input CSV missing columns: {sorted(missing)}")
    if results.duplicated(["dataset", "method", "feature"]).any():
        raise ValueError("Input CSV has duplicate dataset/method/feature rows")

    unexpected_features = set(results["feature"]) - set(FEATURES)
    if unexpected_features:
        raise ValueError(f"Unexpected lesion-size features: {sorted(unexpected_features)}")

    datasets = results["dataset"].drop_duplicates().tolist()
    methods = results["method"].drop_duplicates().tolist()
    indexed = results.set_index(["dataset", "method", "feature"])

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        (
            r"\caption{Per-method association between lesion size and "
            r"patient-level out-of-fold classification errors. $n_W/n_C$ "
            r"gives incorrect/correct patient counts. Cells report the "
            r"rank-biserial effect size, the odds ratio for misclassification "
            r"per one within-cohort standard deviation of log lesion size "
            r"(univariable logistic model, 95\% Wald CI), and the unadjusted "
            r"two-sided Mann--Whitney $p$-value. "
            r"Positive $r_{\mathrm{rb}}$ and $\mathrm{OR}>1$ indicate larger "
            r"lesions among incorrectly classified patients. Medians are "
            r"omitted for compactness. No multiplicity correction.}"
        ),
        r"\label{tab:per_method_lesion_size}",
        r"\begingroup",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{0.82}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccc@{}}",
        r"\toprule",
        (
            r"Cohort & Method & $n_W/n_C$ & "
            r"Volume: $r_{\mathrm{rb}}$, OR (95\% CI), $p$ & "
            r"Max extent: $r_{\mathrm{rb}}$, OR (95\% CI), $p$ \\"
        ),
        r"\midrule",
    ]

    for dataset in datasets:
        for method in methods:
            row_key = (dataset, method)
            if row_key + (FEATURES[0],) not in indexed.index or row_key + (
                FEATURES[1],
            ) not in indexed.index:
                raise ValueError(
                    f"Missing volume or extent result for {dataset}/{method}"
                )
            volume = indexed.loc[row_key + (FEATURES[0],)]
            extent = indexed.loc[row_key + (FEATURES[1],)]
            method_label = METHOD_LABELS.get(method, _latex_escape(method))
            lines.append(
                " & ".join(
                    [
                        _latex_escape(dataset),
                        method_label,
                        f"{int(volume['n_wrong'])}/{int(volume['n_correct'])}",
                        _fmt_size_cell(volume),
                        _fmt_size_cell(extent),
                    ]
                )
                + r" \\"
            )
        lines.append(r"\midrule")

    if lines[-1] == r"\midrule":
        lines.pop()
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\endgroup",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Input CSV not found: {args.input}")
    results = pd.read_csv(args.input)
    latex = make_latex_table(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(latex, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
