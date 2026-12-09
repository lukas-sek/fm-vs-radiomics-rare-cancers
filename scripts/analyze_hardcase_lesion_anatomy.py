"""Hard-case lesions vs rest: size, shape, label enrichment.

Joins ``always_wrong_method_counts.csv`` with patient-aggregated
``lesion_metrics.csv`` (max volume/extents; elongation; n_segmentations) and
labels from counts or ViT_mlp OOF stats.

Writes under ``Results/benchmark_summary/``:

* ``hardcase_lesion_anatomy_tests.csv``
* ``per_method_lesion_size_tests.csv``
* ``nnfoundation_lesion_size_interaction.csv``
* ``nnfoundation_lesion_size_interaction.csv``
* ``tab_hardcase_lesion_anatomy.tex``
* ``cohort_size_hardcase_analysis.csv``
* ``tab_cohort_size_hardcase.tex``
* ``figures/hardcase_lesion_volume_boxplots.{png,pdf}``
* ``figures/hardcase_lesion_extent_boxplots.{png,pdf}``
* ``figures/hardcase_lesion_elongation_boxplots.{png,pdf}``
* ``figures/cohort_size_vs_hardcase_rate.{png,pdf}``

Example::

    python scripts/analyze_hardcase_lesion_anatomy.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = REPO_ROOT / "Results" / "benchmark_summary"

DATASETS = ("Lipo", "Desmoid", "Liver", "GIST", "CRLM", "Melanoma")
PLANES = ("Sagittal", "Coronal", "Axial")
HARD_MIN = 6
NNFOUNDATION_METHODS = (
    "CNN_mlp",
    "CNN_mlp_pca",
    "ViT_mlp",
    "ViT_mlp_pca",
    "CNN+WORC",
    "VIT+WORC",
)
CONTINUOUS = (
    "volume_cm3",
    "Sagittal",
    "Coronal",
    "Axial",
    "max_extent_mm",
    "elongation",
    "n_segmentations",
)
METRIC_LABELS = {
    "volume_cm3": "Volume (cm$^3$)",
    "Sagittal": "Sagittal (mm)",
    "Coronal": "Coronal (mm)",
    "Axial": "Axial (mm)",
    "max_extent_mm": "Max extent (mm)",
    "elongation": "Elongation",
    "n_segmentations": "$n$ segmentations",
    "label": "Label (Fisher)",
    "spearman_volume": "Spearman $n$ vs volume",
    "spearman_elongation": "Spearman $n$ vs elongation",
    "n_hard_cases": "Hard-case count",
    "hard_case_rate": "Hard-case rate",
}

# Match plot_lesion_volume_axis_figures / hard-case paper typography.
PANEL_FS = 17
LABEL_FS = 15
TICK_FS = 13
DPI = 150
PANEL_W = 4.2
PANEL_H = 3.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--summary-dir", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--hard-min", type=int, default=HARD_MIN)
    parser.add_argument("--dpi", type=int, default=DPI)
    return parser.parse_args()


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "---"
    if p < 1e-3:
        exp = int(np.floor(np.log10(p))) if p > 0 else -300
        mant = p / (10**exp)
        return f"{mant:.1f}$\\times$10$^{{{exp}}}$"
    return f"{p:.3f}"


def _median_iqr(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return float(med), float(q1), float(q3)


def aggregate_lesion_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        metrics.groupby(["dataset", "patient_id"], as_index=False)
        .agg(
            volume_cm3=("volume_cm3", "max"),
            Sagittal=("Sagittal", "max"),
            Coronal=("Coronal", "max"),
            Axial=("Axial", "max"),
            n_segmentations=("file", "size"),
        )
    )
    extents = grouped[list(PLANES)].to_numpy(dtype=float)
    grouped["max_extent_mm"] = np.nanmax(extents, axis=1)
    grouped["min_extent_mm"] = np.nanmin(extents, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        grouped["elongation"] = grouped["max_extent_mm"] / grouped["min_extent_mm"]
    grouped.loc[grouped["min_extent_mm"] <= 0, "elongation"] = np.nan
    return grouped


def load_oof_labels(oof: pd.DataFrame) -> pd.DataFrame:
    """One label per patient from ViT_mlp OOF (fallback for controls)."""
    sub = oof.loc[oof["method"] == "ViT_mlp", ["dataset", "patient_id", "label"]].copy()
    # If duplicates somehow appear, take the first.
    return sub.drop_duplicates(["dataset", "patient_id"], keep="first")


def build_analysis_table(
    metrics_agg: pd.DataFrame,
    counts: pd.DataFrame,
    oof_labels: pd.DataFrame,
    *,
    hard_min: int,
) -> pd.DataFrame:
    counts_slim = counts[
        ["dataset", "patient_id", "label", "n_methods_always_wrong"]
    ].rename(columns={"label": "label_counts"})
    frame = metrics_agg.merge(counts_slim, on=["dataset", "patient_id"], how="left")
    frame["n_methods_always_wrong"] = (
        frame["n_methods_always_wrong"].fillna(0).astype(int)
    )
    frame = frame.merge(
        oof_labels.rename(columns={"label": "label_oof"}),
        on=["dataset", "patient_id"],
        how="left",
    )
    frame["label"] = frame["label_counts"].where(
        frame["label_counts"].notna(), frame["label_oof"]
    )
    frame["is_hard"] = frame["n_methods_always_wrong"] >= hard_min
    return frame


def run_tests(frame: pd.DataFrame, *, hard_min: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        sub = frame.loc[frame["dataset"] == dataset].copy()
        hard = sub.loc[sub["is_hard"]]
        rest = sub.loc[~sub["is_hard"]]
        n_hard = int(len(hard))
        n_rest = int(len(rest))

        for metric in CONTINUOUS:
            h = hard[metric].to_numpy(dtype=float)
            r = rest[metric].to_numpy(dtype=float)
            h = h[np.isfinite(h)]
            r = r[np.isfinite(r)]
            med_h, q1_h, q3_h = _median_iqr(h)
            med_r, q1_r, q3_r = _median_iqr(r)
            if h.size >= 1 and r.size >= 1:
                u_stat, p_val = stats.mannwhitneyu(h, r, alternative="two-sided")
            else:
                u_stat, p_val = float("nan"), float("nan")
            rows.append(
                {
                    "dataset": dataset,
                    "test": "mannwhitney",
                    "feature": metric,
                    "n_hard": n_hard,
                    "n_rest": n_rest,
                    "hard_min": hard_min,
                    "median_hard": med_h,
                    "q1_hard": q1_h,
                    "q3_hard": q3_h,
                    "median_rest": med_r,
                    "q1_rest": q1_r,
                    "q3_rest": q3_r,
                    "stat": float(u_stat) if np.isfinite(u_stat) else float("nan"),
                    "p_value": float(p_val) if np.isfinite(p_val) else float("nan"),
                }
            )

        # Fisher exact on label enrichment.
        lab = sub.loc[sub["label"].isin([0, 1]), ["is_hard", "label"]].copy()
        if lab["is_hard"].nunique() == 2 and lab["label"].nunique() == 2:
            table = pd.crosstab(lab["is_hard"], lab["label"])
            # Ensure both columns 0/1 exist.
            for col in (0, 1):
                if col not in table.columns:
                    table[col] = 0
            table = table[[0, 1]]
            oddsratio, p_fish = stats.fisher_exact(table.to_numpy(), alternative="two-sided")
            rows.append(
                {
                    "dataset": dataset,
                    "test": "fisher",
                    "feature": "label",
                    "n_hard": int(lab["is_hard"].sum()),
                    "n_rest": int((~lab["is_hard"]).sum()),
                    "hard_min": hard_min,
                    "median_hard": float("nan"),
                    "q1_hard": float("nan"),
                    "q3_hard": float("nan"),
                    "median_rest": float("nan"),
                    "q1_rest": float("nan"),
                    "q3_rest": float("nan"),
                    "stat": float(oddsratio),
                    "p_value": float(p_fish),
                    "n_hard_label0": int(table.loc[True, 0]) if True in table.index else 0,
                    "n_hard_label1": int(table.loc[True, 1]) if True in table.index else 0,
                    "n_rest_label0": int(table.loc[False, 0]) if False in table.index else 0,
                    "n_rest_label1": int(table.loc[False, 1]) if False in table.index else 0,
                }
            )
        else:
            rows.append(
                {
                    "dataset": dataset,
                    "test": "fisher",
                    "feature": "label",
                    "n_hard": n_hard,
                    "n_rest": n_rest,
                    "hard_min": hard_min,
                    "median_hard": float("nan"),
                    "q1_hard": float("nan"),
                    "q3_hard": float("nan"),
                    "median_rest": float("nan"),
                    "q1_rest": float("nan"),
                    "q3_rest": float("nan"),
                    "stat": float("nan"),
                    "p_value": float("nan"),
                }
            )

        for feature, key in (
            ("volume_cm3", "spearman_volume"),
            ("elongation", "spearman_elongation"),
        ):
            x = sub[feature].to_numpy(dtype=float)
            y = sub["n_methods_always_wrong"].to_numpy(dtype=float)
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() >= 3 and np.unique(y[mask]).size >= 2:
                rho, p_sp = stats.spearmanr(x[mask], y[mask])
            else:
                rho, p_sp = float("nan"), float("nan")
            rows.append(
                {
                    "dataset": dataset,
                    "test": "spearman",
                    "feature": key,
                    "n_hard": n_hard,
                    "n_rest": n_rest,
                    "hard_min": hard_min,
                    "median_hard": float("nan"),
                    "q1_hard": float("nan"),
                    "q3_hard": float("nan"),
                    "median_rest": float("nan"),
                    "q1_rest": float("nan"),
                    "q3_rest": float("nan"),
                    "stat": float(rho) if np.isfinite(rho) else float("nan"),
                    "p_value": float(p_sp) if np.isfinite(p_sp) else float("nan"),
                    "n_pairs": int(mask.sum()),
                }
            )

    return pd.DataFrame(rows)


def _benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    """Return BH-adjusted p-values while preserving missing values."""
    values = p_values.to_numpy(dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return pd.Series(adjusted, index=p_values.index)

    valid_values = values[valid]
    order = np.argsort(valid_values)
    ranked = valid_values[order]
    scaled = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    monotone = np.minimum.accumulate(scaled[::-1])[::-1]
    restored = np.empty_like(monotone)
    restored[order] = np.minimum(monotone, 1.0)
    adjusted[valid] = restored
    return pd.Series(adjusted, index=p_values.index)


def per_method_lesion_size_tests(
    metrics_agg: pd.DataFrame,
    oof: pd.DataFrame,
    *,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compare lesion size for patients classified wrong vs right by each method.

    The outcome is the class predicted by thresholding each patient's mean OOF
    class-1 score. nnFoundation-WORC scores are estimates derived from split
    correctness percentages. This is not a per-fold error rate or a direct
    receptive-field measurement.

    The odds ratio is from a univariable logistic model of that error on
    log lesion size, scaled so that one unit is one within-cohort standard
    deviation of log1p(size). The interval is a 95% Wald interval.
    """
    required_oof = {
        "dataset",
        "method",
        "patient_id",
        "label",
        "prob_mean",
    }
    missing = required_oof - set(oof.columns)
    if missing:
        raise ValueError(f"OOF table missing columns: {sorted(missing)}")
    if oof.duplicated(["dataset", "method", "patient_id"]).any():
        raise ValueError("OOF table must have one row per dataset/method/patient")

    joined = oof.merge(
        metrics_agg,
        on=["dataset", "patient_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if (joined["_merge"] != "both").any():
        missing_patients = joined.loc[
            joined["_merge"] != "both", ["dataset", "method", "patient_id"]
        ]
        raise ValueError(
            f"OOF patients without lesion metrics: {len(missing_patients)} rows"
        )
    joined = joined.drop(columns="_merge")
    joined["is_wrong"] = (
        (joined["prob_mean"] >= threshold).astype(int)
        != joined["label"].astype(int)
    )

    cohort_sizes = metrics_agg.groupby("dataset")["patient_id"].nunique().to_dict()
    cohort_log_stats = _cohort_log_size_stats(metrics_agg)
    rows: list[dict[str, object]] = []
    for (dataset, method), sub in joined.groupby(["dataset", "method"], sort=False):
        for feature in ("volume_cm3", "max_extent_mm"):
            valid = sub.loc[
                np.isfinite(sub[feature].to_numpy(dtype=float))
                & np.isfinite(sub["prob_mean"].to_numpy(dtype=float))
                & sub["label"].isin([0, 1])
            ]
            wrong = valid.loc[valid["is_wrong"], feature].to_numpy(dtype=float)
            correct = valid.loc[~valid["is_wrong"], feature].to_numpy(dtype=float)
            if wrong.size >= 2 and correct.size >= 2:
                u_stat, p_value = stats.mannwhitneyu(
                    wrong, correct, alternative="two-sided"
                )
                rank_biserial = 2.0 * u_stat / (wrong.size * correct.size) - 1.0
            else:
                p_value = float("nan")
                rank_biserial = float("nan")

            center, scale = cohort_log_stats[(dataset, feature)]
            odds_ratio, or_lower, or_upper, p_or = _univariable_odds_ratio(
                valid[feature].to_numpy(dtype=float),
                valid["is_wrong"].to_numpy(dtype=bool),
                center=center,
                scale=scale,
            )
            med_wrong, q1_wrong, q3_wrong = _median_iqr(wrong)
            med_correct, q1_correct, q3_correct = _median_iqr(correct)
            rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "feature": feature,
                    "n_cohort_patients": int(cohort_sizes[dataset]),
                    "n_oof_patients": int(len(sub)),
                    "coverage_pct": 100.0 * len(sub) / cohort_sizes[dataset],
                    "n_wrong": int(wrong.size),
                    "n_correct": int(correct.size),
                    "median_wrong": med_wrong,
                    "q1_wrong": q1_wrong,
                    "q3_wrong": q3_wrong,
                    "median_correct": med_correct,
                    "q1_correct": q1_correct,
                    "q3_correct": q3_correct,
                    "rank_biserial_wrong_greater": rank_biserial,
                    "p_value": float(p_value),
                    "odds_ratio_per_cohort_sd": odds_ratio,
                    "odds_ratio_ci_lower": or_lower,
                    "odds_ratio_ci_upper": or_upper,
                    "p_value_or": p_or,
                }
            )

    result = pd.DataFrame(rows)
    result["p_value_bh"] = _benjamini_hochberg(result["p_value"])
    result["p_value_or_bh"] = _benjamini_hochberg(result["p_value_or"])
    return result


def _cohort_log_size_stats(
    metrics_agg: pd.DataFrame,
) -> dict[tuple[object, str], tuple[float, float]]:
    """Patient-level mean and SD of log1p(size) within each cohort."""
    stats_by_cohort: dict[tuple[object, str], tuple[float, float]] = {}
    for dataset, metric_rows in metrics_agg.groupby("dataset", sort=False):
        for feature in ("volume_cm3", "max_extent_mm"):
            logs = np.log1p(metric_rows[feature].to_numpy(dtype=float))
            logs = logs[np.isfinite(logs)]
            if logs.size < 2:
                stats_by_cohort[(dataset, feature)] = (float("nan"), float("nan"))
                continue
            stats_by_cohort[(dataset, feature)] = (
                float(np.mean(logs)),
                float(np.std(logs, ddof=1)),
            )
    return stats_by_cohort


def _univariable_odds_ratio(
    size: np.ndarray,
    is_wrong: np.ndarray,
    *,
    center: float,
    scale: float,
) -> tuple[float, float, float, float]:
    """Odds ratio for misclassification per one cohort SD of log size.

    Returns the odds ratio, its 95% Wald interval, and the Wald p-value.
    Non-estimable fits, including complete separation, return missing values.
    """
    missing = (float("nan"), float("nan"), float("nan"), float("nan"))
    outcome = np.asarray(is_wrong, dtype=float)
    if (
        not np.isfinite(center)
        or not np.isfinite(scale)
        or scale <= 0
        or outcome.size < 4
        or np.unique(outcome).size < 2
    ):
        return missing
    size = np.asarray(size, dtype=float)
    wrong_size = size[outcome == 1]
    correct_size = size[outcome == 0]
    if wrong_size.min() > correct_size.max() or correct_size.min() > wrong_size.max():
        return missing
    size_z = (np.log1p(size) - center) / scale
    if not np.isfinite(size_z).all() or np.unique(np.round(size_z, decimals=8)).size < 2:
        return missing
    design = np.column_stack([np.ones(outcome.size), size_z])
    try:
        coefficients, covariance = _fit_logistic_cluster_robust(design, outcome)
    except RuntimeError:
        return missing
    estimate, standard_error, p_value, ci_lower, ci_upper = _wald_test(
        coefficients, covariance, np.array([0.0, 1.0])
    )
    if not np.isfinite(standard_error) or standard_error <= 0:
        return missing
    odds_ratio = float(np.exp(estimate))
    lower = float(np.exp(ci_lower))
    upper = float(np.exp(ci_upper))
    if not all(np.isfinite(value) for value in (odds_ratio, lower, upper, p_value)):
        return missing
    # A huge interval means the slope is not identified (near-separation).
    if upper / lower > 1e6:
        return missing
    return odds_ratio, lower, upper, float(p_value)


def _fit_logistic_cluster_robust(
    design: np.ndarray,
    outcome: np.ndarray,
    clusters: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit logistic regression and return coefficients and sandwich covariance."""
    def negative_log_likelihood(beta: np.ndarray) -> float:
        linear = design @ beta
        return float(np.sum(np.logaddexp(0.0, linear) - outcome * linear))

    def gradient(beta: np.ndarray) -> np.ndarray:
        probability = expit(design @ beta)
        return design.T @ (probability - outcome)

    fit = minimize(
        negative_log_likelihood,
        np.zeros(design.shape[1]),
        jac=gradient,
        method="BFGS",
        options={"maxiter": 2000, "gtol": 1e-6},
    )
    grad_norm = float(np.linalg.norm(gradient(fit.x), ord=np.inf))
    if not fit.success and grad_norm > 1e-5:
        fit = minimize(
            negative_log_likelihood,
            fit.x,
            jac=gradient,
            method="L-BFGS-B",
            options={"maxiter": 2000, "ftol": 1e-12},
        )
        grad_norm = float(np.linalg.norm(gradient(fit.x), ord=np.inf))
    if not fit.success and grad_norm > 1e-4:
        raise RuntimeError(
            f"Logistic regression did not converge: {fit.message} "
            f"(gradient inf-norm {grad_norm:.3e})"
        )

    probability = expit(design @ fit.x)
    weights = probability * (1.0 - probability)
    hessian = design.T @ (weights[:, None] * design)
    bread = np.linalg.pinv(hessian)
    if clusters is None:
        covariance = bread
    else:
        scores = design * (outcome - probability)[:, None]
        cluster_scores = pd.DataFrame(scores).groupby(clusters, sort=False).sum()
        meat = cluster_scores.to_numpy().T @ cluster_scores.to_numpy()
        covariance = bread @ meat @ bread
        n_clusters = cluster_scores.shape[0]
        n_parameters = design.shape[1]
        if n_clusters > 1 and len(outcome) > n_parameters:
            correction = (
                n_clusters / (n_clusters - 1)
                * (len(outcome) - 1) / (len(outcome) - n_parameters)
            )
            covariance *= correction
    return fit.x, covariance


def _wald_test(
    coefficients: np.ndarray,
    covariance: np.ndarray,
    contrast: np.ndarray,
) -> tuple[float, float, float, float, float]:
    estimate = float(contrast @ coefficients)
    variance = float(contrast @ covariance @ contrast)
    if variance <= 0 or not np.isfinite(variance):
        return estimate, float("nan"), float("nan"), float("nan"), float("nan")
    standard_error = float(np.sqrt(variance))
    z_value = estimate / standard_error
    p_value = float(2.0 * stats.norm.sf(abs(z_value)))
    return (
        estimate,
        standard_error,
        p_value,
        estimate - 1.96 * standard_error,
        estimate + 1.96 * standard_error,
    )


def nnfoundation_lesion_size_interaction(
    metrics_agg: pd.DataFrame,
    oof: pd.DataFrame,
    *,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Test whether lesion-size/error associations differ for nnFoundation methods.

    Size is log-transformed and standardized within cohort. The pooled logistic
    model adjusts for cohort and method fixed effects and clusters uncertainty
    by patient, accounting for repeated predictions across methods.
    """
    joined = oof.merge(
        metrics_agg,
        on=["dataset", "patient_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if (joined["_merge"] != "both").any():
        raise ValueError("OOF patients without lesion metrics in interaction analysis")
    joined = joined.drop(columns="_merge")
    joined["is_wrong"] = (
        (joined["prob_mean"] >= threshold).astype(int)
        != joined["label"].astype(int)
    ).astype(int)
    joined["nnfoundation"] = joined["method"].isin(NNFOUNDATION_METHODS).astype(int)
    joined["cluster"] = joined["dataset"].astype(str) + ":" + joined["patient_id"].astype(str)

    rows: list[dict[str, object]] = []
    for feature in ("volume_cm3", "max_extent_mm"):
        valid = joined.loc[
            np.isfinite(joined[feature].to_numpy(dtype=float))
            & joined["label"].isin([0, 1])
        ].copy()
        valid["size_z"] = valid.groupby("dataset")[feature].transform(
            lambda values: (
                np.log1p(values) - np.log1p(values).mean()
            ) / np.log1p(values).std()
        )

        dataset_dummies = pd.get_dummies(valid["dataset"], drop_first=True, dtype=float)
        method_dummies = pd.get_dummies(valid["method"], drop_first=True, dtype=float)
        design_frame = pd.concat(
            [
                pd.Series(1.0, index=valid.index, name="intercept"),
                dataset_dummies,
                method_dummies,
                valid["size_z"].rename("size_z"),
                (valid["size_z"] * valid["nnfoundation"]).rename("size_x_nnfoundation"),
            ],
            axis=1,
        )
        coefficients, covariance = _fit_logistic_cluster_robust(
            design_frame.to_numpy(dtype=float),
            valid["is_wrong"].to_numpy(dtype=float),
            valid["cluster"].to_numpy(),
        )
        columns = list(design_frame.columns)
        size_idx = columns.index("size_z")
        interaction_idx = columns.index("size_x_nnfoundation")

        comparison_contrast = np.zeros(len(columns))
        comparison_contrast[size_idx] = 1.0
        foundation_contrast = comparison_contrast.copy()
        foundation_contrast[interaction_idx] = 1.0
        interaction_contrast = np.zeros(len(columns))
        interaction_contrast[interaction_idx] = 1.0

        for group, contrast in (
            ("comparison methods", comparison_contrast),
            ("nnFoundation-based methods", foundation_contrast),
            ("difference (nnFoundation minus comparison)", interaction_contrast),
        ):
            estimate, standard_error, p_value, ci_lower, ci_upper = _wald_test(
                coefficients, covariance, contrast
            )
            rows.append(
                {
                    "feature": feature,
                    "group": group,
                    "n_patients": int(valid[["dataset", "patient_id"]].drop_duplicates().shape[0]),
                    "n_predictions": int(len(valid)),
                    "n_wrong": int(valid["is_wrong"].sum()),
                    "methods": (
                        ";".join(NNFOUNDATION_METHODS)
                        if group == "nnFoundation-based methods"
                        else "all other available methods"
                        if group == "comparison methods"
                        else "nnFoundation-based minus comparison"
                    ),
                    "log_odds_per_cohort_sd": estimate,
                    "odds_ratio_per_cohort_sd": float(np.exp(estimate)),
                    "odds_ratio_ci_lower": float(np.exp(ci_lower)),
                    "odds_ratio_ci_upper": float(np.exp(ci_upper)),
                    "standard_error": standard_error,
                    "p_value": p_value,
                }
            )

    result = pd.DataFrame(rows)
    result["p_value_bh"] = _benjamini_hochberg(result["p_value"])
    return result


def cohort_size_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize hard-case counts and rates over patients with lesion metrics."""
    summary = (
        frame.groupby("dataset", as_index=False)
        .agg(
            n_patients=("patient_id", "nunique"),
            n_hard_cases=("is_hard", "sum"),
        )
    )
    summary["hard_case_rate"] = summary["n_hard_cases"] / summary["n_patients"]
    summary["_d"] = summary["dataset"].map({ds: i for i, ds in enumerate(DATASETS)})
    summary = summary.sort_values("_d").drop(columns="_d").reset_index(drop=True)
    missing = set(DATASETS) - set(summary["dataset"])
    if missing:
        raise ValueError(f"No lesion-metric patients for cohorts: {sorted(missing)}")
    return summary


def run_cohort_size_analysis(summary: pd.DataFrame) -> pd.DataFrame:
    """Correlate cohort patient count with hard-case count and prevalence."""
    rows: list[dict[str, object]] = []
    for feature in ("n_hard_cases", "hard_case_rate"):
        result = stats.spearmanr(summary["n_patients"], summary[feature])
        rows.append(
            {
                "test": "spearman",
                "feature": feature,
                "n_cohorts": int(len(summary)),
                "rho": float(result.statistic),
                "p_value": float(result.pvalue),
            }
        )
    return pd.DataFrame(rows)


def plot_cohort_size_vs_hardcase_rate(
    summary: pd.DataFrame,
    analysis: pd.DataFrame,
    out_stem: Path,
    *,
    dpi: int,
) -> None:
    rate_test = analysis.loc[analysis["feature"] == "hard_case_rate"].iloc[0]
    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=dpi)
    ax.scatter(
        summary["n_patients"],
        summary["hard_case_rate"] * 100.0,
        s=65,
        color="tab:blue",
        zorder=3,
    )
    for _, row in summary.iterrows():
        ax.annotate(
            str(row["dataset"]),
            (row["n_patients"], row["hard_case_rate"] * 100.0),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=TICK_FS,
        )
    ax.set_ylim(
        -0.5,
        float(summary["hard_case_rate"].max() * 100.0) + 2.0,
    )
    ax.set_xlabel("Cohort size (patients with lesion metrics)", fontsize=LABEL_FS)
    ax.set_ylabel("Hard cases (% of cohort)", fontsize=LABEL_FS)
    ax.text(
        0.97,
        0.04,
        f"Spearman $\\rho$={rate_test['rho']:.2f}, "
        f"$p$={_fmt_p(float(rate_test['p_value']))}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=TICK_FS,
    )
    _style_ax(ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = out_stem.with_suffix(f".{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Wrote {path.relative_to(REPO_ROOT)}")
    plt.close(fig)


def _style_ax(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _boxplot_hard_vs_rest(
    frame: pd.DataFrame,
    *,
    value_col: str,
    ylabel: str,
    out_stem: Path,
    dpi: int,
    log_y: bool = False,
) -> None:
    plot_df = frame.loc[frame["dataset"].isin(DATASETS)].copy()
    plot_df["group"] = np.where(plot_df["is_hard"], "Hard", "Rest")
    n_rows, n_cols = 2, 3
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(PANEL_W * n_cols, PANEL_H * n_rows),
        dpi=dpi,
        squeeze=False,
    )
    for idx, dataset in enumerate(DATASETS):
        r, c = divmod(idx, n_cols)
        ax = axes[r, c]
        sub = plot_df.loc[plot_df["dataset"] == dataset]
        n_hard = int(sub["is_hard"].sum())
        if sub.empty or n_hard == 0:
            ax.set_title(f"{dataset} (no hard)", fontsize=PANEL_FS)
            ax.text(
                0.5,
                0.5,
                "n_hard = 0",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=LABEL_FS,
            )
            _style_ax(ax)
            continue
        sns.boxplot(
            data=sub,
            x="group",
            y=value_col,
            order=["Hard", "Rest"],
            hue="group",
            hue_order=["Hard", "Rest"],
            palette={"Hard": "tab:orange", "Rest": "tab:blue"},
            legend=False,
            ax=ax,
            fliersize=3,
        )
        ax.set_title(f"{dataset} (n_H={n_hard})", fontsize=PANEL_FS)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel if c == 0 else "", fontsize=LABEL_FS)
        if log_y:
            ax.set_yscale("log")
        _style_ax(ax)

    for idx in range(len(DATASETS), n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r, c].axis("off")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = out_stem.with_suffix(f".{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Wrote {path.relative_to(REPO_ROOT)}")
    plt.close(fig)


def plot_extent_hard_vs_rest(
    frame: pd.DataFrame, out_stem: Path, *, dpi: int
) -> None:
    """Per-cohort boxplots of Sagittal/Coronal/Axial for hard vs rest."""
    long = frame.melt(
        id_vars=["dataset", "patient_id", "is_hard"],
        value_vars=list(PLANES),
        var_name="Plane",
        value_name="Length_mm",
    )
    long["group"] = np.where(long["is_hard"], "Hard", "Rest")
    n_rows, n_cols = 2, 3
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(PANEL_W * n_cols, PANEL_H * n_rows),
        dpi=dpi,
        squeeze=False,
    )
    for idx, dataset in enumerate(DATASETS):
        r, c = divmod(idx, n_cols)
        ax = axes[r, c]
        sub = long.loc[long["dataset"] == dataset]
        n_hard = int(frame.loc[frame["dataset"] == dataset, "is_hard"].sum())
        if sub.empty or n_hard == 0:
            ax.set_title(f"{dataset} (no hard)", fontsize=PANEL_FS)
            ax.text(
                0.5,
                0.5,
                "n_hard = 0",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=LABEL_FS,
            )
            _style_ax(ax)
            continue
        sns.boxplot(
            data=sub,
            x="Plane",
            y="Length_mm",
            hue="group",
            order=list(PLANES),
            hue_order=["Hard", "Rest"],
            palette={"Hard": "tab:orange", "Rest": "tab:blue"},
            ax=ax,
            fliersize=2.5,
        )
        ax.set_title(f"{dataset} (n_H={n_hard})", fontsize=PANEL_FS)
        ax.set_xlabel("")
        ax.set_ylabel("Length (mm)" if c == 0 else "", fontsize=LABEL_FS)
        ax.legend(fontsize=TICK_FS - 2, frameon=False, loc="best")
        _style_ax(ax)

    for idx in range(len(DATASETS), n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r, c].axis("off")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = out_stem.with_suffix(f".{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Wrote {path.relative_to(REPO_ROOT)}")
    plt.close(fig)


def _fmt_med_iqr(med: float, q1: float, q3: float) -> str:
    if not np.isfinite(med):
        return "---"
    return f"{med:.1f} [{q1:.1f}, {q3:.1f}]"


def write_cohort_size_latex(
    summary: pd.DataFrame,
    analysis: pd.DataFrame,
    path: Path,
    *,
    hard_min: int,
) -> None:
    rate_test = analysis.loc[analysis["feature"] == "hard_case_rate"].iloc[0]
    count_test = analysis.loc[analysis["feature"] == "n_hard_cases"].iloc[0]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        (
            rf"\caption{{Cohort size and hard-case prevalence "
            rf"($n_{{\mathrm{{methods\,always\,wrong}}}}\ge {hard_min}$). "
            rf"Hard-case rate is the count divided by patients with lesion metrics. "
            rf"Across six cohorts, Spearman correlation with cohort size: "
            rf"$\rho={rate_test['rho']:.2f}$, $p={_fmt_p(float(rate_test['p_value']))}$ "
            rf"for prevalence; $\rho={count_test['rho']:.2f}$, "
            rf"$p={_fmt_p(float(count_test['p_value']))}$ for raw count. "
            r"Exploratory cohort-level analysis.}"
        ),
        r"\label{tab:cohort_size_hardcase}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Cohort & Patients & Hard cases & Hard-case rate \\",
        r"\midrule",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"{row['dataset']} & {int(row['n_patients'])} & "
            f"{int(row['n_hard_cases'])} & {row['hard_case_rate']:.1%} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_latex_table(tests: pd.DataFrame, path: Path, *, hard_min: int) -> None:
    """Compact per-cohort table: volume, max extent, elongation, Fisher p."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        (
            r"\caption{Hard-case lesions ($n_{\mathrm{methods\,always\,wrong}}"
            rf"\ge {hard_min}$) vs the rest of each cohort: median [IQR] lesion "
            r"volume, maximum axis extent, and elongation "
            r"($\max/\min$ extent), with two-sided Mann--Whitney $p$. "
            r"Label $p$: Fisher exact test for class enrichment. "
            r"Exploratory; raw $p$-values, no multiplicity correction. "
            r"Patient-level metrics use the maximum over segmentations/annotations.}"
        ),
        r"\label{tab:hardcase_lesion_anatomy}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        (
            r"Cohort & Hard cases $n_\mathrm{H}/n$ (\%) & Volume hard & Volume rest & "
            r"$p_{\mathrm{vol}}$ & Elong. $p$ & Label $p$ \\"
        ),
        r"\midrule",
    ]
    for dataset in DATASETS:
        sub = tests.loc[tests["dataset"] == dataset]
        vol = sub.loc[(sub["test"] == "mannwhitney") & (sub["feature"] == "volume_cm3")]
        elong = sub.loc[
            (sub["test"] == "mannwhitney") & (sub["feature"] == "elongation")
        ]
        fish = sub.loc[(sub["test"] == "fisher") & (sub["feature"] == "label")]
        if vol.empty:
            continue
        v = vol.iloc[0]
        e = elong.iloc[0] if not elong.empty else None
        f = fish.iloc[0] if not fish.empty else None
        n_h = int(v["n_hard"])
        n_tot = int(v["n_hard"]) + int(v["n_rest"])
        hard_rate = n_h / n_tot if n_tot else float("nan")
        lines.append(
            " & ".join(
                [
                    dataset,
                    f"{n_h}/{n_tot} ({hard_rate:.1%})",
                    _fmt_med_iqr(
                        float(v["median_hard"]),
                        float(v["q1_hard"]),
                        float(v["q3_hard"]),
                    ),
                    _fmt_med_iqr(
                        float(v["median_rest"]),
                        float(v["q1_rest"]),
                        float(v["q3_rest"]),
                    ),
                    _fmt_p(float(v["p_value"])),
                    _fmt_p(float(e["p_value"])) if e is not None else "---",
                    _fmt_p(float(f["p_value"])) if f is not None else "---",
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    summary = args.summary_dir.resolve()
    figures = summary / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    metrics_path = summary / "lesion_metrics.csv"
    counts_path = summary / "always_wrong_method_counts.csv"
    oof_path = summary / "oof_patient_probability_stats.csv"
    for path in (metrics_path, counts_path, oof_path):
        if not path.is_file():
            raise SystemExit(f"Missing {path}")

    metrics = pd.read_csv(metrics_path)
    counts = pd.read_csv(counts_path)
    oof = pd.read_csv(oof_path)

    metrics_agg = aggregate_lesion_metrics(metrics)
    oof_labels = load_oof_labels(oof)
    frame = build_analysis_table(
        metrics_agg, counts, oof_labels, hard_min=args.hard_min
    )
    tests = run_tests(frame, hard_min=args.hard_min)
    method_size_tests = per_method_lesion_size_tests(metrics_agg, oof)
    foundation_size_tests = nnfoundation_lesion_size_interaction(metrics_agg, oof)
    cohort_summary = cohort_size_summary(frame)
    cohort_analysis = run_cohort_size_analysis(cohort_summary)

    tests_path = summary / "hardcase_lesion_anatomy_tests.csv"
    tests.to_csv(tests_path, index=False)
    print(f"Wrote {tests_path.relative_to(REPO_ROOT)} ({len(tests)} rows)")

    method_size_path = summary / "per_method_lesion_size_tests.csv"
    method_size_tests.to_csv(method_size_path, index=False)
    print(
        f"Wrote {method_size_path.relative_to(REPO_ROOT)} "
        f"({len(method_size_tests)} rows)"
    )

    foundation_size_path = summary / "nnfoundation_lesion_size_interaction.csv"
    foundation_size_tests.to_csv(foundation_size_path, index=False)
    print(
        f"Wrote {foundation_size_path.relative_to(REPO_ROOT)} "
        f"({len(foundation_size_tests)} rows)"
    )

    tex_path = summary / "tab_hardcase_lesion_anatomy.tex"
    write_latex_table(tests, tex_path, hard_min=args.hard_min)
    print(f"Wrote {tex_path.relative_to(REPO_ROOT)}")

    cohort_summary_path = summary / "cohort_size_hardcase_analysis.csv"
    cohort_summary.to_csv(cohort_summary_path, index=False)
    cohort_analysis_path = summary / "cohort_size_hardcase_correlations.csv"
    cohort_analysis.to_csv(cohort_analysis_path, index=False)
    print(f"Wrote {cohort_summary_path.relative_to(REPO_ROOT)}")
    print(f"Wrote {cohort_analysis_path.relative_to(REPO_ROOT)}")
    cohort_tex_path = summary / "tab_cohort_size_hardcase.tex"
    write_cohort_size_latex(
        cohort_summary, cohort_analysis, cohort_tex_path, hard_min=args.hard_min
    )
    print(f"Wrote {cohort_tex_path.relative_to(REPO_ROOT)}")
    plot_cohort_size_vs_hardcase_rate(
        cohort_summary,
        cohort_analysis,
        figures / "cohort_size_vs_hardcase_rate",
        dpi=args.dpi,
    )

    _boxplot_hard_vs_rest(
        frame,
        value_col="volume_cm3",
        ylabel="Volume (cm³)",
        out_stem=figures / "hardcase_lesion_volume_boxplots",
        dpi=args.dpi,
        log_y=True,
    )
    plot_extent_hard_vs_rest(
        frame, figures / "hardcase_lesion_extent_boxplots", dpi=args.dpi
    )
    _boxplot_hard_vs_rest(
        frame,
        value_col="elongation",
        ylabel="Elongation (max/min)",
        out_stem=figures / "hardcase_lesion_elongation_boxplots",
        dpi=args.dpi,
        log_y=False,
    )

    # Console snapshot for thesis drafting.
    print("\n=== Volume Mann–Whitney (hard vs rest) ===")
    vol = tests.loc[
        (tests["test"] == "mannwhitney") & (tests["feature"] == "volume_cm3")
    ]
    for _, row in vol.iterrows():
        print(
            f"  {row['dataset']:9s} n_H={int(row['n_hard']):2d}  "
            f"med_H={row['median_hard']:.1f}  med_R={row['median_rest']:.1f}  "
            f"p={row['p_value']:.4g}"
        )


if __name__ == "__main__":
    main()
