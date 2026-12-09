from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.analyze_hardcase_lesion_anatomy import (
    _benjamini_hochberg,
    nnfoundation_lesion_size_interaction,
    per_method_lesion_size_tests,
)


def test_benjamini_hochberg_preserves_order_and_missing_values() -> None:
    p_values = pd.Series([0.01, 0.04, np.nan, 0.03])

    adjusted = _benjamini_hochberg(p_values)

    assert adjusted.iloc[0] == 0.03
    assert adjusted.iloc[1] == 0.04
    assert np.isnan(adjusted.iloc[2])
    assert adjusted.iloc[3] == 0.04


def test_per_method_size_test_marks_larger_wrong_cases() -> None:
    metrics = pd.DataFrame(
        {
            "dataset": ["Lipo"] * 8,
            "patient_id": [f"P{i}" for i in range(8)],
            "volume_cm3": [1, 2, 3, 4, 20, 30, 40, 50],
            "max_extent_mm": [10, 11, 12, 13, 30, 31, 32, 33],
        }
    )
    oof = pd.DataFrame(
        {
            "dataset": ["Lipo"] * 8,
            "method": ["CNN_mlp"] * 8,
            "patient_id": [f"P{i}" for i in range(8)],
            "label": [0] * 8,
            "prob_mean": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
        }
    )

    result = per_method_lesion_size_tests(metrics, oof)

    volume = result.loc[result["feature"] == "volume_cm3"].iloc[0]
    assert volume["n_wrong"] == 4
    assert volume["n_correct"] == 4
    assert volume["median_wrong"] > volume["median_correct"]
    assert volume["rank_biserial_wrong_greater"] > 0


def test_per_method_odds_ratio_increases_when_larger_lesions_are_wrong() -> None:
    metrics = pd.DataFrame(
        {
            "dataset": ["Lipo"] * 40,
            "patient_id": [f"P{i}" for i in range(40)],
            "volume_cm3": np.linspace(1.0, 40.0, 40),
            "max_extent_mm": np.linspace(10.0, 80.0, 40),
        }
    )
    wrong = np.array([i >= 24 or i in (8, 10, 14) for i in range(40)])
    oof = pd.DataFrame(
        {
            "dataset": ["Lipo"] * 40,
            "method": ["CNN_mlp"] * 40,
            "patient_id": [f"P{i}" for i in range(40)],
            "label": [0] * 40,
            "prob_mean": np.where(wrong, 0.8, 0.2),
        }
    )

    result = per_method_lesion_size_tests(metrics, oof)

    volume = result.loc[result["feature"] == "volume_cm3"].iloc[0]
    assert volume["odds_ratio_per_cohort_sd"] > 1
    assert volume["odds_ratio_ci_lower"] < volume["odds_ratio_per_cohort_sd"]
    assert volume["odds_ratio_per_cohort_sd"] < volume["odds_ratio_ci_upper"]
    assert np.isfinite(volume["p_value_or_bh"])


def test_nnfoundation_interaction_reports_size_slopes() -> None:
    rng = np.random.default_rng(42)
    n_patients = 500
    sizes = np.exp(np.linspace(0.1, 5.0, n_patients))
    metrics = pd.DataFrame(
        {
            "dataset": ["Lipo"] * n_patients,
            "patient_id": [f"P{i}" for i in range(n_patients)],
            "volume_cm3": sizes,
            "max_extent_mm": np.sqrt(sizes) * 10,
        }
    )
    oof_rows = []
    for method, positive_size_slope in (
        ("CNN_mlp", 1.0),
        ("COMET_MIL", 0.0),
    ):
        log_size_z = (np.log1p(sizes) - np.log1p(sizes).mean()) / np.log1p(sizes).std()
        probabilities = 1.0 / (
            1.0 + np.exp(-(-0.2 - positive_size_slope * log_size_z))
        )
        wrong = rng.binomial(1, probabilities)
        oof_rows.extend(
            {
                "dataset": "Lipo",
                "method": method,
                "patient_id": f"P{i}",
                "label": 0,
                "prob_mean": 0.9 if wrong[i] else 0.1,
            }
            for i in range(n_patients)
        )

    result = nnfoundation_lesion_size_interaction(
        metrics, pd.DataFrame(oof_rows)
    )

    foundation_volume = result.loc[
        (result["feature"] == "volume_cm3")
        & (result["group"] == "nnFoundation-based methods")
    ].iloc[0]
    comparison_volume = result.loc[
        (result["feature"] == "volume_cm3")
        & (result["group"] == "comparison methods")
    ].iloc[0]
    difference_volume = result.loc[
        (result["feature"] == "volume_cm3")
        & result["group"].str.startswith("difference")
    ].iloc[0]
    assert foundation_volume["odds_ratio_per_cohort_sd"] < 1
    assert 0.7 < comparison_volume["odds_ratio_per_cohort_sd"] < 1.3
    assert difference_volume["log_odds_per_cohort_sd"] < 0
