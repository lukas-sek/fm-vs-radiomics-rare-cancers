from __future__ import annotations

import unittest

import pandas as pd

from scripts.prepare_per_method_lesion_size_table import make_latex_table


class LesionSizeLatexTableTests(unittest.TestCase):
    def setUp(self) -> None:
        self.results = pd.DataFrame(
            [
                {
                    "dataset": "Cohort_1",
                    "method": "CNN_mlp",
                    "feature": feature,
                    "n_wrong": 3,
                    "n_correct": 7,
                    "rank_biserial_wrong_greater": -0.5,
                    "p_value": 0.03456,
                    "p_value_bh": 0.01234,
                    "odds_ratio_per_cohort_sd": 0.81234,
                    "odds_ratio_ci_lower": 0.70123,
                    "odds_ratio_ci_upper": 0.94567,
                }
                for feature in ("volume_cm3", "max_extent_mm")
            ]
        )

    def test_make_latex_table_formats_values_and_escapes_text(self) -> None:
        latex = make_latex_table(self.results)

        self.assertIn(r"Cohort\_1", latex)
        self.assertIn("CNN (MLP)", latex)
        self.assertIn("3/7", latex)
        self.assertIn(
            r"$r_{\mathrm{rb}}=-0.50$, $\mathrm{OR}=0.81$ ($0.70$--$0.95$), "
            r"$p=0.035$",
            latex,
        )
        self.assertIn("unadjusted", latex)
        self.assertNotIn("Benjamini", latex)
        self.assertNotIn("median size", latex)
        self.assertIn(r"\arraystretch}{0.82}", latex)
        self.assertIn(r"\resizebox{\textwidth}{!}{%", latex)
        self.assertIn(r"\label{tab:per_method_lesion_size}", latex)

    def test_make_latex_table_rejects_missing_feature_pair(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing volume or extent"):
            make_latex_table(self.results.iloc[:1])


if __name__ == "__main__":
    unittest.main()
