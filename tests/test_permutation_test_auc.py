from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from scripts.permutation_test_auc import (
    auc_from_ranks,
    observed_auc,
    prepare_splits,
    run_test,
)


class RankAucTests(unittest.TestCase):
    def test_matches_sklearn_including_ties(self) -> None:
        rng = np.random.default_rng(0)
        scores = np.round(rng.random(21), 1)  # forces ties
        labels = (rng.random((5, 21)) > 0.5).astype(int)
        ours = auc_from_ranks(rankdata(scores), labels)
        expected = [roc_auc_score(row, scores) for row in labels]
        np.testing.assert_allclose(ours, expected)

    def test_single_class_is_nan(self) -> None:
        result = auc_from_ranks(rankdata([0.1, 0.2, 0.3]), np.ones((1, 3)))
        self.assertTrue(np.isnan(result).all())


class PermutationTestTests(unittest.TestCase):
    def _write(self, tmp_path, signal: bool) -> object:
        rng = np.random.default_rng(1)
        patients = [f"P{i:02d}" for i in range(30)]
        label = {p: i % 2 for i, p in enumerate(patients)}
        rows = []
        for split in range(20):
            for patient in rng.choice(patients, size=12, replace=False):
                noise = rng.random()
                prob = 0.6 * label[patient] + 0.4 * noise if signal else noise
                rows.append((split, patient, label[patient], prob))
        path = tmp_path / "pred.csv"
        pd.DataFrame(
            rows, columns=["split", "patient_id", "label", "probability"]
        ).to_csv(path, index=False)
        return path

    def test_observed_matches_per_split_sklearn(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(Path(tmp), signal=True)
            frame = pd.read_csv(path)
            splits, _ = prepare_splits(frame, "probability")
            mean_auc, _ = observed_auc(splits)
            expected = np.nanmean(
                [
                    roc_auc_score(g["label"], g["probability"])
                    for _, g in frame.groupby("split")
                    if g["label"].nunique() == 2
                ]
            )
            self.assertAlmostEqual(mean_auc, expected)

    def test_signal_is_significant_and_noise_is_not(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            signal = run_test(self._write(Path(tmp), True), n_perm=300, seed=0)
            noise = run_test(self._write(Path(tmp), False), n_perm=300, seed=0)
        self.assertTrue((signal["p_value_one_sided"] < 0.01).all())
        self.assertTrue((noise["p_value_one_sided"] > 0.05).all())


if __name__ == "__main__":
    unittest.main()
