"""FMCIB MLP+PCA classification with the old hidden-layer architecture.

Same CLI and outputs as ``MLP_fmcib_classification_PCA.py``; only the model
head is replaced (see ``hidden_models.py``).
"""
from __future__ import annotations

from pathlib import Path

from hidden_models import patch_pca

DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[2] / "Results" / "fmcib" / "original_znorm"
)


def main() -> None:
    base, pca_clf = patch_pca()
    base.DEFAULT_FEATURES_DIR = DEFAULT_OUTPUT_DIR
    # Old PCA training: each augmentation row is one instance. The swept
    # pca.n_components stays fixed for every fold.
    pca_clf.TRAIN_ALL_AUG_ROWS = True
    pca_clf.main()


if __name__ == "__main__":
    main()
