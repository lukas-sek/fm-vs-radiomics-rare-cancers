"""FMCIB MLP classification with the old hidden-layer architecture.

Same CLI and outputs as ``MLP_fmcib_classification.py``; only the model head
is replaced (see ``hidden_models.py``).
"""
from __future__ import annotations

from pathlib import Path

from hidden_models import patch_plain

DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[2] / "Results" / "fmcib" / "original_znorm"
)


def main() -> None:
    base = patch_plain()
    base.DEFAULT_FEATURES_DIR = DEFAULT_OUTPUT_DIR
    base.main()


if __name__ == "__main__":
    main()
