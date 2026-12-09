"""Optuna sweep for the hidden-layer FMCIB MLP+PCA.

Same CLI as ``MLP_fmcib_hyperparam_sweep_PCA.py``. The best-config YAML is
written to ``--output-dir`` only (see ``MLP_fmcib_hidden_hparam_sweep.py``).
"""
from __future__ import annotations

import sys

from hidden_models import patch_pca
from MLP_fmcib_hidden_hparam_sweep import _output_dir_from_argv


def main() -> None:
    patch_pca()
    import MLP_fmcib_hyperparam_sweep_PCA as sweep

    out_dir = _output_dir_from_argv(sys.argv[1:])
    if out_dir is None:
        raise SystemExit("--output-dir is required (best YAML is written there)")
    scratch = out_dir / "_sweep_config"
    scratch.mkdir(parents=True, exist_ok=True)
    sweep._HERE = scratch
    sweep.main()


if __name__ == "__main__":
    main()
