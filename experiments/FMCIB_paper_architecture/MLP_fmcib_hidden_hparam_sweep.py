"""Optuna sweep for the hidden-layer FMCIB MLP.

Same CLI as ``MLP_fmcib_hyperparam_sweep.py``. The best-config YAML is written
to ``--output-dir`` only; the original sweep would also write it next to its
own script (``experiments/FMCIB``) and overwrite the configs of the current
runs, so that location is redirected here.
"""
from __future__ import annotations

import sys
from pathlib import Path

from hidden_models import patch_plain


def _output_dir_from_argv(argv: list[str]) -> Path | None:
    for index, arg in enumerate(argv):
        if arg == "--output-dir" and index + 1 < len(argv):
            return Path(argv[index + 1]).expanduser().resolve()
        if arg.startswith("--output-dir="):
            return Path(arg.split("=", 1)[1]).expanduser().resolve()
    return None


def main() -> None:
    patch_plain()
    import MLP_fmcib_hyperparam_sweep as sweep

    out_dir = _output_dir_from_argv(sys.argv[1:])
    if out_dir is None:
        raise SystemExit("--output-dir is required (best YAML is written there)")
    # The sweep also copies best.yaml into --output-dir; use a subfolder for the
    # "next to the script" copy so shutil.copy2 never sees identical paths.
    scratch = out_dir / "_sweep_config"
    scratch.mkdir(parents=True, exist_ok=True)
    sweep._HERE = scratch
    sweep.main()


if __name__ == "__main__":
    main()
