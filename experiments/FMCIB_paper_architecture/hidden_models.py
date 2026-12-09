"""Hidden-layer (old architecture) MLP heads for the FMCIB classifiers.

The current FMCIB classifiers use a single linear layer. The original
(commit 17226ce and the old PCA script) used hidden layers:

* plain FMCIB features:  [Dropout] 4096 -> 2048 -> 1  (deeper fallback for
  other input widths: in -> 4096 -> 2048 -> 1)
* PCA components:        [Dropout] n -> 64 -> 16 -> 1

Dropout is placed before the first layer, exactly as in the current code, so
the Optuna sweeps can still tune it. Everything else (per-lesion sampling,
weight decay, seeds, metrics, PCA component selection) is untouched.

``locate_fmcib_src()`` puts the directory with the original modules on
``sys.path``. It searches ``$FMCIB_SRC``, ``../FMCIB`` (repository layout) and
the directory of this file (flat layout, as copied to a server).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent


def locate_fmcib_src() -> Path:
    candidates = []
    env = os.environ.get("FMCIB_SRC")
    if env:
        candidates.append(Path(env).expanduser())
    candidates.extend([_HERE.parent / "FMCIB", _HERE])
    for candidate in candidates:
        if (candidate / "MLP_fmcib_classification.py").is_file():
            path = str(candidate.resolve())
            if path not in sys.path:
                sys.path.insert(0, path)
            return candidate
    raise SystemExit(
        "Cannot find MLP_fmcib_classification.py. Set FMCIB_SRC to the "
        "directory containing the original FMCIB scripts."
    )


class HiddenMLP(nn.Module):
    """Old plain-feature architecture (4096 -> 2048 -> 1)."""

    def __init__(self, in_features: int, dropout: float = 0.0):
        super().__init__()
        if in_features == 4096:
            layers = [
                nn.Dropout(dropout),
                nn.Linear(4096, 2048),
                nn.ReLU(),
                nn.Linear(2048, 1),
            ]
        else:
            layers = [
                nn.Dropout(dropout),
                nn.Linear(in_features, 4096),
                nn.ReLU(),
                nn.Linear(4096, 2048),
                nn.ReLU(),
                nn.Linear(2048, 1),
            ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class HiddenPCAMLP(nn.Module):
    """Old PCA architecture (n -> 64 -> 16 -> 1)."""

    def __init__(self, in_features: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def patch_plain():
    """Replace the plain classifier's MLP; returns the patched module."""
    locate_fmcib_src()
    import MLP_fmcib_classification as base

    base.MLP = HiddenMLP
    return base


def patch_pca():
    """Replace the plain and PCA classifiers' MLP; returns (base, pca_clf)."""
    base = patch_plain()
    import MLP_fmcib_classification_PCA as pca_clf

    pca_clf.MLP = HiddenPCAMLP
    return base, pca_clf
