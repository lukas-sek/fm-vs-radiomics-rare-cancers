"""Compare mean AUROC of the FMCIB variants per cohort.

Variants (flat layout ``<DS>_mlp[_pca]_cv_per_split.csv`` in each folder):
  old     Results/fmcib/local                   (old deep MLP, plain features)
  server  Results/fmcib/MLP_Results             (linear head, z-norm for MRI)
  hidden  Results/fmcib/original_znorm          (hidden-layer head, z-norm for MRI)

Usage::

    python experiments/FMCIB_paper_architecture/compare_variants.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS = ["Lipo", "Desmoid", "Liver", "GIST", "CRLM", "Melanoma"]
VARIANTS = {
    "old": REPO_ROOT / "Results" / "fmcib" / "local",
    "server": REPO_ROOT / "Results" / "fmcib" / "MLP_Results",
    "hidden": REPO_ROOT / "Results" / "fmcib" / "original_znorm",
}


def mean_auc(folder: Path, dataset: str, suffix: str) -> tuple[float, int]:
    path = folder / f"{dataset}_{suffix}_cv_per_split.csv"
    if not path.is_file():
        return float("nan"), 0
    values = pd.read_csv(path)["auroc"].dropna().to_numpy(dtype=float)
    return (float(values.mean()) if len(values) else float("nan")), len(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden-dir", type=Path, default=VARIANTS["hidden"])
    parser.add_argument("--server-dir", type=Path, default=VARIANTS["server"])
    parser.add_argument("--old-dir", type=Path, default=VARIANTS["old"])
    args = parser.parse_args()
    folders = {"old": args.old_dir, "server": args.server_dir, "hidden": args.hidden_dir}

    for suffix, label in (("mlp", "MLP"), ("mlp_pca", "MLP+PCA")):
        rows = []
        for ds in DATASETS:
            row: dict[str, object] = {"dataset": ds}
            for name, folder in folders.items():
                auc, n = mean_auc(folder, ds, suffix)
                row[name] = auc
                row[f"n_{name}"] = n
            row["hidden-server"] = row["hidden"] - row["server"]
            row["hidden-old"] = row["hidden"] - row["old"]
            rows.append(row)
        frame = pd.DataFrame(rows)
        means = {
            col: float(frame[col].mean())
            for col in ("old", "server", "hidden", "hidden-server", "hidden-old")
        }
        print(f"\n=== {label}: mean AUROC over splits ===")
        print(
            frame[
                ["dataset", "old", "server", "hidden", "hidden-server", "hidden-old",
                 "n_old", "n_server", "n_hidden"]
            ].to_string(index=False, float_format=lambda v: f"{v:.3f}")
        )
        print(
            "cohort mean: "
            + "  ".join(f"{k}={v:.3f}" for k, v in means.items())
        )


if __name__ == "__main__":
    main()
