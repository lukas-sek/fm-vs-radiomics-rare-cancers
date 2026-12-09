"""Paper-style lesion volume / axis-extent figures (match OOF hard-case look).

Reads ``Results/benchmark_summary/lesion_metrics.csv`` (written by the notebook)
and writes portrait 3x2 matplotlib figures under
``Results/benchmark_summary/figures/``:

* ``lesion_volume_distribution.{png,pdf}``
* ``lesion_extent_by_plane.{png,pdf}``

Example:

    python scripts/plot_lesion_volume_axis_figures.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "Results" / "benchmark_summary" / "lesion_metrics.csv"
DEFAULT_OUT = REPO_ROOT / "Results" / "benchmark_summary" / "figures"

DATASETS = ("Lipo", "Desmoid", "Liver", "GIST", "CRLM", "Melanoma")
PLANES = ("Sagittal", "Coronal", "Axial")

# Same paper typography as plot_paper_hardcase_summary.py
TITLE_FS = 18
PANEL_FS = 17
LABEL_FS = 15
TICK_FS = 13
DPI = 150
PANEL_W = 4.2
PANEL_H = 3.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--metrics-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def _style_ax(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_volume(df: pd.DataFrame, out_stem: Path) -> None:
    datasets = [d for d in DATASETS if d in set(df["dataset"])]
    n_rows, n_cols = 2, 3
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(PANEL_W * n_cols, PANEL_H * n_rows),
        dpi=DPI,
        squeeze=False,
    )
    for idx, dataset in enumerate(datasets):
        r, c = divmod(idx, n_cols)
        ax = axes[r, c]
        sub = df.loc[df["dataset"] == dataset, "volume_cm3"]
        sns.kdeplot(x=sub, ax=ax, cut=0, fill=True, alpha=0.35, linewidth=1.8, color="C0")
        # Mark mean (same statistic as lesion_metrics_mean_sd.csv).
        ax.axvline(float(sub.mean()), color="0.15", linestyle="--", linewidth=1.2, zorder=3)
        ax.set_title(dataset, fontsize=PANEL_FS)
        ax.set_xlabel("Lesion volume (cm³)" if r == n_rows - 1 else "", fontsize=LABEL_FS)
        ax.set_ylabel("Density" if c == 0 else "", fontsize=LABEL_FS)
        _style_ax(ax)

    for idx in range(len(datasets), n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r, c].axis("off")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = out_stem.with_suffix(f".{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Wrote {path.relative_to(REPO_ROOT)}")
    plt.close(fig)


def plot_extent(df: pd.DataFrame, out_stem: Path) -> None:
    datasets = [d for d in DATASETS if d in set(df["dataset"])]
    long = df.melt(
        id_vars=["dataset", "patient_id"],
        value_vars=list(PLANES),
        var_name="Plane",
        value_name="Length (mm)",
    )
    n_rows, n_cols = 2, 3
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(PANEL_W * n_cols, PANEL_H * n_rows),
        dpi=DPI,
        squeeze=False,
    )
    for idx, dataset in enumerate(datasets):
        r, c = divmod(idx, n_cols)
        ax = axes[r, c]
        sub = long.loc[long["dataset"] == dataset]
        sns.violinplot(
            data=sub,
            x="Length (mm)",
            y="Plane",
            hue="Plane",
            order=list(PLANES),
            hue_order=list(PLANES),
            orient="h",
            inner=None,
            cut=0,
            palette="Set2",
            legend=False,
            ax=ax,
        )
        # Overlay mean ± SD so the figure matches lesion_metrics_mean_sd.csv
        # (violin shape alone shows the full distribution; dashed quartile
        # lines previously looked unlike the table means on skewed data).
        means = [
            float(sub.loc[sub["Plane"] == plane, "Length (mm)"].mean())
            for plane in PLANES
        ]
        stds = [
            float(sub.loc[sub["Plane"] == plane, "Length (mm)"].std(ddof=1))
            for plane in PLANES
        ]
        ax.errorbar(
            means,
            list(range(len(PLANES))),
            xerr=stds,
            fmt="D",
            color="0.1",
            ecolor="0.1",
            elinewidth=1.2,
            capsize=3.0,
            markersize=5.5,
            zorder=4,
        )
        ax.set_title(dataset, fontsize=PANEL_FS)
        ax.set_xlabel("Length (mm)" if r == n_rows - 1 else "", fontsize=LABEL_FS)
        ax.set_ylabel("Plane" if c == 0 else "", fontsize=LABEL_FS)
        _style_ax(ax)

    for idx in range(len(datasets), n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r, c].axis("off")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = out_stem.with_suffix(f".{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Wrote {path.relative_to(REPO_ROOT)}")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    csv_path = args.metrics_csv.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not csv_path.is_file():
        raise SystemExit(
            f"Missing {csv_path}. Run worc_lesion_volume_axis_analysis.ipynb "
            "through the metrics cell first."
        )

    df = pd.read_csv(csv_path)
    plot_volume(df, out_dir / "lesion_volume_distribution")
    plot_extent(df, out_dir / "lesion_extent_by_plane")


if __name__ == "__main__":
    main()
