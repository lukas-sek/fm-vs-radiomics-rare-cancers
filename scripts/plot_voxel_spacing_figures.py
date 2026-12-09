"""Paper-style WORC voxel spacing / matrix-dimension figures.

Matches the OOF hard-case look (portrait 3x2, shared fonts/DPI).

Reads ``metadata/worc_original_spacing.csv`` (from
``Voxel_spacing_analysis_worc.ipynb``) and writes:

* ``Results/benchmark_summary/figures/worc_spacing_distribution.{png,pdf}``
* ``Results/benchmark_summary/figures/worc_dimensions_distribution.{png,pdf}``

Example:

    python scripts/plot_voxel_spacing_figures.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "metadata" / "worc_original_spacing.csv"
DEFAULT_OUT = REPO_ROOT / "Results" / "benchmark_summary" / "figures"

DATASETS = ("Lipo", "Desmoid", "Liver", "GIST", "CRLM", "Melanoma")

TITLE_FS = 18
PANEL_FS = 17
LABEL_FS = 15
TICK_FS = 13
DPI = 150
PANEL_W = 4.2
PANEL_H = 3.0

SPACING_MAP = {
    "spacing_x_mm": "X (in-plane)",
    "spacing_y_mm": "Y (in-plane)",
    "spacing_z_mm": "Z (slice)",
}
SIZE_MAP = {
    "size_x": "Size X",
    "size_y": "Size Y",
    "size_z": "Size Z",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spacing-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def _style_ax(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _facet_boxplots(
    long_df: pd.DataFrame,
    *,
    value_col: str,
    order_hue: list[str],
    ylabel: str,
    title: str,
    out_stem: Path,
    palette: str,
) -> None:
    datasets = [d for d in DATASETS if d in set(long_df["dataset"])]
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
        sub = long_df.loc[long_df["dataset"] == dataset]
        sns.boxplot(
            data=sub,
            x="axis",
            y=value_col,
            order=order_hue,
            hue="axis",
            hue_order=order_hue,
            palette=palette,
            showmeans=True,
            meanprops={
                "marker": "o",
                "markerfacecolor": "white",
                "markeredgecolor": "0.2",
                "markersize": 5,
            },
            legend=False,
            ax=ax,
        )
        ax.set_title(dataset, fontsize=PANEL_FS)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel if c == 0 else "", fontsize=LABEL_FS)
        for tick in ax.get_xticklabels():
            tick.set_rotation(20)
            tick.set_ha("right")
            tick.set_fontsize(TICK_FS)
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


def plot_spacing(df: pd.DataFrame, out_stem: Path) -> None:
    spacing_df = df.melt(
        id_vars=["dataset", "patient_id"],
        value_vars=list(SPACING_MAP.keys()),
        var_name="axis",
        value_name="spacing_mm",
    )
    spacing_df["axis"] = spacing_df["axis"].map(SPACING_MAP)
    _facet_boxplots(
        spacing_df,
        value_col="spacing_mm",
        order_hue=list(SPACING_MAP.values()),
        ylabel="Voxel spacing (mm)",
        title="Original voxel spacing per axis",
        out_stem=out_stem,
        palette="Blues",
    )


def plot_dimensions(df: pd.DataFrame, out_stem: Path) -> None:
    dim_df = df.melt(
        id_vars=["dataset", "patient_id"],
        value_vars=list(SIZE_MAP.keys()),
        var_name="axis",
        value_name="size_voxels",
    )
    dim_df["axis"] = dim_df["axis"].map(SIZE_MAP)
    _facet_boxplots(
        dim_df,
        value_col="size_voxels",
        order_hue=list(SIZE_MAP.values()),
        ylabel="Matrix size (voxels)",
        title="Matrix dimensions per axis",
        out_stem=out_stem,
        palette="Greens",
    )


def main() -> None:
    args = parse_args()
    csv_path = args.spacing_csv.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not csv_path.is_file():
        raise SystemExit(
            f"Missing {csv_path}. Run Voxel_spacing_analysis_worc.ipynb "
            "through the collection cell first."
        )

    df = pd.read_csv(csv_path)
    plot_spacing(df, out_dir / "worc_spacing_distribution")
    plot_dimensions(df, out_dir / "worc_dimensions_distribution")


if __name__ == "__main__":
    main()
