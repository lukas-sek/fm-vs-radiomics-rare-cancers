"""Plot per-patient OOF probability mean +/- SD for main methods.

Includes MLP/COMET heads, FMCIB MLP variants, and CNN+WORC
(WORC algorithm, not NN finetuning).

Reads:

* ``Results/benchmark_summary/oof_patient_probability_stats.csv``
* ``Results/benchmark_summary/always_wrong_method_counts.csv``

Writes under ``Results/benchmark_summary/figures/``:

* ``oof_patient_prob_mean_sd.{png,pdf}`` — all patients, one panel per
  (dataset, method); points colored by label; decision threshold at 0.5;
  always-wrong intersection patients marked with black edges.
* ``oof_patient_prob_mean_sd_hardcases.{png,pdf}`` — same layout, but only
  patients with ``n_methods_always_wrong >= --min-always-wrong`` (default 4);
  patient IDs as x-tick labels when few enough.

Example:

    python scripts/plot_oof_patient_probability.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATS = (
    REPO_ROOT / "Results" / "benchmark_summary" / "oof_patient_probability_stats.csv"
)
DEFAULT_COUNTS = (
    REPO_ROOT / "Results" / "benchmark_summary" / "always_wrong_method_counts.csv"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "Results" / "benchmark_summary" / "figures"

DATASETS = ("Lipo", "Desmoid", "Liver", "GIST", "CRLM", "Melanoma")
METHODS = (
    "CNN_mlp",
    "CNN_mlp_pca",
    "ViT_mlp",
    "ViT_mlp_pca",
    "FMCIB_mlp",
    "FMCIB_mlp_pca",
    "FMCIB_paper_architecture",
    "FMCIB_paper_architecture_pca",
    "CNN+WORC",
    "COMET_slideagg",
    "COMET_slideagg_pca",
    "COMET_MIL",
    "COMET_MIL_pca",
)

LABEL_COLORS = {0: "tab:blue", 1: "tab:orange"}
LABEL_NAMES = {0: "Label 0", 1: "Label 1"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stats-csv", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--counts-csv", type=Path, default=DEFAULT_COUNTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--min-always-wrong",
        type=int,
        default=4,
        help="Minimum n_methods_always_wrong for the hard-case figure.",
    )
    parser.add_argument("--dpi", type=int, default=150)
    return parser.parse_args()


def _prepare(
    stats: pd.DataFrame, counts: pd.DataFrame
) -> tuple[pd.DataFrame, set[tuple[str, str]]]:
    merged = stats.merge(
        counts[["dataset", "patient_id", "n_methods_always_wrong"]],
        on=["dataset", "patient_id"],
        how="left",
    )
    merged["n_methods_always_wrong"] = (
        merged["n_methods_always_wrong"].fillna(0).astype(int)
    )
    merged["prob_std"] = merged["prob_std"].fillna(0.0)

    n_methods_total = int(
        counts["n_methods_always_wrong"].max()
    ) if not counts.empty else 0
    intersection = counts.loc[
        counts["n_methods_always_wrong"] == n_methods_total,
        ["dataset", "patient_id"],
    ]
    inter_keys = set(zip(intersection["dataset"], intersection["patient_id"]))
    return merged, inter_keys


def _panel_frame(frame: pd.DataFrame, dataset: str, method: str) -> pd.DataFrame:
    sub = frame.loc[
        (frame["dataset"] == dataset) & (frame["method"] == method)
    ].copy()
    sub = sub.sort_values(["label", "prob_mean", "patient_id"]).reset_index(drop=True)
    sub["x"] = np.arange(len(sub))
    return sub


def _draw_panel(
    ax: plt.Axes,
    sub: pd.DataFrame,
    inter_keys: set[tuple[str, str]],
    *,
    show_ids: bool,
    title: str,
) -> None:
    ax.axhline(0.5, color="0.45", linestyle="--", linewidth=0.9, zorder=0)
    if sub.empty:
        ax.set_title(title, fontsize=16)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks([])
        return

    for label, color in LABEL_COLORS.items():
        part = sub.loc[sub["label"] == label]
        if part.empty:
            continue
        ax.errorbar(
            part["x"],
            part["prob_mean"],
            yerr=part["prob_std"],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=0.7,
            capsize=1.5,
            markersize=4.5,
            alpha=0.85,
            label=LABEL_NAMES[label],
            zorder=2,
        )

    # Highlight intersection hard cases (always wrong in all methods).
    for _, row in sub.iterrows():
        key = (str(row["dataset"]), str(row["patient_id"]))
        if key not in inter_keys:
            continue
        ax.scatter(
            [row["x"]],
            [row["prob_mean"]],
            s=42,
            facecolors="none",
            edgecolors="black",
            linewidths=1.2,
            zorder=3,
        )

    ax.set_title(title, fontsize=16)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(-1, max(len(sub) - 1, 0) + 1)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.7)

    if show_ids and len(sub) <= 40:
        tick_step = max(1, int(np.ceil(len(sub) / 14)))
        tick_rows = sub.iloc[::tick_step]
        ax.set_xticks(tick_rows["x"])
        ax.set_xticklabels(tick_rows["patient_id"], rotation=90, fontsize=11)
    else:
        ax.set_xticks([])


def plot_grid(
    frame: pd.DataFrame,
    inter_keys: set[tuple[str, str]],
    out_stem: Path,
    *,
    dpi: int,
    show_ids: bool,
    title: str,
) -> None:
    n_rows = len(METHODS)
    n_cols = len(DATASETS)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.0 * n_cols, 2.4 * n_rows),
        sharey=True,
        dpi=dpi,
        squeeze=False,
    )
    fig.suptitle(title, fontsize=20, y=1.01)

    legend_handles = None
    for i, method in enumerate(METHODS):
        for j, dataset in enumerate(DATASETS):
            ax = axes[i, j]
            sub = _panel_frame(frame, dataset, method)
            panel_title = dataset if i == 0 else ""
            _draw_panel(
                ax,
                sub,
                inter_keys,
                show_ids=show_ids,
                title=panel_title,
            )
            if j == 0:
                ax.set_ylabel(method, fontsize=15)
            if i == n_rows - 1 and not show_ids:
                ax.set_xlabel("patients (sorted)", fontsize=15)
            ax.tick_params(axis="y", labelsize=12)

            if legend_handles is None:
                handles, labels = ax.get_legend_handles_labels()
                if handles:
                    legend_handles = (handles, labels)

    if legend_handles is not None:
        fig.legend(
            legend_handles[0],
            legend_handles[1],
            loc="upper right",
            ncol=2,
            fontsize=15,
            frameon=False,
        )

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = out_stem.with_suffix(f".{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Wrote {path.relative_to(REPO_ROOT)}")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    stats_path = args.stats_csv.resolve()
    counts_path = args.counts_csv.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not stats_path.is_file():
        raise SystemExit(
            f"Missing {stats_path}. Run scripts/analyze_oof_patient_probability_stats.py first."
        )
    if not counts_path.is_file():
        raise SystemExit(
            f"Missing {counts_path}. Run scripts/analyze_always_wrong_patients.py first."
        )

    stats = pd.read_csv(stats_path)
    counts = pd.read_csv(counts_path)
    merged, inter_keys = _prepare(stats, counts)

    plot_grid(
        merged,
        inter_keys,
        output_dir / "oof_patient_prob_mean_sd",
        dpi=args.dpi,
        show_ids=False,
        title="OOF probability mean ± SD per patient (all lesions)",
    )

    hard = merged.loc[
        merged["n_methods_always_wrong"] >= args.min_always_wrong
    ].copy()
    plot_grid(
        hard,
        inter_keys,
        output_dir / "oof_patient_prob_mean_sd_hardcases",
        dpi=args.dpi,
        show_ids=True,
        title=(
            f"OOF probability mean ± SD — hard cases "
            f"(always wrong in ≥{args.min_always_wrong} methods)"
        ),
    )


if __name__ == "__main__":
    main()
