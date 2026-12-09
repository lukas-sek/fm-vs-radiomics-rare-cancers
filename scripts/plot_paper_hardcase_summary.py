"""Paper-ready always-wrong table and compact all-dataset hard-case figure.

Reads:

* ``Results/benchmark_summary/always_wrong_intersection.csv``
* ``Results/benchmark_summary/always_wrong_method_counts.csv``
* ``Results/benchmark_summary/oof_patient_probability_stats.csv``

Writes:

* ``Results/benchmark_summary/always_wrong_intersection_oof.csv``
* ``Results/benchmark_summary/tab_always_wrong_intersection.tex``
* ``Results/benchmark_summary/figures/oof_hardcases_all_datasets.{png,pdf}``
  (paper: 6 cohorts × 3 methods, compact layout)
* ``Results/benchmark_summary/figures/oof_hardcases_lipo_desmoid_all_methods.{png,pdf}``
  (supplement: all OOF methods except VIT+WORC)

Table OOF columns use all methods with patient-level OOF probability
stats (WORC radiomics is intersection-only; no OOF probs). The paper
figure shows patients with ``n_methods_always_wrong >= 4`` for Lipo and
Desmoid with three representative methods.

Example:

    python scripts/plot_paper_hardcase_summary.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY_DIR = REPO_ROOT / "Results" / "benchmark_summary"

FIGURE_COHORTS = ("CRLM", "Desmoid", "GIST", "Lipo", "Liver", "Melanoma")

# Compact paper figure: one volumetric FM and COMET MIL.
PAPER_METHODS = ("ViT_mlp", "COMET_MIL")
PAPER_METHOD_TITLES = {
    "ViT_mlp": "ViT LP",
    "COMET_MIL": "CoM$^3$eT MIL",
}

# Methods retained in the intersection table and corresponding OOF stats.
ALL_METHODS = (
    "CNN_mlp",
    "CNN_mlp_pca",
    "ViT_mlp",
    "ViT_mlp_pca",
    "FMCIB_mlp",
    "FMCIB_mlp_pca",
    "FMCIB_paper_architecture",
    "FMCIB_paper_architecture_pca",
    "CNN+WORC",
    "VIT+WORC",
    "COMET_slideagg",
    "COMET_slideagg_pca",
    "COMET_MIL",
    "COMET_MIL_pca",
)
TABLE_METHODS = ALL_METHODS
OOF_PLOT_METHODS = tuple(method for method in ALL_METHODS if method != "VIT+WORC")
TABLE_METHOD_TITLES = {
    "CNN_mlp": "CNN MLP",
    "CNN_mlp_pca": "CNN MLP PCA",
    "ViT_mlp": "ViT LP",
    "ViT_mlp_pca": "ViT MLP PCA",
    "FMCIB_mlp": "FMCIB MLP",
    "FMCIB_mlp_pca": "FMCIB MLP PCA",
    "FMCIB_paper_architecture": "FMCIB paper architecture",
    "FMCIB_paper_architecture_pca": "FMCIB paper architecture + PCA",
    "CNN+WORC": "CNN+WORC",
    "VIT+WORC": "VIT+WORC",
    "COMET_slideagg": "COMET slice-agg",
    "COMET_slideagg_pca": "COMET slice-agg PCA",
    "COMET_MIL": "COMET MIL",
    "COMET_MIL_pca": "COMET MIL PCA",
}

LABEL_COLORS = {0: "tab:blue", 1: "tab:orange"}
LABEL_NAMES = {0: "Label 0", 1: "Label 1"}
MIN_ALWAYS_WRONG = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--summary-dir", type=Path, default=DEFAULT_SUMMARY_DIR)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument(
        "--min-always-wrong",
        type=int,
        default=MIN_ALWAYS_WRONG,
        help="Hard-case threshold for the focused figure (default: 4).",
    )
    return parser.parse_args()


def _fmt_mean_sd(mean: float, std: float | None) -> str:
    if pd.isna(std):
        return f"{mean:.3f}"
    return f"{mean:.3f} $\\pm$ {std:.3f}"


def _fmt_mean_sd_plain(mean: float, std: float | None) -> str:
    if pd.isna(std):
        return f"{mean:.3f}"
    return f"{mean:.3f} ± {std:.3f}"


def build_intersection_table(
    intersection: pd.DataFrame, oof: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, row in intersection.iterrows():
        dataset = str(row["dataset"])
        patient_id = str(row["patient_id"])
        label = int(row["label"])
        out: dict[str, object] = {
            "dataset": dataset,
            "patient_id": patient_id,
            "label": label,
            "n_methods_always_wrong": int(row["n_methods_always_wrong"]),
        }
        for method in TABLE_METHODS:
            sub = oof.loc[
                (oof["dataset"] == dataset)
                & (oof["patient_id"] == patient_id)
                & (oof["method"] == method)
            ]
            if sub.empty:
                raise SystemExit(
                    f"Missing OOF stats for {dataset}/{patient_id}/{method}"
                )
            mean = float(sub["prob_mean"].iloc[0])
            std = sub["prob_std"].iloc[0]
            std_f = float(std) if pd.notna(std) else None
            out[f"{method}_prob_mean"] = mean
            out[f"{method}_prob_std"] = std_f if std_f is not None else np.nan
            out[f"{method}_oof"] = _fmt_mean_sd_plain(mean, std_f)
        rows.append(out)

    cols = (
        ["dataset", "patient_id", "label", "n_methods_always_wrong"]
        + [f"{m}_prob_mean" for m in TABLE_METHODS]
        + [f"{m}_prob_std" for m in TABLE_METHODS]
        + [f"{m}_oof" for m in TABLE_METHODS]
    )
    return pd.DataFrame(rows, columns=cols)


def write_intersection_tex(table: pd.DataFrame, path: Path) -> None:
    method_titles = [TABLE_METHOD_TITLES[m] for m in TABLE_METHODS]
    n_oof = len(TABLE_METHODS)
    col_spec = "@{}lll" + ("c" * n_oof) + "@{}"
    header = (
        "Cohort & Lesion ID & Label & "
        + " & ".join(f"{t}" for t in method_titles)
        + r" \\"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        (
            r"\caption{Lesions always misclassified by all compared methods "
            r"(threshold $0.5$ on every out-of-fold test appearance; WORC "
            r"radiomics via \texttt{Rankings[Always wrong]}). "
            r"Columns are mean $\pm$ SD of the predicted class-1 "
            r"probability over test-set appearances for each OOF method "
            r"(WORC radiomics has no probability scores).}"
        ),
        r"\label{tab:always_wrong_intersection}",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for _, row in table.iterrows():
        cells = [
            str(row["dataset"]),
            f"\\texttt{{{row['patient_id']}}}",
            str(int(row["label"])),
        ]
        for method in TABLE_METHODS:
            cells.append(
                _fmt_mean_sd(
                    float(row[f"{method}_prob_mean"]),
                    row[f"{method}_prob_std"]
                    if pd.notna(row[f"{method}_prob_std"])
                    else None,
                )
            )
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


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
    title: str,
    title_fontsize: float,
    tick_fontsize: float,
    id_fontsize: float,
    id_rotation: float,
    markersize: float,
    short_ids: bool,
) -> None:
    ax.axhline(0.5, color="0.45", linestyle="--", linewidth=1.0, zorder=0)
    if sub.empty:
        ax.set_title(title, fontsize=title_fontsize)
        ax.set_ylim(-0.05, 1.05)
        ax.text(
            0.5,
            0.5,
            "No hard cases",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=max(tick_fontsize - 2, 7),
            color="0.45",
        )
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
            elinewidth=1.0,
            capsize=2.5,
            markersize=markersize,
            alpha=0.9,
            label=LABEL_NAMES[label],
            zorder=2,
        )

    for _, row in sub.iterrows():
        key = (str(row["dataset"]), str(row["patient_id"]))
        if key not in inter_keys:
            continue
        ax.scatter(
            [row["x"]],
            [row["prob_mean"]],
            s=markersize * 14,
            facecolors="none",
            edgecolors="black",
            linewidths=1.4,
            zorder=3,
        )

    ax.set_title(title, fontsize=title_fontsize)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(-1, max(len(sub) - 1, 0) + 1)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
    if short_ids:
        labels = [
            str(pid).split("-", 1)[-1] if "-" in str(pid) else str(pid)
            for pid in sub["patient_id"]
        ]
    else:
        labels = [str(pid) for pid in sub["patient_id"]]
    ax.set_xticks(list(sub["x"]))
    ax.set_xticklabels(labels, fontsize=id_fontsize)
    for tick in ax.get_xticklabels():
        tick.set_rotation(id_rotation)
        if id_rotation == 90:
            # Align the rotated box by its top edge so the digits sit under the axis.
            tick.set_ha("center")
            tick.set_va("top")
            tick.set_rotation_mode("default")
        else:
            tick.set_ha("right")
            tick.set_va("top")
            tick.set_rotation_mode("anchor")
    ax.tick_params(axis="x", pad=12, length=3)
    ax.tick_params(axis="y", labelsize=tick_fontsize)


def plot_lipo_desmoid_hardcases(
    merged: pd.DataFrame,
    inter_keys: set[tuple[str, str]],
    out_stem: Path,
    *,
    methods: tuple[str, ...],
    method_titles: dict[str, str] | None,
    dataset_groups: tuple[tuple[str, ...], ...] | None,
    methods_as_rows: bool,
    dpi: int,
    min_always_wrong: int,
    panel_w: float,
    panel_h: float,
    title_fontsize: float,
    label_fontsize: float,
    ylabel_fontsize: float,
    tick_fontsize: float,
    id_fontsize: float,
    id_rotation: float,
    markersize: float,
    short_ids: bool,
) -> None:
    hard = merged.loc[
        (merged["dataset"].isin(FIGURE_COHORTS))
        & (merged["n_methods_always_wrong"] >= min_always_wrong)
        & (merged["method"].isin(methods))
    ].copy()
    hard["prob_std"] = hard["prob_std"].fillna(0.0)

    titles = method_titles or {m: m for m in methods}
    groups = dataset_groups or (FIGURE_COHORTS,)
    if methods_as_rows:
        datasets = tuple(dataset for group in groups for dataset in group)
        n_rows = len(methods)
        n_cols = len(datasets)
        # Match the per-label spacing of the smallest cohort (Lipo), whose
        # 45-degree IDs do not overlap, so wider cohorts stay at the same angle.
        label_counts = [
            max(
                int(((hard["dataset"] == dataset) & (hard["method"] == method)).sum())
                for method in methods
            )
            for dataset in datasets
        ]
        reference = max(min(label_counts), 1)
        column_widths = [panel_w * max(n_labels, 1) / reference for n_labels in label_counts]
    else:
        n_rows = max(map(len, groups))
        n_cols = len(groups) * len(methods)
        column_widths = [panel_w] * n_cols
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(sum(column_widths), panel_h * n_rows),
        sharey=True,
        dpi=dpi,
        squeeze=False,
        gridspec_kw={"width_ratios": column_widths},
    )
    if methods_as_rows:
        for i, method in enumerate(methods):
            for j, dataset in enumerate(datasets):
                ax = axes[i, j]
                sub = _panel_frame(hard, dataset, method)
                _draw_panel(
                    ax,
                    sub,
                    inter_keys,
                    title=dataset if i == 0 else "",
                    title_fontsize=title_fontsize,
                    tick_fontsize=tick_fontsize,
                    id_fontsize=id_fontsize,
                    id_rotation=id_rotation,
                    markersize=markersize,
                    short_ids=short_ids,
                )
                if j == 0:
                    ax.set_ylabel(
                        titles[method],
                        fontsize=label_fontsize,
                    )
    else:
        for group_index, group in enumerate(groups):
            for i, dataset in enumerate(group):
                for method_index, method in enumerate(methods):
                    j = group_index * len(methods) + method_index
                    ax = axes[i, j]
                    sub = _panel_frame(hard, dataset, method)
                    _draw_panel(
                        ax,
                        sub,
                        inter_keys,
                        title=f"{dataset}\n{titles[method]}",
                        title_fontsize=title_fontsize,
                        tick_fontsize=tick_fontsize,
                        id_fontsize=id_fontsize,
                        id_rotation=id_rotation,
                        markersize=markersize,
                        short_ids=short_ids,
                    )

    fig.tight_layout(rect=(0.0, 0.11, 1.0, 1.0), h_pad=2.4)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    left_edges = []
    for ax in axes[:, 0]:
        for artist in (ax.yaxis.label, *ax.get_yticklabels()):
            bounds = artist.get_window_extent(renderer)
            if bounds.width > 0 and bounds.height > 0:
                left_edges.append(bounds.x0)
    label_left = min(left_edges)
    y_center = (
        axes[-1, 0].get_position().y0 + axes[0, 0].get_position().y1
    ) / 2
    oof_label = fig.text(
        0.0,
        y_center,
        "OOF probability",
        rotation=90,
        va="center",
        ha="center",
        fontsize=ylabel_fontsize,
    )
    fig.canvas.draw()
    oof_bounds = oof_label.get_window_extent(renderer)
    pad_px = 0.06 * fig.dpi
    shift_px = (label_left - pad_px) - oof_bounds.x1
    oof_label.set_x(shift_px / fig.bbox.width)
    legend_handles = (
        Line2D([0], [0], marker="o", linestyle="", color=LABEL_COLORS[0], markersize=markersize),
        Line2D([0], [0], marker="o", linestyle="", color=LABEL_COLORS[1], markersize=markersize),
    )
    fig.legend(
            legend_handles,
            [LABEL_NAMES[0], LABEL_NAMES[1]],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.015),
            ncol=2,
            fontsize=label_fontsize,
            frameon=False,
        )

    for ext in ("png", "pdf"):
        path = out_stem.with_suffix(f".{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"Wrote {path.relative_to(REPO_ROOT)}")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    summary_dir = args.summary_dir.resolve()
    figures_dir = summary_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    inter_path = summary_dir / "always_wrong_intersection.csv"
    counts_path = summary_dir / "always_wrong_method_counts.csv"
    oof_path = summary_dir / "oof_patient_probability_stats.csv"
    for path in (inter_path, counts_path, oof_path):
        if not path.is_file():
            raise SystemExit(f"Missing {path}")

    intersection = pd.read_csv(inter_path)
    counts = pd.read_csv(counts_path)
    oof = pd.read_csv(oof_path)

    table = build_intersection_table(intersection, oof)
    csv_out = summary_dir / "always_wrong_intersection_oof.csv"
    tex_out = summary_dir / "tab_always_wrong_intersection.tex"
    table.to_csv(csv_out, index=False)
    write_intersection_tex(table, tex_out)
    print(f"Wrote {csv_out.relative_to(REPO_ROOT)} ({len(table)} rows)")
    print(f"Wrote {tex_out.relative_to(REPO_ROOT)}")

    merged = oof.merge(
        counts[["dataset", "patient_id", "n_methods_always_wrong"]],
        on=["dataset", "patient_id"],
        how="left",
    )
    merged["n_methods_always_wrong"] = (
        merged["n_methods_always_wrong"].fillna(0).astype(int)
    )
    inter_keys = set(
        zip(intersection["dataset"].astype(str), intersection["patient_id"].astype(str))
    )

    # Main-text figure: methods as rows, with dataset headings across the top.
    plot_lipo_desmoid_hardcases(
        merged,
        inter_keys,
        figures_dir / "oof_hardcases_all_datasets",
        methods=PAPER_METHODS,
        method_titles=PAPER_METHOD_TITLES,
        dataset_groups=(("Lipo", "Desmoid", "GIST"),),
        methods_as_rows=True,
        dpi=args.dpi,
        min_always_wrong=6,
        panel_w=4.6,
        panel_h=3.1,
        title_fontsize=26,
        label_fontsize=22,
        ylabel_fontsize=24,
        tick_fontsize=18,
        id_fontsize=14,
        id_rotation=90,
        markersize=8.0,
        short_ids=True,
    )

    # Supplement: all methods (cohorts × methods, compact).
    plot_lipo_desmoid_hardcases(
        merged,
        inter_keys,
        figures_dir / "oof_hardcases_lipo_desmoid_all_methods",
        methods=OOF_PLOT_METHODS,
        method_titles=None,
        dataset_groups=None,
        methods_as_rows=False,
        dpi=args.dpi,
        min_always_wrong=args.min_always_wrong,
        panel_w=3.5,
        panel_h=2.5,
        title_fontsize=17,
        label_fontsize=14,
        ylabel_fontsize=20,
        tick_fontsize=12,
        id_fontsize=9,
        id_rotation=45,
        markersize=5.0,
        short_ids=True,
    )


if __name__ == "__main__":
    main()
