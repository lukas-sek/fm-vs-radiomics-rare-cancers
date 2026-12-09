"""Paired per-split ROC-AUC benchmark analysis (100-split + 5-split).

Reads ``Results/benchmark_summary/all_methods_per_split_auc.csv`` and runs:

* Part 1 (N=100): Nadeau–Bengio corrected paired t-tests + Wilcoxon vs WORC,
  Holm within dataset (separately for NB and Wilcoxon), Friedman/Nemenyi ranks,
  targeted contrasts.
* Part 2 (N=5): paired t-tests vs WORC on matched splits 0–4 (including WORC
  on nnFoundation features), Holm within dataset, Friedman ranks.
* Per-method (cross-cohort): Demšar Friedman/Iman–Davenport + Nemenyi on
  cohort-mean AUCs (datasets as blocks), and Holm-adjusted Wilcoxon vs WORC
  across the six cohorts.
* Wilcoxon–Holm tables: within-dataset Wilcoxon signed-rank vs WORC with
  Holm–Bonferroni across the non-WORC methods in each cohort.
* Paired $t$-test tables (N=5): AUC + unadjusted / Holm-adjusted paired
  $t$ $p$-values vs WORC (``tab_paired_ttest_*_n5.tex``).

Writes CSVs and LaTeX tables under ``Results/benchmark_summary/``.

Example::

    python scripts/analyze_paired_auc_benchmark.py
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PER_SPLIT = REPO_ROOT / "Results" / "benchmark_summary" / "all_methods_per_split_auc.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "Results" / "benchmark_summary"

DATASETS = ("Lipo", "Desmoid", "Liver", "GIST", "CRLM", "Melanoma")
REFERENCE = "WORC_radiomics"
N_TEST_OVER_N_TRAIN = 0.25  # 80/20 split ratio
ALPHA = 0.05
FT_SPLITS = (0, 1, 2, 3, 4)

METHODS_N100 = (
    "WORC_radiomics",
    "CNN_mlp",
    "CNN_mlp_pca",
    "ViT_mlp",
    "ViT_mlp_pca",
    "COMET_slideagg",
    "COMET_slideagg_pca",
    "COMET_MIL",
    "COMET_MIL_pca",
    "FMCIB_mlp",
    "FMCIB_mlp_pca",
    "FMCIB_paper_architecture",
    "FMCIB_paper_architecture_pca",
)
METHODS_N5 = METHODS_N100 + ("CNN_WORC_FT", "ViT_WORC_FT")

DISPLAY_NAME = {
    "WORC_radiomics": "WORC radiomics",
    "CNN_mlp": "CNN MLP",
    "CNN_mlp_pca": "CNN MLP+PCA",
    "ViT_mlp": "ViT MLP",
    "ViT_mlp_pca": "ViT MLP+PCA",
    "COMET_slideagg": "COMET slide-agg",
    "COMET_slideagg_pca": "COMET slide-agg+PCA",
    "COMET_MIL": "COMET MIL",
    "COMET_MIL_pca": "COMET MIL+PCA",
    "FMCIB_mlp": "FMCIB MLP",
    "FMCIB_mlp_pca": "FMCIB MLP+PCA",
    "FMCIB_paper_architecture": "FMCIB paper architecture",
    "FMCIB_paper_architecture_pca": "FMCIB paper architecture + PCA",
    # Internal ID keeps *_WORC_FT for CSV compatibility; these are WORC AutoML
    # classifiers on frozen nnFoundation features — not model fine-tuning.
    "CNN_WORC_FT": "WORC (CNN feats)",
    "ViT_WORC_FT": "WORC (ViT feats)",
}

# (section header, methods in row order)
GROUPS_N100 = (
    ("Handcrafted Radiomics", ("WORC_radiomics",)),
    (
        "3D Volumetric Foundation Models",
        (
            "CNN_mlp",
            "CNN_mlp_pca",
            "ViT_mlp",
            "ViT_mlp_pca",
            "FMCIB_mlp",
            "FMCIB_mlp_pca",
            "FMCIB_paper_architecture",
            "FMCIB_paper_architecture_pca",
        ),
    ),
    (
        "2D Slice-Based Foundation Models",
        ("COMET_slideagg", "COMET_slideagg_pca", "COMET_MIL", "COMET_MIL_pca"),
    ),
)
GROUPS_N5 = (
    ("Handcrafted Radiomics", ("WORC_radiomics",)),
    (
        "3D Volumetric Foundation Models",
        (
            "CNN_mlp",
            "CNN_mlp_pca",
            "ViT_mlp",
            "ViT_mlp_pca",
            "FMCIB_mlp",
            "FMCIB_mlp_pca",
            "FMCIB_paper_architecture",
            "FMCIB_paper_architecture_pca",
            "CNN_WORC_FT",
            "ViT_WORC_FT",
        ),
    ),
    (
        "2D Slice-Based Foundation Models",
        ("COMET_slideagg", "COMET_slideagg_pca", "COMET_MIL", "COMET_MIL_pca"),
    ),
)

CONTRASTS = (
    ("ViT_mlp", "CNN_mlp", "ViT_mlp - CNN_mlp"),
    ("CNN_mlp", "CNN_mlp_pca", "CNN_mlp - CNN_mlp_pca"),
    ("ViT_mlp", "ViT_mlp_pca", "ViT_mlp - ViT_mlp_pca"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--per-split-csv",
        type=Path,
        default=DEFAULT_PER_SPLIT,
        help="Long per-split AUC table (default: Results/benchmark_summary/...).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for CSVs and LaTeX tables.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rebuild all_methods_per_split_auc.csv via run_worc_method_benchmark.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=ALPHA,
        help="Family-wise error rate for Holm / Nemenyi (default: 0.05).",
    )
    parser.add_argument(
        "--n-test-over-n-train",
        type=float,
        default=N_TEST_OVER_N_TRAIN,
        help="Nadeau–Bengio overlap ratio n_test/n_train (default: 0.25).",
    )
    return parser.parse_args()


def _load_nemenyi_helpers():
    """Import Q_ALPHA_05 and nemenyi_groups from evaluate_mlp_benchmark.py."""
    path = Path(__file__).resolve().parent / "evaluate_mlp_benchmark.py"
    spec = importlib.util.spec_from_file_location("evaluate_mlp_benchmark", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot load Nemenyi helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["evaluate_mlp_benchmark"] = module
    spec.loader.exec_module(module)
    return module.Q_ALPHA_05, module.nemenyi_groups


Q_ALPHA_05, nemenyi_groups = _load_nemenyi_helpers()


def refresh_per_split_csv(output_csv: Path) -> None:
    """Call the existing aggregator to regenerate the long per-split table."""
    bench_path = Path(__file__).resolve().parent / "run_worc_method_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_worc_method_benchmark", bench_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot load aggregator from {bench_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.parse_args([])
    args.output_dir = output_csv.parent
    per_split = module.aggregate_per_split(args)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    per_split.to_csv(output_csv, index=False)
    print(f"Refreshed {output_csv} ({len(per_split)} rows)")


def load_per_split(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"Per-split CSV not found: {path}")
    df = pd.read_csv(path)
    required = {"dataset", "method", "split", "auc"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"{path} missing columns: {sorted(missing)}")
    df = df.copy()
    df["dataset"] = df["dataset"].astype(str)
    df["method"] = df["method"].astype(str)
    df["split"] = df["split"].astype(int)
    df["auc"] = df["auc"].astype(float)
    return df


def pivot_methods(
    per_split: pd.DataFrame,
    methods: tuple[str, ...],
    splits: tuple[int, ...] | None = None,
) -> dict[str, pd.DataFrame]:
    """Return dataset → split×method AUC pivot with complete paired rows only."""
    pivots: dict[str, pd.DataFrame] = {}
    for dataset in DATASETS:
        sub = per_split[
            (per_split["dataset"] == dataset) & (per_split["method"].isin(methods))
        ]
        if splits is not None:
            sub = sub[sub["split"].isin(splits)]
        if sub.empty:
            raise SystemExit(f"No rows for {dataset} with methods {methods}")
        pivot = (
            sub.pivot_table(index="split", columns="method", values="auc", aggfunc="first")
            .sort_index()
        )
        missing_methods = [m for m in methods if m not in pivot.columns]
        if missing_methods:
            raise SystemExit(f"{dataset}: missing methods {missing_methods}")
        pivot = pivot[list(methods)].dropna(how="any")
        if pivot.empty:
            raise SystemExit(f"{dataset}: no overlapping splits for {methods}")
        pivots[dataset] = pivot
    return pivots


def nadeau_bengio_ttest(
    delta: np.ndarray,
    n_test_over_n_train: float,
) -> tuple[float, float, float, float, float]:
    """Return mean_delta, t_stat, p_two_sided, ci_low, ci_high (NB-corrected SE)."""
    delta = np.asarray(delta, dtype=float)
    n = len(delta)
    if n < 2:
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    mean_d = float(np.mean(delta))
    var_d = float(np.var(delta, ddof=1))
    se = np.sqrt((1.0 / n + n_test_over_n_train) * var_d)
    if se == 0.0 or not np.isfinite(se):
        t_stat = 0.0 if mean_d == 0.0 else np.inf * np.sign(mean_d)
        p_value = 1.0 if mean_d == 0.0 else 0.0
        return mean_d, float(t_stat), p_value, mean_d, mean_d
    t_stat = mean_d / se
    df = n - 1
    p_value = float(2.0 * stats.t.sf(np.abs(t_stat), df))
    t_crit = float(stats.t.ppf(1.0 - ALPHA / 2.0, df))
    ci_low = mean_d - t_crit * se
    ci_high = mean_d + t_crit * se
    return mean_d, float(t_stat), p_value, float(ci_low), float(ci_high)


def paired_wilcoxon_p(delta: np.ndarray) -> float:
    delta = np.asarray(delta, dtype=float)
    if np.allclose(delta, 0.0):
        return 1.0
    # Prefer zsplit for zero differences; fall back for older scipy.
    try:
        result = stats.wilcoxon(delta, alternative="two-sided", zero_method="zsplit")
    except TypeError:
        result = stats.wilcoxon(delta, alternative="two-sided", zero_method="wilcox")
    except ValueError:
        # All differences zero after dropping zeros under wilcox
        return 1.0
    return float(result.pvalue)


def paired_ttest(delta: np.ndarray) -> tuple[float, float, float]:
    """Standard paired t-test on differences. Returns mean, t, p."""
    delta = np.asarray(delta, dtype=float)
    n = len(delta)
    if n < 2:
        return float("nan"), float("nan"), float("nan")
    mean_d = float(np.mean(delta))
    if np.allclose(delta, mean_d) and mean_d == 0.0:
        return 0.0, 0.0, 1.0
    t_stat, p_value = stats.ttest_1samp(delta, popmean=0.0)
    return mean_d, float(t_stat), float(p_value)


def apply_holm(p_values: list[float]) -> np.ndarray:
    if not p_values:
        return np.asarray([], dtype=float)
    _, adj, _, _ = multipletests(p_values, alpha=ALPHA, method="holm")
    return np.asarray(adj, dtype=float)


def paired_vs_reference(
    pivots: dict[str, pd.DataFrame],
    reference: str,
    methods: tuple[str, ...],
    *,
    use_nadeau_bengio: bool,
    n_test_over_n_train: float,
) -> pd.DataFrame:
    """Per-dataset paired comparisons of each non-reference method vs reference."""
    competitors = [m for m in methods if m != reference]
    rows: list[dict[str, object]] = []
    for dataset, pivot in pivots.items():
        ref = pivot[reference].to_numpy(dtype=float)
        raw_rows: list[dict[str, object]] = []
        for method in competitors:
            delta = pivot[method].to_numpy(dtype=float) - ref
            mean_auc = float(pivot[method].mean())
            std_auc = float(pivot[method].std(ddof=1))
            mean_ref = float(pivot[reference].mean())
            std_ref = float(pivot[reference].std(ddof=1))
            wilcox_p = paired_wilcoxon_p(delta)
            if use_nadeau_bengio:
                mean_d, t_stat, p_raw, ci_lo, ci_hi = nadeau_bengio_ttest(
                    delta, n_test_over_n_train
                )
                test_name = "nadeau_bengio_corrected_paired_t"
            else:
                mean_d, t_stat, p_raw = paired_ttest(delta)
                # Ordinary paired-t CI (uncorrected SE)
                n = len(delta)
                se = float(np.std(delta, ddof=1) / np.sqrt(n))
                t_crit = float(stats.t.ppf(1.0 - ALPHA / 2.0, n - 1))
                ci_lo, ci_hi = mean_d - t_crit * se, mean_d + t_crit * se
                test_name = "paired_t"
            raw_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "reference": reference,
                    "n_splits": int(len(delta)),
                    "auc_mean": mean_auc,
                    "auc_std": std_auc,
                    "ref_auc_mean": mean_ref,
                    "ref_auc_std": std_ref,
                    "mean_delta": mean_d,
                    "ci_low": ci_lo,
                    "ci_high": ci_hi,
                    "t_stat": t_stat,
                    "p_raw": p_raw,
                    "p_wilcoxon": wilcox_p,
                    "test": test_name,
                }
            )
        adj_nb = apply_holm([float(r["p_raw"]) for r in raw_rows])
        adj_wx = apply_holm([float(r["p_wilcoxon"]) for r in raw_rows])
        for row, p_adj, p_wx_adj in zip(raw_rows, adj_nb, adj_wx):
            mean_d = float(row["mean_delta"])
            significant = bool(p_adj < ALPHA)
            if significant and mean_d < 0:
                mark = "lower"
            elif significant and mean_d > 0:
                mark = "higher"
            else:
                mark = ""
            wx_sig = bool(p_wx_adj < ALPHA)
            if wx_sig and mean_d < 0:
                mark_wx = "lower"
            elif wx_sig and mean_d > 0:
                mark_wx = "higher"
            else:
                mark_wx = ""
            row["p_adj_holm"] = float(p_adj)
            row["significant_holm"] = significant
            row["mark"] = mark
            row["p_wilcoxon_adj_holm"] = float(p_wx_adj)
            row["significant_wilcoxon_holm"] = wx_sig
            row["mark_wilcoxon"] = mark_wx
            rows.append(row)

        # Reference row for convenience (means only)
        rows.append(
            {
                "dataset": dataset,
                "method": reference,
                "reference": reference,
                "n_splits": int(len(pivot)),
                "auc_mean": float(pivot[reference].mean()),
                "auc_std": float(pivot[reference].std(ddof=1)),
                "ref_auc_mean": float(pivot[reference].mean()),
                "ref_auc_std": float(pivot[reference].std(ddof=1)),
                "mean_delta": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "t_stat": float("nan"),
                "p_raw": float("nan"),
                "p_wilcoxon": float("nan"),
                "p_adj_holm": float("nan"),
                "significant_holm": False,
                "mark": "",
                "p_wilcoxon_adj_holm": float("nan"),
                "significant_wilcoxon_holm": False,
                "mark_wilcoxon": "",
                "test": "reference",
            }
        )
    return pd.DataFrame(rows)


def friedman_nemenyi_table(
    pivots: dict[str, pd.DataFrame],
    methods: tuple[str, ...],
    alpha: float,
) -> pd.DataFrame:
    q_table = Q_ALPHA_05
    tables: list[pd.DataFrame] = []
    for dataset, pivot in pivots.items():
        cols = list(methods)
        ranks = pivot[cols].rank(ascending=False, axis=1, method="average")
        mean_ranks = ranks.mean()
        friedman_stat, friedman_p = stats.friedmanchisquare(
            *(pivot[c].to_numpy(dtype=float) for c in cols)
        )
        k, n = len(cols), len(pivot)
        q_alpha = q_table.get(k)
        if q_alpha is None:
            raise SystemExit(f"No Nemenyi q_alpha for K={k}; extend Q_ALPHA_05")
        cd = float(q_alpha * np.sqrt((k * (k + 1)) / (6.0 * n)))
        groups = nemenyi_groups(mean_ranks.sort_values(), cd)
        for method in cols:
            tables.append(
                pd.DataFrame(
                    [
                        {
                            "dataset": dataset,
                            "method": method,
                            "mean_rank": float(mean_ranks[method]),
                            "nemenyi_group": groups.get(method, "?"),
                            "mean_score": float(pivot[method].mean()),
                            "std_score": float(pivot[method].std(ddof=1)),
                            "friedman_stat": float(friedman_stat),
                            "friedman_p": float(friedman_p),
                            "nemenyi_cd": cd,
                            "n_splits": n,
                            "n_methods": k,
                            "alpha": alpha,
                        }
                    ]
                )
            )
    return pd.concat(tables, ignore_index=True)


def overall_mean_ranks(friedman: pd.DataFrame, methods: tuple[str, ...]) -> pd.Series:
    """Average per-dataset Friedman mean ranks across cohorts."""
    sub = friedman[friedman["method"].isin(methods)]
    return (
        sub.groupby("method", sort=False)["mean_rank"]
        .mean()
        .reindex(methods)
    )


def cohort_mean_matrix(
    pivots: dict[str, pd.DataFrame],
    methods: tuple[str, ...],
) -> pd.DataFrame:
    """Dataset × method matrix of mean AUCs (one value per cohort)."""
    rows = {
        dataset: {method: float(pivot[method].mean()) for method in methods}
        for dataset, pivot in pivots.items()
    }
    return pd.DataFrame(rows).T.loc[list(DATASETS), list(methods)]


def per_method_cross_cohort(
    pivots: dict[str, pd.DataFrame],
    methods: tuple[str, ...],
    reference: str,
    alpha: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Demšar-style per-method analysis with cohorts as blocks.

    Returns
    -------
    table :
        One row per method with mean AUC, Demšar mean rank, Nemenyi group,
        mean Δ vs reference across cohorts, Wilcoxon + Holm p-values, W/T/L.
    omnibus :
        Dict with friedman_chi2, friedman_p, iman_davenport_f, iman_davenport_p,
        nemenyi_cd, n_datasets, n_methods.
    """
    matrix = cohort_mean_matrix(pivots, methods)
    n, k = matrix.shape  # n cohorts, k methods
    ranks = matrix.rank(axis=1, ascending=False, method="average")
    mean_ranks = ranks.mean(axis=0)

    friedman_chi2, friedman_p = stats.friedmanchisquare(
        *(matrix[c].to_numpy(dtype=float) for c in methods)
    )
    denom = n * (k - 1) - friedman_chi2
    if denom <= 0:
        id_f, id_p = float("inf"), 0.0
    else:
        id_f = float(((n - 1) * friedman_chi2) / denom)
        id_p = float(1.0 - stats.f.cdf(id_f, k - 1, (k - 1) * (n - 1)))

    q_alpha = Q_ALPHA_05.get(k)
    if q_alpha is None:
        raise SystemExit(f"No Nemenyi q_alpha for K={k}; extend Q_ALPHA_05")
    cd = float(q_alpha * np.sqrt((k * (k + 1)) / (6.0 * n)))
    groups = nemenyi_groups(mean_ranks.sort_values(), cd)

    ref_vals = matrix[reference].to_numpy(dtype=float)
    competitors = [m for m in methods if m != reference]
    raw_rows: list[dict[str, object]] = []
    raw_p: list[float] = []
    for method in competitors:
        vals = matrix[method].to_numpy(dtype=float)
        delta = vals - ref_vals
        mean_d = float(np.mean(delta))
        # Paired t across cohorts (descriptive; N=6)
        t_stat, p_t = stats.ttest_1samp(delta, popmean=0.0)
        se = float(np.std(delta, ddof=1) / np.sqrt(n))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, n - 1))
        wilcox_p = paired_wilcoxon_p(delta)
        wins = int(np.sum(delta > 0))
        losses = int(np.sum(delta < 0))
        ties = int(np.sum(np.isclose(delta, 0.0)))
        raw_rows.append(
            {
                "method": method,
                "n_datasets": n,
                "auc_mean": float(np.mean(vals)),
                "auc_std": float(np.std(vals, ddof=1)),
                "demsar_mean_rank": float(mean_ranks[method]),
                "nemenyi_group": groups.get(method, "?"),
                "mean_delta_vs_ref": mean_d,
                "delta_ci_low": mean_d - t_crit * se,
                "delta_ci_high": mean_d + t_crit * se,
                "t_stat": float(t_stat),
                "p_paired_t": float(p_t),
                "p_wilcoxon": wilcox_p,
                "wins": wins,
                "ties": ties,
                "losses": losses,
            }
        )
        raw_p.append(wilcox_p)

    adj = apply_holm(raw_p)
    rows: list[dict[str, object]] = []
    for row, p_adj in zip(raw_rows, adj):
        mean_d = float(row["mean_delta_vs_ref"])
        significant = bool(p_adj < alpha)
        if significant and mean_d < 0:
            mark = "lower"
        elif significant and mean_d > 0:
            mark = "higher"
        else:
            mark = ""
        row["p_adj_holm"] = float(p_adj)
        row["significant_holm"] = significant
        row["mark"] = mark
        row["reference"] = reference
        rows.append(row)

    # Reference row
    rows.append(
        {
            "method": reference,
            "n_datasets": n,
            "auc_mean": float(np.mean(ref_vals)),
            "auc_std": float(np.std(ref_vals, ddof=1)),
            "demsar_mean_rank": float(mean_ranks[reference]),
            "nemenyi_group": groups.get(reference, "?"),
            "mean_delta_vs_ref": 0.0,
            "delta_ci_low": 0.0,
            "delta_ci_high": 0.0,
            "t_stat": float("nan"),
            "p_paired_t": float("nan"),
            "p_wilcoxon": float("nan"),
            "p_adj_holm": float("nan"),
            "significant_holm": False,
            "mark": "",
            "wins": 0,
            "ties": n,
            "losses": 0,
            "reference": reference,
        }
    )

    table = pd.DataFrame(rows)
    # Stable method order
    table["_ord"] = table["method"].map({m: i for i, m in enumerate(methods)})
    table = table.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    omnibus = {
        "friedman_chi2": float(friedman_chi2),
        "friedman_p": float(friedman_p),
        "iman_davenport_f": id_f,
        "iman_davenport_p": id_p,
        "nemenyi_cd": cd,
        "n_datasets": float(n),
        "n_methods": float(k),
        "alpha": alpha,
    }
    # Broadcast omnibus onto every row for a flat CSV
    for key, value in omnibus.items():
        table[key] = value
    return table, omnibus


def per_method_contrasts(
    pivots: dict[str, pd.DataFrame],
    alpha: float,
) -> pd.DataFrame:
    """Cross-cohort paired contrasts (one Δ per dataset, then Wilcoxon)."""
    rows: list[dict[str, object]] = []
    for a, b, label in CONTRASTS:
        deltas: list[float] = []
        auc_a: list[float] = []
        auc_b: list[float] = []
        for dataset in DATASETS:
            pivot = pivots[dataset]
            mean_a = float(pivot[a].mean())
            mean_b = float(pivot[b].mean())
            deltas.append(mean_a - mean_b)
            auc_a.append(mean_a)
            auc_b.append(mean_b)
        delta = np.asarray(deltas, dtype=float)
        n = len(delta)
        mean_d = float(np.mean(delta))
        t_stat, p_t = stats.ttest_1samp(delta, popmean=0.0)
        se = float(np.std(delta, ddof=1) / np.sqrt(n))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, n - 1))
        rows.append(
            {
                "contrast": label,
                "method_a": a,
                "method_b": b,
                "n_datasets": n,
                "mean_delta": mean_d,
                "ci_low": mean_d - t_crit * se,
                "ci_high": mean_d + t_crit * se,
                "t_stat": float(t_stat),
                "p_paired_t": float(p_t),
                "p_wilcoxon": paired_wilcoxon_p(delta),
                "wins": int(np.sum(delta > 0)),
                "ties": int(np.sum(np.isclose(delta, 0.0))),
                "losses": int(np.sum(delta < 0)),
                "auc_a_mean": float(np.mean(auc_a)),
                "auc_b_mean": float(np.mean(auc_b)),
            }
        )
    return pd.DataFrame(rows)


def targeted_contrasts(
    pivots: dict[str, pd.DataFrame],
    n_test_over_n_train: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset, pivot in pivots.items():
        for a, b, label in CONTRASTS:
            delta = pivot[a].to_numpy(dtype=float) - pivot[b].to_numpy(dtype=float)
            mean_d, t_stat, p_nb, ci_lo, ci_hi = nadeau_bengio_ttest(
                delta, n_test_over_n_train
            )
            rows.append(
                {
                    "dataset": dataset,
                    "contrast": label,
                    "method_a": a,
                    "method_b": b,
                    "n_splits": int(len(delta)),
                    "mean_delta": mean_d,
                    "ci_low": ci_lo,
                    "ci_high": ci_hi,
                    "t_stat_nb": t_stat,
                    "p_nadeau_bengio": p_nb,
                    "p_wilcoxon": paired_wilcoxon_p(delta),
                    "auc_a_mean": float(pivot[a].mean()),
                    "auc_b_mean": float(pivot[b].mean()),
                }
            )
    frame = pd.DataFrame(rows)
    # Cross-dataset summary: mean of per-dataset mean_delta
    summaries: list[dict[str, object]] = []
    for _, _, label in CONTRASTS:
        sub = frame[frame["contrast"] == label]
        summaries.append(
            {
                "dataset": "ALL_MEAN",
                "contrast": label,
                "method_a": sub["method_a"].iloc[0],
                "method_b": sub["method_b"].iloc[0],
                "n_splits": int(sub["n_splits"].mean()),
                "mean_delta": float(sub["mean_delta"].mean()),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "t_stat_nb": float("nan"),
                "p_nadeau_bengio": float("nan"),
                "p_wilcoxon": float("nan"),
                "auc_a_mean": float(sub["auc_a_mean"].mean()),
                "auc_b_mean": float(sub["auc_b_mean"].mean()),
            }
        )
    return pd.concat([frame, pd.DataFrame(summaries)], ignore_index=True)


def _fmt_auc(mean: float, std: float, bold: bool, mark: str) -> str:
    body = f"{mean:.3f} $\\pm$ {std:.3f}"
    if bold:
        body = f"\\textbf{{{body}}}"
    if mark == "lower":
        body = f"{body}$^{{\\dagger}}$"
    elif mark == "higher":
        body = f"{body}$^{{\\ddagger}}$"
    return body


def _fmt_auc_with_p(
    mean: float,
    std: float,
    bold: bool,
    mark: str,
    p_adj: float | None,
    *,
    p_label: str = r"p_{\mathrm{adj}}",
) -> str:
    """AUC ± SD (optional †/‡) with a $p$-value on a second line in the cell."""
    auc = _fmt_auc(mean, std, bold=bold, mark=mark)
    if p_adj is None or not np.isfinite(p_adj):
        return auc
    p_str = _fmt_p(float(p_adj))
    return (
        "\\begin{tabular}{@{}c@{}}"
        f"{auc}\\\\"
        f"{{\\scriptsize ${p_label}$={p_str}}}"
        "\\end{tabular}"
    )


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "---"
    if p < 1e-3:
        # Compact scientific: 1.2\\times10^{-5}
        exp = int(np.floor(np.log10(p))) if p > 0 else -300
        mant = p / (10 ** exp)
        return f"{mant:.1f}$\\times$10$^{{{exp}}}$"
    return f"{p:.3f}"


def _fmt_chi2_p(chi2: float, p: float) -> str:
    return f"{chi2:.1f} ({_fmt_p(p)})"


def build_latex_table(
    *,
    label: str,
    caption: str,
    methods_groups: tuple[tuple[str, tuple[str, ...]], ...],
    pivots: dict[str, pd.DataFrame],
    paired: pd.DataFrame,
    friedman: pd.DataFrame,
    mean_ranks: pd.Series,
    mark_significance: bool,
    per_method: pd.DataFrame | None = None,
) -> str:
    methods = [m for _, group in methods_groups for m in group]
    # Best mean AUC per dataset
    best_mean: dict[str, float] = {}
    for dataset, pivot in pivots.items():
        best_mean[dataset] = float(pivot[methods].mean().max())
    best_rank = float(mean_ranks.min())

    # Lookup mark / means from paired table
    paired_idx = paired.set_index(["dataset", "method"])
    method_p: dict[str, float] = {}
    if per_method is not None:
        for _, row in per_method.iterrows():
            method_p[str(row["method"])] = float(row["p_adj_holm"])

    # Method + 6 datasets + Mean Rank + Holm p vs WORC
    n_cols = 1 + len(DATASETS) + 2
    col_spec = "@{}l" + ("c" * len(DATASETS)) + "cc@{}"

    lines: list[str] = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Method & "
        + " & ".join(DATASETS)
        + " & Mean Rank & Holm $p$ \\\\",
        "\\midrule",
    ]

    for section, group in methods_groups:
        lines.append(
            f"\\multicolumn{{{n_cols}}}{{@{{}}l@{{}}}}{{\\textit{{{section}}}}} \\\\"
        )
        for method in group:
            cells: list[str] = [DISPLAY_NAME.get(method, method)]
            for dataset in DATASETS:
                mean = float(pivots[dataset][method].mean())
                std = float(pivots[dataset][method].std(ddof=1))
                bold = abs(mean - best_mean[dataset]) < 1e-12
                mark = ""
                if mark_significance and method != REFERENCE:
                    mark = str(paired_idx.loc[(dataset, method), "mark"] or "")
                    if mark == "nan":
                        mark = ""
                cells.append(_fmt_auc(mean, std, bold=bold, mark=mark))
            rank = float(mean_ranks[method])
            rank_str = f"{rank:.2f}"
            if abs(rank - best_rank) < 1e-12:
                rank_str = f"\\textbf{{{rank_str}}}"
            cells.append(rank_str)
            if method == REFERENCE:
                cells.append("---")
            else:
                cells.append(_fmt_p(method_p.get(method, float("nan"))))
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\midrule")

    # Friedman footer
    fried_cells = ["Friedman $\\chi^2_F$ ($p$)"]
    for dataset in DATASETS:
        sub = friedman[friedman["dataset"] == dataset]
        chi2 = float(sub["friedman_stat"].iloc[0])
        p = float(sub["friedman_p"].iloc[0])
        fried_cells.append(_fmt_chi2_p(chi2, p))
    fried_cells.extend(["---", "---"])
    lines.append(" & ".join(fried_cells) + " \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
        ]
    )
    footnotes: list[str] = []
    if mark_significance:
        footnotes.append(
            "$^{\\dagger}$significantly lower than WORC radiomics, "
            "$^{\\ddagger}$significantly higher than WORC radiomics "
            "(Holm-adjusted Nadeau--Bengio corrected paired $t$-test, "
            "$\\alpha=0.05$, within each cohort)."
        )
    footnotes.append(
        "Holm $p$: Holm-adjusted two-sided Wilcoxon signed-rank test of "
        "cohort-mean AUC vs WORC radiomics across the six cohorts."
    )
    lines.append("\\vspace{0.3em}\\footnotesize{" + " ".join(footnotes) + "}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def build_wilcoxon_auc_table(
    *,
    label: str,
    caption: str,
    methods_groups: tuple[tuple[str, tuple[str, ...]], ...],
    pivots: dict[str, pd.DataFrame],
    paired: pd.DataFrame,
    mean_ranks: pd.Series,
    holm: bool,
    alpha: float = ALPHA,
) -> str:
    """AUC ± SD + Wilcoxon $p$ per cell vs WORC (optional Holm adjustment)."""
    methods = [m for _, group in methods_groups for m in group]
    best_mean = {
        dataset: float(pivot[methods].mean().max()) for dataset, pivot in pivots.items()
    }
    best_rank = float(mean_ranks.min())
    paired_idx = paired.set_index(["dataset", "method"])
    n_cols = 1 + len(DATASETS) + 1
    col_spec = "@{}l" + ("c" * len(DATASETS)) + "c@{}"
    p_col = "p_wilcoxon_adj_holm" if holm else "p_wilcoxon"
    p_label = r"p_{\mathrm{adj}}" if holm else "p"

    lines: list[str] = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Method & " + " & ".join(DATASETS) + " & Mean Rank \\\\",
        "\\midrule",
    ]
    for section, group in methods_groups:
        lines.append(
            f"\\multicolumn{{{n_cols}}}{{@{{}}l@{{}}}}{{\\textit{{{section}}}}} \\\\"
        )
        for method in group:
            cells: list[str] = [DISPLAY_NAME.get(method, method)]
            for dataset in DATASETS:
                mean = float(pivots[dataset][method].mean())
                std = float(pivots[dataset][method].std(ddof=1))
                bold = abs(mean - best_mean[dataset]) < 1e-12
                if method == REFERENCE:
                    cells.append(_fmt_auc(mean, std, bold=bold, mark=""))
                else:
                    row = paired_idx.loc[(dataset, method)]
                    p_val = float(row[p_col])
                    mean_d = float(row["mean_delta"])
                    if holm:
                        mark = str(row["mark_wilcoxon"] or "")
                        if mark == "nan":
                            mark = ""
                    else:
                        if np.isfinite(p_val) and p_val < alpha and mean_d < 0:
                            mark = "lower"
                        elif np.isfinite(p_val) and p_val < alpha and mean_d > 0:
                            mark = "higher"
                        else:
                            mark = ""
                    cells.append(
                        _fmt_auc_with_p(
                            mean,
                            std,
                            bold=bold,
                            mark=mark,
                            p_adj=p_val,
                            p_label=p_label,
                        )
                    )
            rank = float(mean_ranks[method])
            rank_str = f"{rank:.2f}"
            if abs(rank - best_rank) < 1e-12:
                rank_str = f"\\textbf{{{rank_str}}}"
            cells.append(rank_str)
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines[-1] = "\\bottomrule"
    else:
        lines.append("\\bottomrule")

    if holm:
        foot = (
            "Each non-WORC cell shows AUC (mean $\\pm$ SD) and Holm-adjusted "
            "Wilcoxon $p_{\\mathrm{adj}}$ vs WORC radiomics. "
            "$^{\\dagger}$significantly lower / $^{\\ddagger}$significantly higher "
            rf"($p_{{\mathrm{{adj}}}}<{alpha:g}$)."
        )
    else:
        foot = (
            "Each non-WORC cell shows AUC (mean $\\pm$ SD) and the unadjusted "
            "two-sided Wilcoxon signed-rank $p$-value vs WORC radiomics "
            "(no multiplicity correction). "
            "$^{\\dagger}$significantly lower / $^{\\ddagger}$significantly higher "
            rf"($p<{alpha:g}$)."
        )
    lines.extend(
        [
            "\\end{tabular}%",
            "}",
            f"\\vspace{{0.3em}}\\footnotesize{{{foot}}}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def build_paired_ttest_auc_table(
    *,
    label: str,
    caption: str,
    methods_groups: tuple[tuple[str, tuple[str, ...]], ...],
    pivots: dict[str, pd.DataFrame],
    paired: pd.DataFrame,
    mean_ranks: pd.Series,
    holm: bool,
    alpha: float = ALPHA,
    test_name: str = "paired $t$-test",
) -> str:
    """AUC ± SD + paired $t$ $p$ per cell vs WORC (optional Holm adjustment).

    Reads ``p_raw`` / ``p_adj_holm`` / ``mark`` from ``paired_vs_worc_*.csv``.
    """
    methods = [m for _, group in methods_groups for m in group]
    best_mean = {
        dataset: float(pivot[methods].mean().max()) for dataset, pivot in pivots.items()
    }
    best_rank = float(mean_ranks.min())
    paired_idx = paired.set_index(["dataset", "method"])
    n_cols = 1 + len(DATASETS) + 1
    col_spec = "@{}l" + ("c" * len(DATASETS)) + "c@{}"
    p_col = "p_adj_holm" if holm else "p_raw"
    p_label = r"p_{\mathrm{adj}}" if holm else "p"

    lines: list[str] = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Method & " + " & ".join(DATASETS) + " & Mean Rank \\\\",
        "\\midrule",
    ]
    for section, group in methods_groups:
        lines.append(
            f"\\multicolumn{{{n_cols}}}{{@{{}}l@{{}}}}{{\\textit{{{section}}}}} \\\\"
        )
        for method in group:
            cells: list[str] = [DISPLAY_NAME.get(method, method)]
            for dataset in DATASETS:
                mean = float(pivots[dataset][method].mean())
                std = float(pivots[dataset][method].std(ddof=1))
                bold = abs(mean - best_mean[dataset]) < 1e-12
                if method == REFERENCE:
                    cells.append(_fmt_auc(mean, std, bold=bold, mark=""))
                else:
                    row = paired_idx.loc[(dataset, method)]
                    p_val = float(row[p_col])
                    mean_d = float(row["mean_delta"])
                    if holm:
                        mark = str(row["mark"] or "")
                        if mark == "nan":
                            mark = ""
                    else:
                        if np.isfinite(p_val) and p_val < alpha and mean_d < 0:
                            mark = "lower"
                        elif np.isfinite(p_val) and p_val < alpha and mean_d > 0:
                            mark = "higher"
                        else:
                            mark = ""
                    cells.append(
                        _fmt_auc_with_p(
                            mean,
                            std,
                            bold=bold,
                            mark=mark,
                            p_adj=p_val,
                            p_label=p_label,
                        )
                    )
            rank = float(mean_ranks[method])
            rank_str = f"{rank:.2f}"
            if abs(rank - best_rank) < 1e-12:
                rank_str = f"\\textbf{{{rank_str}}}"
            cells.append(rank_str)
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines[-1] = "\\bottomrule"
    else:
        lines.append("\\bottomrule")

    if holm:
        foot = (
            "Each non-WORC cell shows AUC (mean $\\pm$ SD) and Holm-adjusted "
            f"{test_name} $p_{{\\mathrm{{adj}}}}$ vs WORC radiomics "
            "(within-cohort Holm across non-WORC methods). "
            "$^{\\dagger}$significantly lower / $^{\\ddagger}$significantly higher "
            rf"($p_{{\mathrm{{adj}}}}<{alpha:g}$)."
        )
    else:
        foot = (
            "Each non-WORC cell shows AUC (mean $\\pm$ SD) and the unadjusted "
            f"two-sided {test_name} $p$-value vs WORC radiomics "
            "(no multiplicity correction). "
            "$^{\\dagger}$significantly lower / $^{\\ddagger}$significantly higher "
            rf"($p<{alpha:g}$)."
        )
    lines.extend(
        [
            "\\end{tabular}%",
            "}",
            f"\\vspace{{0.3em}}\\footnotesize{{{foot}}}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def build_wilcoxon_holm_padj_table(
    *,
    label: str,
    caption: str,
    methods_groups: tuple[tuple[str, tuple[str, ...]], ...],
    paired: pd.DataFrame,
    n_comparisons: int,
) -> str:
    """Method × dataset table of Holm-adjusted Wilcoxon $p$-values vs WORC."""
    competitors = [m for _, group in methods_groups for m in group if m != REFERENCE]
    paired_idx = paired.set_index(["dataset", "method"])
    n_cols = 1 + len(DATASETS)
    col_spec = "@{}l" + ("c" * len(DATASETS)) + "@{}"

    lines: list[str] = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Method & " + " & ".join(DATASETS) + " \\\\",
        "\\midrule",
    ]
    # Group headers only for sections that contain competitors
    for section, group in methods_groups:
        section_methods = [m for m in group if m != REFERENCE]
        if not section_methods:
            continue
        lines.append(
            f"\\multicolumn{{{n_cols}}}{{@{{}}l@{{}}}}{{\\textit{{{section}}}}} \\\\"
        )
        for method in section_methods:
            cells: list[str] = [DISPLAY_NAME.get(method, method)]
            for dataset in DATASETS:
                row = paired_idx.loc[(dataset, method)]
                p_adj = float(row["p_wilcoxon_adj_holm"])
                mean_d = float(row["mean_delta"])
                body = _fmt_p(p_adj)
                if bool(row["significant_wilcoxon_holm"]):
                    if mean_d < 0:
                        body = f"{body}$^{{\\dagger}}$"
                    elif mean_d > 0:
                        body = f"{body}$^{{\\ddagger}}$"
                    body = f"\\textbf{{{body}}}"
                cells.append(body)
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines[-1] = "\\bottomrule"
    else:
        lines.append("\\bottomrule")
    lines.extend(
        [
            "\\end{tabular}%",
            "}",
            "\\vspace{0.3em}\\footnotesize{Holm--Bonferroni-adjusted two-sided "
            "Wilcoxon signed-rank $p$-values vs WORC radiomics "
            f"({n_comparisons} comparisons per cohort). "
            r"Bold: $p_{\mathrm{adj}}<0.05$; "
            "$^{\\dagger}$ lower / $^{\\ddagger}$ higher mean AUC than WORC.}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def print_contrast_summary(contrasts: pd.DataFrame) -> None:
    print("\n=== Targeted contrasts (N=100, per-split) ===")
    for _, _, label in CONTRASTS:
        print(f"\n-- {label} --")
        sub = contrasts[contrasts["contrast"] == label]
        for _, row in sub.iterrows():
            if row["dataset"] == "ALL_MEAN":
                print(
                    f"  ALL datasets (mean of per-dataset Δ): "
                    f"{row['mean_delta']:+.4f} "
                    f"(AUC {row['auc_a_mean']:.3f} vs {row['auc_b_mean']:.3f})"
                )
            else:
                print(
                    f"  {row['dataset']:9s}  Δ={row['mean_delta']:+.4f} "
                    f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]  "
                    f"NB-p={row['p_nadeau_bengio']:.4g}  "
                    f"Wilcoxon-p={row['p_wilcoxon']:.4g}"
                )


def build_per_method_latex(
    *,
    label: str,
    caption: str,
    methods_groups: tuple[tuple[str, tuple[str, ...]], ...],
    per_method: pd.DataFrame,
    omnibus: dict[str, float],
) -> str:
    """Compact single-column table: Method | Mean AUC | Rank | Δ vs WORC | Holm p."""
    idx = per_method.set_index("method")
    methods = [m for _, group in methods_groups for m in group]
    best_rank = float(idx.loc[list(methods), "demsar_mean_rank"].min())
    best_auc = float(idx.loc[list(methods), "auc_mean"].max())

    lines: list[str] = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        "Method & Mean AUC & Mean Rank & "
        "Mean $\\Delta$ vs WORC & Holm $p$ & Nemenyi \\\\",
        "\\midrule",
    ]
    for section, group in methods_groups:
        lines.append(
            "\\multicolumn{6}{@{}l@{}}{\\textit{" + section + "}} \\\\"
        )
        for method in group:
            row = idx.loc[method]
            name = DISPLAY_NAME.get(method, method)
            auc_str = f"{float(row['auc_mean']):.3f} $\\pm$ {float(row['auc_std']):.3f}"
            if abs(float(row["auc_mean"]) - best_auc) < 1e-12:
                auc_str = f"\\textbf{{{auc_str}}}"
            rank = float(row["demsar_mean_rank"])
            rank_str = f"{rank:.2f}"
            if abs(rank - best_rank) < 1e-12:
                rank_str = f"\\textbf{{{rank_str}}}"
            if method == REFERENCE:
                delta_str = "---"
                p_str = "---"
            else:
                mean_d = float(row["mean_delta_vs_ref"])
                lo = float(row["delta_ci_low"])
                hi = float(row["delta_ci_high"])
                delta_str = f"{mean_d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                mark = str(row.get("mark") or "")
                if mark == "lower":
                    delta_str = f"{delta_str}$^{{\\dagger}}$"
                elif mark == "higher":
                    delta_str = f"{delta_str}$^{{\\ddagger}}$"
                p_str = _fmt_p(float(row["p_adj_holm"]))
            group_letter = str(row["nemenyi_group"])
            lines.append(
                " & ".join([name, auc_str, rank_str, delta_str, p_str, group_letter])
                + " \\\\"
            )
        lines.append("\\midrule")

    chi2 = omnibus["friedman_chi2"]
    p_f = omnibus["friedman_p"]
    id_f = omnibus["iman_davenport_f"]
    id_p = omnibus["iman_davenport_p"]
    cd = omnibus["nemenyi_cd"]
    lines.append(
        f"\\multicolumn{{6}}{{@{{}}l@{{}}}}{{Friedman $\\chi^2_F$={chi2:.2f} "
        f"($p$={_fmt_p(p_f)}); "
        f"Iman--Davenport $F$={id_f:.2f} ($p$={_fmt_p(id_p)}); "
        f"Nemenyi CD={cd:.3f}.}} \\\\"
    )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\vspace{0.3em}\\footnotesize{$^{\\dagger}$significantly lower / "
            "$^{\\ddagger}$significantly higher than WORC radiomics across the "
            "six cohorts (Holm-adjusted two-sided Wilcoxon signed-rank on "
            "cohort-mean AUCs, $\\alpha=0.05$). Nemenyi letters: methods sharing "
            "a letter are not significantly different.}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def print_per_method_summary(
    title: str,
    per_method: pd.DataFrame,
    omnibus: dict[str, float],
    contrasts: pd.DataFrame | None = None,
) -> None:
    print(f"\n=== {title} ===")
    print(
        f"  Friedman chi2={omnibus['friedman_chi2']:.3f} "
        f"(p={omnibus['friedman_p']:.4g}); "
        f"Iman-Davenport F={omnibus['iman_davenport_f']:.3f} "
        f"(p={omnibus['iman_davenport_p']:.4g}); "
        f"Nemenyi CD={omnibus['nemenyi_cd']:.3f}"
    )
    for _, row in per_method.iterrows():
        name = DISPLAY_NAME.get(str(row["method"]), str(row["method"]))
        extra = ""
        if row["method"] != REFERENCE:
            extra = (
                f"  Δ={row['mean_delta_vs_ref']:+.4f} "
                f"[{row['delta_ci_low']:+.4f}, {row['delta_ci_high']:+.4f}]  "
                f"Wilcoxon-p={row['p_wilcoxon']:.4g}  "
                f"Holm-p={row['p_adj_holm']:.4g}  "
                f"W/T/L={int(row['wins'])}/{int(row['ties'])}/{int(row['losses'])}"
            )
        print(
            f"  {row['demsar_mean_rank']:5.2f} [{row['nemenyi_group']}] "
            f"{name:16s}  "
            f"{row['auc_mean']:.3f}±{row['auc_std']:.3f}{extra}"
        )
    if contrasts is not None and not contrasts.empty:
        print("  -- cross-cohort contrasts --")
        for _, row in contrasts.iterrows():
            print(
                f"  {row['contrast']}: Δ={row['mean_delta']:+.4f} "
                f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]  "
                f"t-p={row['p_paired_t']:.4g}  "
                f"Wilcoxon-p={row['p_wilcoxon']:.4g}  "
                f"W/T/L={int(row['wins'])}/{int(row['ties'])}/{int(row['losses'])}"
            )


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    per_split_path = args.per_split_csv.resolve()

    if args.refresh or not per_split_path.is_file():
        refresh_per_split_csv(per_split_path)

    per_split = load_per_split(per_split_path)

    # ------------------------------------------------------------------ Part 1
    pivots100 = pivot_methods(per_split, METHODS_N100, splits=None)
    # Ensure 100 splits where expected
    for ds, pivot in pivots100.items():
        if len(pivot) != 100:
            print(f"WARNING: {ds} has {len(pivot)} overlapping splits (expected 100)")

    paired100 = paired_vs_reference(
        pivots100,
        REFERENCE,
        METHODS_N100,
        use_nadeau_bengio=True,
        n_test_over_n_train=args.n_test_over_n_train,
    )
    friedman100 = friedman_nemenyi_table(pivots100, METHODS_N100, args.alpha)
    mean_ranks100 = overall_mean_ranks(friedman100, METHODS_N100)
    # Attach overall mean rank for Nemenyi-ready export
    friedman100 = friedman100.copy()
    friedman100["overall_mean_rank"] = friedman100["method"].map(mean_ranks100)
    contrasts = targeted_contrasts(pivots100, args.n_test_over_n_train)

    per_method100, omnibus100 = per_method_cross_cohort(
        pivots100, METHODS_N100, REFERENCE, args.alpha
    )
    per_method_contrasts100 = per_method_contrasts(pivots100, args.alpha)

    paired100_path = output_dir / "paired_vs_worc_n100.csv"
    contrasts_path = output_dir / "contrasts_n100.csv"
    friedman100_path = output_dir / "friedman_nemenyi_n100.csv"
    per_method100_path = output_dir / "per_method_cross_cohort_n100.csv"
    per_method_contrasts100_path = output_dir / "per_method_contrasts_n100.csv"
    tex100_path = output_dir / "tab_main_100splits.tex"
    tex_per_method100_path = output_dir / "tab_per_method_n100.tex"
    tex_wx_auc100_path = output_dir / "tab_wilcoxon_auc_n100.tex"

    paired100.to_csv(paired100_path, index=False, na_rep="")
    contrasts.to_csv(contrasts_path, index=False, na_rep="")
    friedman100.to_csv(friedman100_path, index=False, na_rep="")
    per_method100.to_csv(per_method100_path, index=False, na_rep="")
    per_method_contrasts100.to_csv(per_method_contrasts100_path, index=False, na_rep="")

    caption100 = (
        "Per-cohort ROC-AUC (mean $\\pm$ SD) over $N=100$ paired CV splits. "
        "Mean Rank is the average Friedman rank across the six cohorts "
        "(1 = best). Holm $p$ is the cross-cohort Wilcoxon test vs WORC radiomics. "
        "Bottom row: Friedman omnibus $\\chi^2_F$ and $p$ per cohort."
    )
    tex100 = build_latex_table(
        label="tab:main_100splits",
        caption=caption100,
        methods_groups=GROUPS_N100,
        pivots=pivots100,
        paired=paired100,
        friedman=friedman100,
        mean_ranks=mean_ranks100,
        mark_significance=True,
        per_method=per_method100,
    )
    tex100_path.write_text(tex100, encoding="utf-8")

    caption_pm100 = (
        "Per-method cross-cohort comparison on cohort-mean ROC-AUC "
        "($N=6$ datasets as blocks). Mean Rank is the Dem\\v{s}ar average rank "
        "(1 = best). Mean $\\Delta$ is the average paired difference vs WORC "
        "radiomics across cohorts with a $t$-based 95\\% CI."
    )
    tex_pm100 = build_per_method_latex(
        label="tab:per_method_n100",
        caption=caption_pm100,
        methods_groups=GROUPS_N100,
        per_method=per_method100,
        omnibus=omnibus100,
    )
    tex_per_method100_path.write_text(tex_pm100, encoding="utf-8")

    caption_wx_auc100 = (
        "Per-cohort ROC-AUC (mean $\\pm$ SD) over $N=100$ paired CV splits, "
        "with unadjusted two-sided Wilcoxon signed-rank $p$-values vs WORC "
        "radiomics under each estimate (no multiplicity correction). "
        "Mean Rank averages within-cohort Friedman ranks (1 = best)."
    )
    tex_wx_auc100 = build_wilcoxon_auc_table(
        label="tab:wilcoxon_auc_n100",
        caption=caption_wx_auc100,
        methods_groups=GROUPS_N100,
        pivots=pivots100,
        paired=paired100,
        mean_ranks=mean_ranks100,
        holm=False,
    )
    tex_wx_auc100_path.write_text(tex_wx_auc100, encoding="utf-8")
    # Keep previous filename as an alias for open editors / old includes.
    (output_dir / "tab_wilcoxon_holm_auc_n100.tex").write_text(
        tex_wx_auc100, encoding="utf-8"
    )

    # ------------------------------------------------------------------ Part 2
    pivots5 = pivot_methods(per_split, METHODS_N5, splits=FT_SPLITS)
    for ds, pivot in pivots5.items():
        if len(pivot) != 5:
            print(f"WARNING: {ds} 5-split block has {len(pivot)} rows (expected 5)")

    paired5 = paired_vs_reference(
        pivots5,
        REFERENCE,
        METHODS_N5,
        use_nadeau_bengio=False,
        n_test_over_n_train=args.n_test_over_n_train,
    )
    friedman5 = friedman_nemenyi_table(pivots5, METHODS_N5, args.alpha)
    mean_ranks5 = overall_mean_ranks(friedman5, METHODS_N5)
    friedman5 = friedman5.copy()
    friedman5["overall_mean_rank"] = friedman5["method"].map(mean_ranks5)

    per_method5, omnibus5 = per_method_cross_cohort(
        pivots5, METHODS_N5, REFERENCE, args.alpha
    )
    per_method_contrasts5 = per_method_contrasts(pivots5, args.alpha)

    paired5_path = output_dir / "paired_vs_worc_n5.csv"
    friedman5_path = output_dir / "friedman_nemenyi_n5.csv"
    per_method5_path = output_dir / "per_method_cross_cohort_n5.csv"
    per_method_contrasts5_path = output_dir / "per_method_contrasts_n5.csv"
    tex5_path = output_dir / "tab_worc_ft_5splits.tex"
    tex_per_method5_path = output_dir / "tab_per_method_n5.tex"
    tex_wx_auc5_path = output_dir / "tab_wilcoxon_auc_n5.tex"

    paired5.to_csv(paired5_path, index=False, na_rep="")
    friedman5.to_csv(friedman5_path, index=False, na_rep="")
    per_method5.to_csv(per_method5_path, index=False, na_rep="")
    per_method_contrasts5.to_csv(per_method_contrasts5_path, index=False, na_rep="")

    caption5 = (
        "Per-cohort ROC-AUC (mean $\\pm$ SD) on the same $N=5$ matched CV splits "
        "(indices 0--4), including WORC AutoML trained on nnFoundation CNN/ViT "
        "features. "
        "Mean Rank is the average Friedman rank across cohorts (1 = best). "
        "Holm $p$ is the cross-cohort Wilcoxon test vs WORC radiomics. "
        "Bottom row: Friedman $\\chi^2_F$ ($p$) per cohort. "
        "Note: $N=5$ affords substantially lower statistical power than the "
        "100-split benchmark; interpret pairwise tests cautiously."
    )
    tex5 = build_latex_table(
        label="tab:worc_ft_5splits",
        caption=caption5,
        methods_groups=GROUPS_N5,
        pivots=pivots5,
        paired=paired5,
        friedman=friedman5,
        mean_ranks=mean_ranks5,
        mark_significance=False,
        per_method=per_method5,
    )
    tex5_path.write_text(tex5, encoding="utf-8")

    caption_pm5 = (
        "Per-method cross-cohort comparison on cohort-mean ROC-AUC from the "
        "matched $N=5$ splits ($N=6$ datasets as blocks), including WORC AutoML "
        "on nnFoundation CNN/ViT features. Low power: only six paired cohort "
        "differences enter each test."
    )
    tex_pm5 = build_per_method_latex(
        label="tab:per_method_n5",
        caption=caption_pm5,
        methods_groups=GROUPS_N5,
        per_method=per_method5,
        omnibus=omnibus5,
    )
    tex_per_method5_path.write_text(tex_pm5, encoding="utf-8")

    caption_wx_auc5 = (
        "Per-cohort ROC-AUC (mean $\\pm$ SD) on $N=5$ matched CV splits, "
        "with unadjusted two-sided Wilcoxon signed-rank $p$-values vs WORC "
        "radiomics under each estimate (no multiplicity correction). "
        "Low power with $N=5$."
    )
    tex_wx_auc5 = build_wilcoxon_auc_table(
        label="tab:wilcoxon_auc_n5",
        caption=caption_wx_auc5,
        methods_groups=GROUPS_N5,
        pivots=pivots5,
        paired=paired5,
        mean_ranks=mean_ranks5,
        holm=False,
    )
    tex_wx_auc5_path.write_text(tex_wx_auc5, encoding="utf-8")
    (output_dir / "tab_wilcoxon_holm_auc_n5.tex").write_text(
        tex_wx_auc5, encoding="utf-8"
    )

    tex_ttest_auc5_path = output_dir / "tab_paired_ttest_auc_n5.tex"
    caption_ttest_auc5 = (
        "Per-cohort ROC-AUC (mean $\\pm$ SD) on $N=5$ matched CV splits, "
        "with unadjusted two-sided paired $t$-test $p$-values vs WORC "
        "radiomics under each estimate (no multiplicity correction). "
        "Unlike Wilcoxon with $N=5$, the $t$-test can yield $p<0.05$."
    )
    tex_ttest_auc5 = build_paired_ttest_auc_table(
        label="tab:paired_ttest_auc_n5",
        caption=caption_ttest_auc5,
        methods_groups=GROUPS_N5,
        pivots=pivots5,
        paired=paired5,
        mean_ranks=mean_ranks5,
        holm=False,
        test_name="paired $t$-test",
    )
    tex_ttest_auc5_path.write_text(tex_ttest_auc5, encoding="utf-8")

    tex_ttest_holm5_path = output_dir / "tab_paired_ttest_holm_auc_n5.tex"
    caption_ttest_holm5 = (
        "Per-cohort ROC-AUC (mean $\\pm$ SD) on $N=5$ matched CV splits, "
        "with Holm-adjusted two-sided paired $t$-test $p$-values vs WORC "
        "radiomics (Holm within each cohort across non-WORC methods)."
    )
    tex_ttest_holm5 = build_paired_ttest_auc_table(
        label="tab:paired_ttest_holm_auc_n5",
        caption=caption_ttest_holm5,
        methods_groups=GROUPS_N5,
        pivots=pivots5,
        paired=paired5,
        mean_ranks=mean_ranks5,
        holm=True,
        test_name="paired $t$-test",
    )
    tex_ttest_holm5_path.write_text(tex_ttest_holm5, encoding="utf-8")

    # ----------------------------------------------------------------- Console
    print("\n=== Wrote ===")
    for path in (
        paired100_path,
        contrasts_path,
        friedman100_path,
        per_method100_path,
        per_method_contrasts100_path,
        tex100_path,
        tex_per_method100_path,
        tex_wx_auc100_path,
        paired5_path,
        friedman5_path,
        per_method5_path,
        per_method_contrasts5_path,
        tex5_path,
        tex_per_method5_path,
        tex_wx_auc5_path,
        tex_ttest_auc5_path,
        tex_ttest_holm5_path,
    ):
        print(f"  {path}")

    print("\n=== Overall Mean Ranks from per-split Friedman (N=100) ===")
    for method, rank in mean_ranks100.items():
        print(f"  {rank:5.2f}  {DISPLAY_NAME.get(method, method)}")

    print("\n=== Overall Mean Ranks from per-split Friedman (N=5) ===")
    for method, rank in mean_ranks5.items():
        print(f"  {rank:5.2f}  {DISPLAY_NAME.get(method, method)}")

    print_contrast_summary(contrasts)
    print_per_method_summary(
        "Per-method cross-cohort (N=100 splits → cohort means)",
        per_method100,
        omnibus100,
        per_method_contrasts100,
    )
    print_per_method_summary(
        "Per-method cross-cohort (N=5 splits → cohort means)",
        per_method5,
        omnibus5,
        per_method_contrasts5,
    )

    print("\n=== Wilcoxon–Holm vs WORC (N=100): significant cells ===")
    wx = paired100[
        (paired100["method"] != REFERENCE) & paired100["significant_wilcoxon_holm"]
    ]
    for _, row in wx.iterrows():
        print(
            f"  {row['dataset']:9s} {row['method']:16s} "
            f"Δ={row['mean_delta']:+.4f}  "
            f"p={row['p_wilcoxon']:.3g}  p_adj={row['p_wilcoxon_adj_holm']:.3g}  "
            f"mark={row['mark_wilcoxon']}"
        )

    print("\n=== LaTeX Table 1 (tab:main_100splits) ===\n")
    print(tex100)
    print("\n=== LaTeX Wilcoxon AUC+p unadjusted (tab:wilcoxon_auc_n100) ===\n")
    print(tex_wx_auc100)
    print("\n=== LaTeX Table per-method (tab:per_method_n100) ===\n")
    print(tex_pm100)
    print("\n=== LaTeX Table 2 (tab:worc_ft_5splits) ===\n")
    print(tex5)
    print("\n=== LaTeX Wilcoxon AUC+p unadjusted 5-split (tab:wilcoxon_auc_n5) ===\n")
    print(tex_wx_auc5)
    print("\n=== LaTeX paired t-test AUC+p 5-split (tab:paired_ttest_auc_n5) ===\n")
    print(tex_ttest_auc5)
    print("\n=== LaTeX Table per-method 5-split (tab:per_method_n5) ===\n")
    print(tex_pm5)


if __name__ == "__main__":
    main()
