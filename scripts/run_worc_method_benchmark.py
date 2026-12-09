"""Aggregate WORC-method Results and run statistical comparisons → CSVs.

Discovers per-split AUCs from:

* ``Results/nnFoundation/MLP_Results`` (CNN/ViT mlp + mlp_pca)
* ``Results/COMET/Slideaggregation/MLP_Results`` (full-FOV MLP and MLP+PCA)
* ``Results/COMET/MIL/MIL_Results`` (gated-attention MIL and MIL+PCA)
* ``Results/nnFoundation/nnFoundation-WORC`` (CNN/ViT finetunes)
* ``Results/fmcib/MLP_Results`` (FMCIB MLP and MLP+PCA)
* ``Results/fmcib/paper_architecture`` (FMCIB paper-architecture MLP and MLP+PCA)
* ``Results/WORC/pastperformance`` (radiomics AutoML)

Writes under ``Results/benchmark_summary/`` (override with ``--output-dir``):

* ``all_methods_per_split_auc.csv`` — long table (dataset, method, split, auc)
* ``all_methods_auc_summary.csv`` — mean/std/n plus Welch p vs WORC radiomics
* ``all_methods_pairwise_welch.csv`` — Welch unpaired t-test every pair
* ``all_methods_dataset_winners.csv`` — best vs runner-up per dataset
* ``all_methods_friedman_ranks.csv`` — Friedman+Nemenyi on overlapping splits
* ``all_methods_friedman_ranks_n100.csv`` — same without short FT methods
  (restores 100-split blocks when finetunes only cover 5 folds)

Example:

    python scripts/run_worc_method_benchmark.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_mlp_benchmark import Q_ALPHA_05, nemenyi_groups  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "Results" / "benchmark_summary"

DATASETS = ("Lipo", "Desmoid", "Liver", "GIST", "CRLM", "Melanoma")
DATASET_ORDER = {name: i for i, name in enumerate(DATASETS)}

METHOD_ORDER = {
    "CNN_mlp": 0,
    "CNN_mlp_pca": 1,
    "ViT_mlp": 2,
    "ViT_mlp_pca": 3,
    "CNN_WORC_FT": 4,
    "ViT_WORC_FT": 5,
    "COMET_slideagg": 6,
    "COMET_slideagg_pca": 7,
    "COMET_MIL": 8,
    "COMET_MIL_pca": 9,
    "FMCIB_mlp": 10,
    "FMCIB_mlp_pca": 11,
    "FMCIB_paper_architecture": 12,
    "FMCIB_paper_architecture_pca": 13,
    "WORC_radiomics": 14,
}

SHORT_FT_METHODS = frozenset({"CNN_WORC_FT", "ViT_WORC_FT"})

NNF_MLP_RE = re.compile(
    r"^(?P<dataset>Lipo|Desmoid|Liver|GIST|CRLM|Melanoma)_"
    r"(?P<stem>nncnn|nnvit)_"
    r"(?P<model>mlp_pca|mlp)_cv_per_split\.csv$"
)
COMET_RE = re.compile(
    r"^(?P<dataset>Lipo|Desmoid|Liver|GIST|CRLM|Melanoma)_"
    r"slideagg_full_mlp(?P<pca>_pca)?(?:_h1half)?_cv_per_split\.csv$"
)
MIL_RE = re.compile(
    r"^(?P<dataset>Lipo|Desmoid|Liver|GIST|CRLM|Melanoma)_"
    r"mil(?P<pca>_pca)?_attnmil_cv_per_split\.csv$"
)
NNF_WORC_RE = re.compile(
    r"^nnFoundation_(?P<dataset>Lipo|Desmoid|Liver|GIST|CRLM|Melanoma)_"
    r"(?P<stem>nncnn|nnvit)_"
    r"(?P=dataset)_(?P=stem)_summary_performance\.json$"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--mlp-dir",
        type=Path,
        default=REPO_ROOT / "Results" / "nnFoundation" / "MLP_Results",
    )
    parser.add_argument(
        "--comet-dir",
        type=Path,
        default=REPO_ROOT
        / "Results"
        / "COMET"
        / "Slideaggregation"
        / "MLP_Results",
    )
    parser.add_argument(
        "--mil-dir",
        type=Path,
        default=REPO_ROOT / "Results" / "COMET" / "MIL" / "MIL_Results",
    )
    parser.add_argument(
        "--nnf-worc-dir",
        type=Path,
        default=REPO_ROOT / "Results" / "nnFoundation" / "nnFoundation-WORC",
    )
    parser.add_argument(
        "--worc-dir",
        type=Path,
        default=REPO_ROOT / "Results" / "WORC" / "pastperformance",
    )
    parser.add_argument(
        "--fmcib-dir",
        type=Path,
        default=REPO_ROOT / "Results" / "fmcib" / "MLP_Results",
        help="Directory with {dataset}_mlp[_pca]_cv_per_split.csv.",
    )
    parser.add_argument(
        "--fmcib-paper-architecture-dir",
        type=Path,
        default=REPO_ROOT / "Results" / "fmcib" / "paper_architecture",
        help=(
            "Directory with {dataset}_mlp_cv_per_split_adj.csv and "
            "{dataset}_mlp_pca_cv_per_split.csv. Loaded as "
            "FMCIB_paper_architecture and FMCIB_paper_architecture_pca, "
            "alongside --fmcib-dir."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--skip-comet", action="store_true")
    parser.add_argument("--skip-mil", action="store_true")
    parser.add_argument("--skip-nnf-worc", action="store_true")
    parser.add_argument("--skip-worc", action="store_true")
    parser.add_argument("--skip-fmcib-paper-architecture", action="store_true")
    return parser.parse_args(argv)


def _auc_column(frame: pd.DataFrame) -> str:
    for col in ("auroc", "auc", "AUC", "AUROC"):
        if col in frame.columns:
            return col
    raise SystemExit(f"No AUC column in columns={list(frame.columns)}")


def _rows_from_per_split_csv(
    path: Path, dataset: str, method: str
) -> list[dict[str, object]]:
    frame = pd.read_csv(path)
    if "split" not in frame.columns:
        raise SystemExit(f"{path.name} missing 'split' column")
    col = _auc_column(frame)
    rows: list[dict[str, object]] = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "split": int(row["split"]),
                "auc": float(row[col]),
                "source": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            }
        )
    return rows


def load_nnf_mlp(mlp_dir: Path) -> list[dict[str, object]]:
    if not mlp_dir.is_dir():
        raise SystemExit(f"MLP directory not found: {mlp_dir}")
    rows: list[dict[str, object]] = []
    matched = 0
    for path in sorted(mlp_dir.glob("*_cv_per_split.csv")):
        match = NNF_MLP_RE.match(path.name)
        if match is None:
            continue
        features = "CNN" if match.group("stem") == "nncnn" else "ViT"
        method = f"{features}_{match.group('model')}"
        rows.extend(
            _rows_from_per_split_csv(path, match.group("dataset"), method)
        )
        matched += 1
    if matched == 0:
        raise SystemExit(f"No nnFoundation MLP per-split CSVs in {mlp_dir}")
    return rows


def load_comet(comet_dir: Path) -> list[dict[str, object]]:
    if not comet_dir.is_dir():
        raise SystemExit(f"COMET directory not found: {comet_dir}")
    rows: list[dict[str, object]] = []
    matched = 0
    for path in sorted(comet_dir.glob("*_cv_per_split.csv")):
        match = COMET_RE.match(path.name)
        if match is None:
            continue
        method = "COMET_slideagg_pca" if match.group("pca") else "COMET_slideagg"
        rows.extend(_rows_from_per_split_csv(path, match.group("dataset"), method))
        matched += 1
    if matched == 0:
        raise SystemExit(f"No COMET slideagg per-split CSVs in {comet_dir}")
    return rows


def load_mil(mil_dir: Path) -> list[dict[str, object]]:
    if not mil_dir.is_dir():
        raise SystemExit(f"MIL directory not found: {mil_dir}")
    rows: list[dict[str, object]] = []
    matched = 0
    for path in sorted(mil_dir.glob("*_cv_per_split.csv")):
        match = MIL_RE.match(path.name)
        if match is None:
            continue
        method = "COMET_MIL_pca" if match.group("pca") else "COMET_MIL"
        rows.extend(_rows_from_per_split_csv(path, match.group("dataset"), method))
        matched += 1
    if matched == 0:
        raise SystemExit(f"No MIL per-split CSVs in {mil_dir}")
    return rows


def load_fmcib_adjusted(fmcib_dir: Path) -> list[dict[str, object]]:
    """Load FMCIB MLP and MLP+PCA per-split AUCs.

    Method IDs are ``FMCIB_mlp`` and ``FMCIB_mlp_pca``. The paper files live
    in ``Results/fmcib/MLP_Results`` (``{dataset}_mlp_cv_per_split.csv``).
    A directory whose ``adjusted/`` subfolder still holds
    ``*_mlp_pca_cv_per_split_adj.csv`` is read from that subfolder.
    """
    adjusted_dir = fmcib_dir / "adjusted"
    legacy = (adjusted_dir / "Lipo_mlp_pca_cv_per_split_adj.csv").is_file()
    source_dir = adjusted_dir if legacy else fmcib_dir
    if not source_dir.is_dir():
        raise SystemExit(f"FMCIB directory not found: {source_dir}")
    suffix = "_adj" if legacy else ""
    rows: list[dict[str, object]] = []
    for model, method in (
        ("mlp", "FMCIB_mlp"),
        ("mlp_pca", "FMCIB_mlp_pca"),
    ):
        for dataset in DATASETS:
            path = source_dir / f"{dataset}_{model}_cv_per_split{suffix}.csv"
            if not path.is_file():
                raise SystemExit(f"FMCIB per-split CSV not found: {path}")
            rows.extend(_rows_from_per_split_csv(path, dataset, method))
    return rows


def load_fmcib_paper_architecture(paper_dir: Path) -> list[dict[str, object]]:
    """Load the FMCIB paper-architecture runs as their own methods.

    Both runs live in ``Results/fmcib/paper_architecture``. The plain MLP files
    keep the ``_adj`` suffix (``*_mlp_cv_per_split_adj.csv``) and are
    ``FMCIB_paper_architecture``. MLP+PCA uses ``*_mlp_pca_cv_per_split.csv``
    and is ``FMCIB_paper_architecture_pca``. Both stay distinct from the
    ``FMCIB_mlp`` / ``FMCIB_mlp_pca`` rows loaded from ``--fmcib-dir``.
    """
    if not paper_dir.is_dir():
        raise SystemExit(f"FMCIB paper-architecture directory not found: {paper_dir}")
    rows: list[dict[str, object]] = []
    sources = (
        (paper_dir, "mlp", "FMCIB_paper_architecture", "_adj"),
        (paper_dir, "mlp_pca", "FMCIB_paper_architecture_pca", ""),
    )
    for source_dir, model, method, suffix in sources:
        for dataset in DATASETS:
            path = source_dir / f"{dataset}_{model}_cv_per_split{suffix}.csv"
            if not path.is_file():
                raise SystemExit(
                    f"FMCIB paper-architecture per-split CSV not found: {path}"
                )
            rows.extend(_rows_from_per_split_csv(path, dataset, method))
    return rows


def load_nnf_worc_ft(nnf_worc_dir: Path) -> list[dict[str, object]]:
    if not nnf_worc_dir.is_dir():
        raise SystemExit(f"nnFoundation-WORC directory not found: {nnf_worc_dir}")
    rows: list[dict[str, object]] = []
    matched = 0
    for path in sorted(nnf_worc_dir.glob("*_summary_performance.json")):
        match = NNF_WORC_RE.match(path.name)
        if match is None:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        per_split = payload.get("per_split") or []
        if not per_split:
            raise SystemExit(f"No per_split in {path.name}")
        features = "CNN" if match.group("stem") == "nncnn" else "ViT"
        method = f"{features}_WORC_FT"
        rel = str(path.relative_to(REPO_ROOT)).replace("\\", "/")
        for entry in sorted(per_split, key=lambda e: int(e["split"])):
            raw = entry["Statistics"]["AUC 95%:"]
            rows.append(
                {
                    "dataset": match.group("dataset"),
                    "method": method,
                    "split": int(entry["split"]),
                    "auc": float(str(raw).split()[0]),
                    "source": rel,
                }
            )
        matched += 1
    if matched == 0:
        raise SystemExit(f"No nnFoundation-WORC summaries in {nnf_worc_dir}")
    return rows


def load_worc_radiomics(worc_dir: Path) -> list[dict[str, object]]:
    if not worc_dir.is_dir():
        raise SystemExit(f"WORC directory not found: {worc_dir}")
    rows: list[dict[str, object]] = []
    matched = 0
    for path in sorted(worc_dir.glob("WORCDatabase_performance_*_WORC371.json")):
        dataset = path.name.removeprefix("WORCDatabase_performance_").removesuffix(
            "_WORC371.json"
        )
        if dataset not in DATASET_ORDER:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = (payload.get("All_performances") or {}).get("AUC")
        if not values:
            raise SystemExit(f"No All_performances['AUC'] in {path.name}")
        rel = str(path.relative_to(REPO_ROOT)).replace("\\", "/")
        for split, auc in enumerate(values):
            rows.append(
                {
                    "dataset": dataset,
                    "method": "WORC_radiomics",
                    "split": int(split),
                    "auc": float(auc),
                    "source": rel,
                }
            )
        matched += 1
    if matched == 0:
        raise SystemExit(f"No WORC past-performance JSONs in {worc_dir}")
    return rows


def aggregate_per_split(args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    rows.extend(load_nnf_mlp(args.mlp_dir.resolve()))
    if not args.skip_comet:
        rows.extend(load_comet(args.comet_dir.resolve()))
    if not args.skip_mil:
        rows.extend(load_mil(args.mil_dir.resolve()))
    rows.extend(load_fmcib_adjusted(args.fmcib_dir.resolve()))
    if not args.skip_fmcib_paper_architecture:
        rows.extend(
            load_fmcib_paper_architecture(args.fmcib_paper_architecture_dir.resolve())
        )
    if not args.skip_nnf_worc:
        rows.extend(load_nnf_worc_ft(args.nnf_worc_dir.resolve()))
    if not args.skip_worc:
        rows.extend(load_worc_radiomics(args.worc_dir.resolve()))
    frame = pd.DataFrame(rows)
    frame["_d"] = frame["dataset"].map(DATASET_ORDER)
    frame["_m"] = frame["method"].map(lambda m: METHOD_ORDER.get(m, 99))
    frame = (
        frame.sort_values(["_d", "_m", "split"], kind="mergesort")
        .drop(columns=["_d", "_m"])
        .reset_index(drop=True)
    )
    return frame


def build_summary(
    per_split: pd.DataFrame,
    reference_method: str = "WORC_radiomics",
) -> pd.DataFrame:
    """Per dataset×method mean/std plus Welch test vs ``reference_method``."""
    rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        ds = per_split[per_split["dataset"] == dataset]
        if ds.empty:
            continue
        ref = ds.loc[ds["method"] == reference_method, "auc"].to_numpy(dtype=float)
        has_ref = len(ref) > 0
        for method, group in ds.groupby("method", sort=False):
            values = group["auc"].to_numpy(dtype=float)
            mean = float(np.mean(values))
            row: dict[str, object] = {
                "dataset": dataset,
                "method": method,
                "n_splits": int(len(values)),
                "auc_mean": mean,
                "auc_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "auc_min": float(np.min(values)),
                "auc_max": float(np.max(values)),
                "reference_method": reference_method if has_ref else None,
                "mean_diff_vs_reference": None,
                "t_stat_vs_reference": None,
                "p_value_vs_reference": None,
                "significant_0.05_vs_reference": None,
                "source": group["source"].iloc[0],
            }
            if method == reference_method:
                row["mean_diff_vs_reference"] = 0.0
                row["t_stat_vs_reference"] = float("nan")
                row["p_value_vs_reference"] = float("nan")
                row["significant_0.05_vs_reference"] = False
            elif has_ref:
                t_stat, p_value = welch_unpaired(values, ref)
                row["mean_diff_vs_reference"] = mean - float(np.mean(ref))
                row["t_stat_vs_reference"] = t_stat
                row["p_value_vs_reference"] = p_value
                row["significant_0.05_vs_reference"] = bool(
                    p_value == p_value and p_value < 0.05
                )
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary["_d"] = summary["dataset"].map(DATASET_ORDER)
    summary["_m"] = summary["method"].map(lambda m: METHOD_ORDER.get(m, 99))
    return (
        summary.sort_values(["_d", "_m"], kind="mergesort")
        .drop(columns=["_d", "_m"])
        .reset_index(drop=True)
    )


def welch_unpaired(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    result = stats.ttest_ind(a, b, equal_var=False)
    t_stat = float(result.statistic)
    p_value = float(result.pvalue)
    if np.isnan(t_stat) or np.isnan(p_value):
        return float("nan"), float("nan")
    return t_stat, p_value


def build_pairwise(per_split: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        methods = (
            per_split.loc[per_split["dataset"] == dataset, "method"]
            .drop_duplicates()
            .tolist()
        )
        methods = sorted(methods, key=lambda m: METHOD_ORDER.get(m, 99))
        by_method = {
            method: per_split.loc[
                (per_split["dataset"] == dataset) & (per_split["method"] == method),
                "auc",
            ].to_numpy(dtype=float)
            for method in methods
        }
        for method_a, method_b in combinations(methods, 2):
            scores_a = by_method[method_a]
            scores_b = by_method[method_b]
            mean_a = float(np.mean(scores_a))
            mean_b = float(np.mean(scores_b))
            t_stat, p_value = welch_unpaired(scores_a, scores_b)
            rows.append(
                {
                    "dataset": dataset,
                    "method_a": method_a,
                    "method_b": method_b,
                    "n_a": int(len(scores_a)),
                    "n_b": int(len(scores_b)),
                    "mean_a": mean_a,
                    "mean_b": mean_b,
                    "mean_diff": mean_a - mean_b,
                    "t_stat": t_stat,
                    "p_value": p_value,
                    "significant_0.05": bool(p_value == p_value and p_value < 0.05),
                    "test": "welch_unpaired",
                }
            )
    pairwise = pd.DataFrame(rows)
    pairwise["_d"] = pairwise["dataset"].map(DATASET_ORDER)
    pairwise["_a"] = pairwise["method_a"].map(lambda m: METHOD_ORDER.get(m, 99))
    pairwise["_b"] = pairwise["method_b"].map(lambda m: METHOD_ORDER.get(m, 99))
    return (
        pairwise.sort_values(["_d", "_a", "_b"], kind="mergesort")
        .drop(columns=["_d", "_a", "_b"])
        .reset_index(drop=True)
    )


def build_winners(per_split: pd.DataFrame, pairwise: pd.DataFrame, alpha: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        sub = per_split[per_split["dataset"] == dataset]
        if sub.empty:
            continue
        ranking = (
            sub.groupby("method")["auc"]
            .agg(mean="mean", std=lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0)
            .reset_index()
            .sort_values("mean", ascending=False, kind="mergesort")
            .reset_index(drop=True)
        )
        winner = ranking.iloc[0]
        if len(ranking) == 1:
            rows.append(
                {
                    "dataset": dataset,
                    "winner": winner["method"],
                    "winner_mean_auc": float(winner["mean"]),
                    "winner_std_auc": float(winner["std"]),
                    "runner_up": None,
                    "runner_up_mean_auc": None,
                    "mean_diff": None,
                    "p_value": None,
                    "significant_0.05": False,
                    "test": "welch_unpaired",
                }
            )
            continue
        runner = ranking.iloc[1]
        pair = pairwise[
            (pairwise["dataset"] == dataset)
            & (
                (
                    (pairwise["method_a"] == winner["method"])
                    & (pairwise["method_b"] == runner["method"])
                )
                | (
                    (pairwise["method_a"] == runner["method"])
                    & (pairwise["method_b"] == winner["method"])
                )
            )
        ]
        if pair.empty:
            mean_diff = float(winner["mean"] - runner["mean"])
            p_value = float("nan")
        else:
            entry = pair.iloc[0]
            if entry["method_a"] == winner["method"]:
                mean_diff = float(entry["mean_diff"])
            else:
                mean_diff = -float(entry["mean_diff"])
            p_value = float(entry["p_value"])
        rows.append(
            {
                "dataset": dataset,
                "winner": winner["method"],
                "winner_mean_auc": float(winner["mean"]),
                "winner_std_auc": float(winner["std"]),
                "runner_up": runner["method"],
                "runner_up_mean_auc": float(runner["mean"]),
                "mean_diff": mean_diff,
                "p_value": p_value,
                "significant_0.05": bool(p_value == p_value and p_value < alpha),
                "test": "welch_unpaired",
            }
        )
    winners = pd.DataFrame(rows)
    winners["_d"] = winners["dataset"].map(DATASET_ORDER)
    return (
        winners.sort_values("_d", kind="mergesort")
        .drop(columns=["_d"])
        .reset_index(drop=True)
    )


def pivot_overlapping(per_split: pd.DataFrame, methods: list[str] | None = None) -> dict[str, pd.DataFrame]:
    pivots: dict[str, pd.DataFrame] = {}
    for dataset in DATASETS:
        sub = per_split[per_split["dataset"] == dataset]
        if methods is not None:
            sub = sub[sub["method"].isin(methods)]
        if sub.empty:
            continue
        pivot = (
            sub.pivot_table(index="split", columns="method", values="auc", aggfunc="first")
            .sort_index()
            .dropna(how="any")
        )
        if pivot.empty:
            raise SystemExit(
                f"{dataset}: no overlapping splits for methods "
                f"{sorted(sub['method'].unique())}"
            )
        # Stable column order
        ordered = sorted(pivot.columns, key=lambda m: METHOD_ORDER.get(str(m), 99))
        pivots[dataset] = pivot[ordered]
    return pivots


def friedman_nemenyi(pivot: pd.DataFrame, alpha: float) -> pd.DataFrame:
    ranks = pivot.rank(ascending=False, axis=1, method="average")
    mean_ranks = ranks.mean().sort_values()
    friedman_stat, friedman_p = stats.friedmanchisquare(
        *(pivot[c].to_numpy(dtype=float) for c in pivot.columns)
    )
    k, n = len(pivot.columns), len(pivot)
    q_alpha = Q_ALPHA_05.get(k)
    if q_alpha is None:
        raise SystemExit(
            f"No Nemenyi q_alpha tabulated for K={k}; extend Q_ALPHA_05"
        )
    cd = float(q_alpha * np.sqrt((k * (k + 1)) / (6 * n)))
    groups = nemenyi_groups(mean_ranks, cd)
    return pd.DataFrame(
        {
            "method": mean_ranks.index,
            "mean_rank": mean_ranks.values,
            "nemenyi_group": [groups[m] for m in mean_ranks.index],
            "mean_score": pivot[mean_ranks.index].mean().values,
            "std_score": pivot[mean_ranks.index].std(ddof=1).values,
            "friedman_stat": friedman_stat,
            "friedman_p": friedman_p,
            "nemenyi_cd": cd,
            "n_splits": n,
            "n_methods": k,
            "alpha": alpha,
        }
    )


def build_friedman_table(
    per_split: pd.DataFrame, alpha: float, methods: list[str] | None = None
) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    for dataset, pivot in pivot_overlapping(per_split, methods=methods).items():
        table = friedman_nemenyi(pivot, alpha).assign(dataset=dataset)
        tables.append(table)
        print(
            f"\n=== {dataset} Friedman (N={len(pivot)}, K={pivot.shape[1]}) ==="
        )
        for _, row in table.iterrows():
            print(
                f"  {row['mean_rank']:.3f} [{row['nemenyi_group']}] "
                f"{row['method']:16s} "
                f"{row['mean_score']:.3f} ± {row['std_score']:.3f}"
            )
        print(
            f"  chi2={table['friedman_stat'].iloc[0]:.4f} "
            f"p={table['friedman_p'].iloc[0]:.4g} "
            f"CD={table['nemenyi_cd'].iloc[0]:.4f}"
        )
    result = pd.concat(tables, ignore_index=True)
    result = result[["dataset"] + [c for c in result.columns if c != "dataset"]]
    return result


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    per_split = aggregate_per_split(args)
    summary = build_summary(per_split)
    pairwise = build_pairwise(per_split)
    winners = build_winners(per_split, pairwise, args.alpha)

    per_split_path = output_dir / "all_methods_per_split_auc.csv"
    summary_path = output_dir / "all_methods_auc_summary.csv"
    pairwise_path = output_dir / "all_methods_pairwise_welch.csv"
    winners_path = output_dir / "all_methods_dataset_winners.csv"
    friedman_path = output_dir / "all_methods_friedman_ranks.csv"
    friedman_n100_path = output_dir / "all_methods_friedman_ranks_n100.csv"

    per_split.to_csv(per_split_path, index=False)
    summary.to_csv(summary_path, index=False)
    pairwise.to_csv(pairwise_path, index=False)
    winners.to_csv(winners_path, index=False)

    print(
        f"Aggregated {len(per_split)} per-split rows, "
        f"{summary['method'].nunique()} methods, "
        f"{summary['dataset'].nunique()} datasets"
    )
    print(f"Wrote {per_split_path}")
    print(f"Wrote {summary_path}")
    print("\n--- AUC summary (from aggregated per-split) ---")
    print(
        summary.pivot(index="dataset", columns="method", values="auc_mean")
        .reindex(DATASETS)
        .round(4)
        .to_string()
    )
    print("\n--- n_splits ---")
    print(
        summary.pivot(index="dataset", columns="method", values="n_splits")
        .reindex(DATASETS)
        .to_string()
    )

    print("\n=== Friedman on overlapping splits (all loaded methods) ===")
    friedman = build_friedman_table(per_split, args.alpha)
    friedman.to_csv(friedman_path, index=False)
    print(f"Wrote {friedman_path}")

    long_methods = [
        m
        for m in sorted(per_split["method"].unique(), key=lambda x: METHOD_ORDER.get(x, 99))
        if m not in SHORT_FT_METHODS
    ]
    if set(per_split["method"].unique()) & SHORT_FT_METHODS:
        print(
            "\n=== Friedman without WORC-FT (100-split companion when available) ==="
        )
        friedman_n100 = build_friedman_table(
            per_split, args.alpha, methods=long_methods
        )
        friedman_n100.to_csv(friedman_n100_path, index=False)
        print(f"Wrote {friedman_n100_path}")

    print(f"\nWrote {pairwise_path} ({len(pairwise)} pairs)")
    print(f"Wrote {winners_path}")
    print("\n--- Winners ---")
    for _, row in winners.iterrows():
        print(
            f"  {row['dataset']}: {row['winner']} "
            f"({row['winner_mean_auc']:.4f}) vs {row['runner_up']} "
            f"diff={row['mean_diff']:.4f} p={row['p_value']:.4g} "
            f"sig={row['significant_0.05']}"
        )


if __name__ == "__main__":
    main()
