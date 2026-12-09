#!/usr/bin/env bash
# Extract channel-stacked COMET features for every cohort, tune on Liver,
# then run each cohort's MLP CV with the Liver-selected hyperparameters.
#
# Outputs are isolated under Results/COMET/Slideaggregation_3slice_channels/.
#
# Usage (from any directory):
#   bash experiments/COMET/Slideaggregation/run_channels_liver_sweep.sh
#
# Optional environment overrides:
#   DATASETS="Liver GIST"   cohorts to process (default: all six)
#   K=10                    augmented variants per lesion (must be >= 1)
#   TRIALS=30               Optuna trials on Liver
#   DEVICE=cuda             device for extraction, sweep, and classification
#   PYTHON=python
#   FORCE=1                 rerun extraction even if both feature CSVs exist
#   EXTRA_EXTRACT_ARGS="--no-cudnn"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
K="${K:-10}"
TRIALS="${TRIALS:-30}"
FORCE="${FORCE:-0}"
EXTRA_EXTRACT_ARGS="${EXTRA_EXTRACT_ARGS:-}"
DATASETS=(${DATASETS:-Lipo Desmoid Liver GIST CRLM Melanoma})

if [[ "$K" -lt 1 ]]; then
  echo "[error] K must be at least 1 so an augmented feature CSV is produced" >&2
  exit 1
fi
if [[ "$TRIALS" -lt 1 ]]; then
  echo "[error] TRIALS must be at least 1" >&2
  exit 1
fi
if [[ ! " ${DATASETS[*]} " =~ " Liver " ]]; then
  echo "[error] DATASETS must include Liver because its features are used for tuning" >&2
  exit 1
fi

OUT_ROOT="Results/COMET/Slideaggregation_3slice_channels"
FEATURES_DIR="${OUT_ROOT}/Features"
CACHE_DIR="${OUT_ROOT}/FeatureCache"
SWEEP_DIR="${OUT_ROOT}/HyperparamSweep"
MLP_DIR="${OUT_ROOT}/MLP_Results"
LOG_DIR="${OUT_ROOT}/_logs"
mkdir -p "$FEATURES_DIR" "$CACHE_DIR" "$SWEEP_DIR" "$MLP_DIR" "$LOG_DIR"

EXTRACT_PY="${SCRIPT_DIR}/feature_extraction.py"
SWEEP_PY="${SCRIPT_DIR}/MLP_hyperparam_sweep.py"
MLP_PY="${SCRIPT_DIR}/MLP_classification.py"
BEST_CONFIG="${SWEEP_DIR}/Liver_slideagg3ch_mlp_hparam_sweep_best.yaml"

orig_csv() {
  echo "${FEATURES_DIR}/$1_slideagg3ch_full_features.csv"
}

aug_csv() {
  echo "${FEATURES_DIR}/$1_slideagg3ch_full_augmented_features.csv"
}

run_extract() {
  local dataset="$1"
  local orig aug log
  orig="$(orig_csv "$dataset")"
  aug="$(aug_csv "$dataset")"
  log="${LOG_DIR}/${dataset}_extract.log"

  if [[ "$FORCE" != "1" && -f "$orig" && -f "$aug" ]]; then
    echo "[skip] ${dataset} channel features already exist (FORCE=1 to rerun)"
    return
  fi

  echo "[extract] ${dataset}"
  # EXTRA_EXTRACT_ARGS is intentionally word-split for CLI options.
  # shellcheck disable=SC2086
  "$PYTHON" "$EXTRACT_PY" \
    --dataset "$dataset" \
    --variant channels \
    --fov full \
    --num-augmentations "$K" \
    --cache-dir "${CACHE_DIR}/${dataset}" \
    --output-csv "$aug" \
    --device "$DEVICE" \
    $EXTRA_EXTRACT_ARGS 2>&1 | tee "$log"

  "$PYTHON" -c \
    'import pandas as pd, sys; frame = pd.read_csv(sys.argv[1]); frame.loc[frame["augmentation_id"] == 0].to_csv(sys.argv[2], index=False)' \
    "$aug" "$orig"

  if [[ ! -f "$orig" || ! -f "$aug" ]]; then
    echo "[error] extraction did not produce both feature files for ${dataset}" >&2
    echo "  expected original: $orig" >&2
    echo "  expected augmented: $aug" >&2
    exit 1
  fi
}

for dataset in "${DATASETS[@]}"; do
  run_extract "$dataset"
done

echo "[sweep] Liver channel features (${TRIALS} trials)"
"$PYTHON" "$SWEEP_PY" \
  --dataset Liver \
  --variant channels \
  --orig-features "$(orig_csv Liver)" \
  --aug-features "$(aug_csv Liver)" \
  --output-dir "$SWEEP_DIR" \
  --trials "$TRIALS" \
  --device "$DEVICE" \
  2>&1 | tee "${LOG_DIR}/Liver_hyperparam_sweep.log"

if [[ ! -f "$BEST_CONFIG" ]]; then
  echo "[error] Liver sweep did not produce the expected config: $BEST_CONFIG" >&2
  exit 1
fi

for dataset in "${DATASETS[@]}"; do
  echo "[classify] ${dataset} using Liver-selected hyperparameters"
  "$PYTHON" "$MLP_PY" \
    --dataset "$dataset" \
    --variant channels \
    --fov full \
    --config "$BEST_CONFIG" \
    --orig-features "$(orig_csv "$dataset")" \
    --aug-features "$(aug_csv "$dataset")" \
    --output-dir "$MLP_DIR" \
    --device "$DEVICE" \
    2>&1 | tee "${LOG_DIR}/${dataset}_classification.log"
done

echo "=== completed channel-stacked COMET workflow ==="
echo "Features:    $FEATURES_DIR"
echo "Token cache: $CACHE_DIR"
echo "Best config: $BEST_CONFIG"
echo "MLP results: $MLP_DIR"
