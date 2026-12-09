#!/usr/bin/env bash
# COMET Slideaggregation: extract K-cached features and train one MLP per WORC dataset.
#
# For each dataset (default FOV=full, K=10):
#   1) feature_extraction --num-augmentations K
#        -> *_slideagg_<fov>_augmented_features.csv (concat, default)
#        -> *_slideagg_<fov>_features.csv           (aug_id==0 only)
#   2) MLP classification (train on K-cached augs, eval on original)
#
# Usage (from repo root, on a CUDA host):
#   bash experiments/COMET/Slideaggregation/run_all_datasets.sh
#
# Optional env overrides:
#   DATASETS="Liver GIST"   only these datasets (default: all six)
#   FOV=full|crop           feature FOV (default: full)
#   VARIANT=concat|channels embedding method (default: concat)
#   MARGIN=16               crop margin when FOV=crop
#   K=10                    cached augs in addition to the original (default: 10)
#   DEVICE=cuda
#   PYTHON=python
#   FORCE=1                 rerun even if outputs already exist
#   SKIP_EXTRACT=1          only run MLP
#   SKIP_MLP=1              only run feature extraction
#   EXTRA_EXTRACT_ARGS="--no-cudnn"
#   EXTRA_MLP_ARGS="--max-splits 1"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
FOV="${FOV:-full}"
VARIANT="${VARIANT:-concat}"
MARGIN="${MARGIN:-16}"
K="${K:-10}"
FORCE="${FORCE:-0}"
SKIP_EXTRACT="${SKIP_EXTRACT:-0}"
SKIP_MLP="${SKIP_MLP:-0}"
EXTRA_EXTRACT_ARGS="${EXTRA_EXTRACT_ARGS:-}"
EXTRA_MLP_ARGS="${EXTRA_MLP_ARGS:-}"

DATASETS=(${DATASETS:-Lipo Desmoid Liver GIST CRLM Melanoma})

case "$VARIANT" in
  concat) FEATURE_STEM="slideagg" ;;
  channels) FEATURE_STEM="slideagg3ch" ;;
  *)
    echo "[error] VARIANT must be concat or channels, got: $VARIANT" >&2
    exit 1
    ;;
esac

FEATURES_DIR="Results/COMET/Slideaggregation"
MLP_DIR="${FEATURES_DIR}/MLP_Results"
LOG_DIR="${FEATURES_DIR}/_run_logs"
mkdir -p "$FEATURES_DIR" "$MLP_DIR" "$LOG_DIR"

EXTRACT_PY="${SCRIPT_DIR}/feature_extraction.py"
MLP_PY="${SCRIPT_DIR}/MLP_classification.py"

orig_csv() {
  local dataset="$1"
  echo "${FEATURES_DIR}/${dataset}_${FEATURE_STEM}_${FOV}_features.csv"
}

aug_csv() {
  local dataset="$1"
  echo "${FEATURES_DIR}/${dataset}_${FEATURE_STEM}_${FOV}_augmented_features.csv"
}

should_skip_file() {
  local path="$1"
  [[ -f "$path" && "$FORCE" != "1" ]]
}

run_logged() {
  local log="$1"
  shift
  echo "[cmd] $*"
  echo "      log: $log"
  # shellcheck disable=SC2086
  "$@" 2>&1 | tee "$log"
}

extract_dataset() {
  local dataset="$1"
  local orig aug log
  orig="$(orig_csv "$dataset")"
  aug="$(aug_csv "$dataset")"
  log="${LOG_DIR}/${dataset}_${FOV}_extract_k${K}.log"

  if should_skip_file "$orig" && should_skip_file "$aug"; then
    echo "[skip] extract ${dataset}: both CSVs exist (FORCE=1 to rerun)"
    return 0
  fi

  echo "[run] extract ${dataset} fov=${FOV} K=${K}"
  # shellcheck disable=SC2086
  run_logged "$log" \
    "$PYTHON" "$EXTRACT_PY" \
      --dataset "$dataset" \
      --variant "$VARIANT" \
      --fov "$FOV" \
      --margin "$MARGIN" \
      --num-augmentations "$K" \
      --device "$DEVICE" \
      $EXTRA_EXTRACT_ARGS

  if [[ ! -f "$orig" || ! -f "$aug" ]]; then
    echo "[error] expected feature CSVs missing after extract:" >&2
    echo "  orig=$orig" >&2
    echo "  aug=$aug" >&2
    exit 1
  fi
  echo "[done] $orig"
  echo "[done] $aug"
}

mlp_dataset() {
  local dataset="$1"
  local orig aug summary log
  orig="$(orig_csv "$dataset")"
  aug="$(aug_csv "$dataset")"
  # Default naming from mlp.yaml (hidden_layer=half, num_hidden_layers=1):
  #   <dataset>_<variant-stem>_<fov>_mlp_h1half_cv_summary.csv
  summary="${MLP_DIR}/${dataset}_${FEATURE_STEM}_${FOV}_mlp_h1half_cv_summary.csv"
  log="${LOG_DIR}/${dataset}_${FOV}_mlp.log"

  if [[ ! -f "$orig" || ! -f "$aug" ]]; then
    echo "[error] need both feature CSVs for MLP:" >&2
    echo "  orig=$orig" >&2
    echo "  aug=$aug" >&2
    exit 1
  fi
  if should_skip_file "$summary"; then
    echo "[skip] MLP ${dataset}: $summary exists (FORCE=1 to rerun)"
    return 0
  fi

  echo "[run] MLP ${dataset} fov=${FOV}"
  # shellcheck disable=SC2086
  run_logged "$log" \
    "$PYTHON" "$MLP_PY" \
      --dataset "$dataset" \
      --variant "$VARIANT" \
      --fov "$FOV" \
      --orig-features "$orig" \
      --aug-features "$aug" \
      --device "$DEVICE" \
      $EXTRA_MLP_ARGS

  if [[ ! -f "$summary" ]]; then
    echo "[error] expected MLP summary missing: $summary" >&2
    echo "       (check hidden_layer in mlp.yaml / log: $log)" >&2
    exit 1
  fi
  echo "[done] $summary"
}

echo "=== COMET Slideaggregation all-datasets ==="
echo "repo:     $REPO_ROOT"
echo "datasets: ${DATASETS[*]}"
echo "fov:      $FOV (margin=$MARGIN)"
echo "variant:  $VARIANT ($FEATURE_STEM)"
echo "K:        $K"
echo "device:   $DEVICE"
echo "python:   $PYTHON"
echo "force:    $FORCE"
echo

for dataset in "${DATASETS[@]}"; do
  echo "---------- ${dataset} ----------"
  if [[ "$SKIP_EXTRACT" != "1" ]]; then
    extract_dataset "$dataset"
  else
    echo "[skip] feature extraction (SKIP_EXTRACT=1)"
  fi

  if [[ "$SKIP_MLP" != "1" ]]; then
    mlp_dataset "$dataset"
  else
    echo "[skip] MLP (SKIP_MLP=1)"
  fi
  echo
done

echo "=== finished ==="
echo "Features: $FEATURES_DIR"
echo "MLP:      $MLP_DIR"
echo "Logs:     $LOG_DIR"
ls -1 "$FEATURES_DIR"/*_"${FEATURE_STEM}"_"${FOV}"_*features.csv 2>/dev/null || true
ls -1 "$MLP_DIR"/*_"${FEATURE_STEM}"_"${FOV}"*_cv_summary.csv 2>/dev/null || true
