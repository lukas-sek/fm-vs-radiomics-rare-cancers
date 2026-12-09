#!/usr/bin/env bash
# COMET MIL: extract whole-scan bags and train gated-attention MIL per WORC dataset.
#
# For each dataset (default K=10):
#   1) feature_extraction --num-augmentations K
#        -> *_mil_augmented_features.csv
#        -> *_mil_features.csv                  (aug_id==0 only)
#   2) MIL classification (train on K-cached augs, eval on original)
#
# Usage (from repo root, on a CUDA host):
#   bash experiments/COMET/MIL/run_all_datasets.sh
#
# Optional env overrides:
#   DATASETS="Liver GIST"   only these datasets (default: all six)
#   K=10                    cached augs in addition to the original (default: 10)
#   DEVICE=cuda
#   PYTHON=python
#   FORCE=1                 rerun even if outputs already exist
#   SKIP_EXTRACT=1          only run MIL
#   SKIP_MIL=1              only run feature extraction
#   EXTRA_EXTRACT_ARGS="--no-cudnn"
#   EXTRA_MIL_ARGS="--max-splits 1"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
K="${K:-10}"
FORCE="${FORCE:-0}"
SKIP_EXTRACT="${SKIP_EXTRACT:-0}"
SKIP_MIL="${SKIP_MIL:-0}"
EXTRA_EXTRACT_ARGS="${EXTRA_EXTRACT_ARGS:-}"
EXTRA_MIL_ARGS="${EXTRA_MIL_ARGS:-}"

DATASETS=(${DATASETS:-Lipo Desmoid Liver GIST CRLM Melanoma})

FEATURES_DIR="Results/COMET/MIL"
MIL_DIR="${FEATURES_DIR}/MIL_Results"
LOG_DIR="${FEATURES_DIR}/_run_logs"
mkdir -p "$FEATURES_DIR" "$MIL_DIR" "$LOG_DIR"

EXTRACT_PY="${SCRIPT_DIR}/feature_extraction.py"
MIL_PY="${SCRIPT_DIR}/MIL_classification.py"

orig_csv() {
  local dataset="$1"
  echo "${FEATURES_DIR}/${dataset}_mil_features.csv"
}

aug_csv() {
  local dataset="$1"
  echo "${FEATURES_DIR}/${dataset}_mil_augmented_features.csv"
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
  log="${LOG_DIR}/${dataset}_extract_k${K}.log"

  if should_skip_file "$orig" && should_skip_file "$aug"; then
    echo "[skip] extract ${dataset}: both CSVs exist (FORCE=1 to rerun)"
    return 0
  fi

  echo "[run] extract ${dataset} K=${K}"
  # shellcheck disable=SC2086
  run_logged "$log" \
    "$PYTHON" "$EXTRACT_PY" \
      --dataset "$dataset" \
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

mil_dataset() {
  local dataset="$1"
  local orig aug summary log
  orig="$(orig_csv "$dataset")"
  aug="$(aug_csv "$dataset")"
  summary="${MIL_DIR}/${dataset}_mil_attnmil_cv_summary.csv"
  log="${LOG_DIR}/${dataset}_mil.log"

  if [[ ! -f "$orig" || ! -f "$aug" ]]; then
    echo "[error] need both feature CSVs for MIL:" >&2
    echo "  orig=$orig" >&2
    echo "  aug=$aug" >&2
    exit 1
  fi
  if should_skip_file "$summary"; then
    echo "[skip] MIL ${dataset}: $summary exists (FORCE=1 to rerun)"
    return 0
  fi

  echo "[run] MIL ${dataset}"
  # shellcheck disable=SC2086
  run_logged "$log" \
    "$PYTHON" "$MIL_PY" \
      --dataset "$dataset" \
      --orig-features "$orig" \
      --aug-features "$aug" \
      --device "$DEVICE" \
      $EXTRA_MIL_ARGS

  if [[ ! -f "$summary" ]]; then
    echo "[error] expected MIL summary missing: $summary" >&2
    echo "       (check log: $log)" >&2
    exit 1
  fi
  echo "[done] $summary"
}

echo "=== COMET MIL all-datasets ==="
echo "repo:     $REPO_ROOT"
echo "datasets: ${DATASETS[*]}"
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

  if [[ "$SKIP_MIL" != "1" ]]; then
    mil_dataset "$dataset"
  else
    echo "[skip] MIL (SKIP_MIL=1)"
  fi
  echo
done

echo "=== finished ==="
echo "Features: $FEATURES_DIR"
echo "MIL:      $MIL_DIR"
echo "Logs:     $LOG_DIR"
ls -1 "$FEATURES_DIR"/*_mil_*features.csv 2>/dev/null || true
ls -1 "$MIL_DIR"/*_mil_*_cv_summary.csv 2>/dev/null || true
