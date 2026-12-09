#!/usr/bin/env bash
# COMET MIL: extract whole-scan bags for all WORC datasets.
#
# For each dataset (default K=10):
#   feature_extraction --num-augmentations K
#     -> Results/COMET/MIL/<dataset>_mil_augmented_features.csv
#     -> Results/COMET/MIL/<dataset>_mil_features.csv   (aug_id==0 only)
#     -> data/comet/cache/<dataset>_mil_bags/*.pt
#
# Usage (from repo root, on a CUDA host):
#   bash experiments/COMET/MIL/run_extract_all_datasets.sh
#
# Optional env overrides:
#   DATASETS="Liver GIST"   only these datasets (default: all six)
#   K=10                    cached augs in addition to the original (default: 10)
#   DEVICE=cuda
#   PYTHON=python
#   FORCE=1                 rerun even if CSVs already exist
#   EXTRA_EXTRACT_ARGS="--no-cudnn"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
K="${K:-10}"
FORCE="${FORCE:-0}"
EXTRA_EXTRACT_ARGS="${EXTRA_EXTRACT_ARGS:-}"

DATASETS=(${DATASETS:-Lipo Desmoid Liver GIST CRLM Melanoma})

FEATURES_DIR="Results/COMET/MIL"
LOG_DIR="${FEATURES_DIR}/_run_logs"
mkdir -p "$FEATURES_DIR" "$LOG_DIR"

EXTRACT_PY="${SCRIPT_DIR}/feature_extraction.py"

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

echo "=== COMET MIL extract all-datasets ==="
echo "repo:     $REPO_ROOT"
echo "datasets: ${DATASETS[*]}"
echo "K:        $K"
echo "device:   $DEVICE"
echo "python:   $PYTHON"
echo "force:    $FORCE"
echo

for dataset in "${DATASETS[@]}"; do
  echo "---------- ${dataset} ----------"
  extract_dataset "$dataset"
  echo
done

echo "=== finished ==="
echo "Features: $FEATURES_DIR"
echo "Logs:     $LOG_DIR"
ls -1 "$FEATURES_DIR"/*_mil_*features.csv 2>/dev/null || true
