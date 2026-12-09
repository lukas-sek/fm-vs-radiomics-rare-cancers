#!/usr/bin/env bash
# Run remaining Liver nnU-Net PEFT folds: LoRA/adapters 0+1, bias 0+1+2.
# Skips a job if its metrics JSON already exists (unless FORCE=1).
# Usage (on aimlab, from repo root or any cwd):
#   bash experiments/nnFoundation/finetuning/run_peft_liver_folds.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

METRICS_DIR="Results/nnFoundation/finetune"
mkdir -p "$METRICS_DIR"
LOG_DIR="${METRICS_DIR}/_run_logs"
mkdir -p "$LOG_DIR"
FORCE="${FORCE:-0}"

run_one() {
  local method="$1" fold="$2" script="$3"
  local out="${METRICS_DIR}/infer_Liver_${method}_nnunetPre_${fold}_metrics.json"
  local log="${LOG_DIR}/${method}_fold${fold}.log"
  if [[ -f "$out" && "$FORCE" != "1" ]]; then
    echo "[skip] $out already exists (FORCE=1 to rerun)"
    return 0
  fi
  echo "[run] METHOD=$method FOLD=$fold -> $out"
  echo "      log: $log"
  FOLD="$fold" bash "$script" 2>&1 | tee "$log"
  if [[ ! -f "$out" ]]; then
    echo "[error] expected metrics missing: $out" >&2
    exit 1
  fi
  echo "[done] $out"
}

# Bias fold 2 first (only missing fold-2 strategy), then folds 0/1 for all three.
run_one bias 2 "$SCRIPT_DIR/Finetune_ViT_bias.sh"

run_one lora 0 "$SCRIPT_DIR/Finetune_ViT_LoRa.sh"
run_one adapters 0 "$SCRIPT_DIR/Finetune_ViT_adapters.sh"
run_one bias 0 "$SCRIPT_DIR/Finetune_ViT_bias.sh"

run_one lora 1 "$SCRIPT_DIR/Finetune_ViT_LoRa.sh"
run_one adapters 1 "$SCRIPT_DIR/Finetune_ViT_adapters.sh"
run_one bias 1 "$SCRIPT_DIR/Finetune_ViT_bias.sh"

echo "All requested PEFT Liver folds finished."
ls -la "$METRICS_DIR"/*_metrics.json
