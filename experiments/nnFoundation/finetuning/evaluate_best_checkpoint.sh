#!/usr/bin/env bash
# Standalone re-eval of an existing run. Prefer Finetune_*.sh (trains then calls
# eval_after_train.sh). Prefer env: EXP_ROOT + METHOD + FOLD → eval_after_train.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${EXP_ROOT:-}" && -n "${METHOD:-}" && -n "${FOLD:-}" ]]; then
  exec bash "$SCRIPT_DIR/eval_after_train.sh"
fi

PRED_OUT="${PRED_OUT:-Results/nnFoundation/finetune/.tmp_infer_manual.pt}"
EXP_DIR="${EXP_DIR:?Set EXP_DIR to the run dir, or EXP_ROOT+METHOD+FOLD for eval_after_train.sh}"
FOLD="${FOLD:-2}"
CHECKPOINT="${CHECKPOINT:-best}"
DATA_ROOT="${DATA_ROOT:-data/glovita_worc_nnunet/Liver}"
METRICS_OUT="${METRICS_OUT:-Results/nnFoundation/finetune/infer_manual_metrics.json}"

mkdir -p "$(dirname "$PRED_OUT")" "$(dirname "$METRICS_OUT")"

glovita_infer \
  --exp_dir "$EXP_DIR" \
  --fold "$FOLD" \
  --checkpoint "$CHECKPOINT" \
  --dataloading.batch_size 1 \
  --metrics acc f1 \
  --pred_output "$PRED_OUT" \
  data:generic3d_dataset_config \
  --data.data_root_dir "$DATA_ROOT" \
  --data.fold "$FOLD" \
  --data.num_classes 2 \
  --data.subtask multiclass

python "$SCRIPT_DIR/pt_metrics.py" "$PRED_OUT" \
  --out "$METRICS_OUT" \
  --exp-dir "$EXP_DIR" \
  --fold "$FOLD" \
  --checkpoint "$CHECKPOINT"

rm -f "$PRED_OUT" "${PRED_OUT%.pt}.csv" "${PRED_OUT%.pt}_results.json" "${PRED_OUT%.pt}.json"
echo "Wrote $METRICS_OUT"
