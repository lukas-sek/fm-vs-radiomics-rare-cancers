#!/usr/bin/env bash
# Infer with best.pt after a finetune run; keep only the metrics JSON under Results/nnFoundation/finetune.
# Env: EXP_ROOT (train --exp_dir), FOLD, METHOD (lora|adapters|bias), DATA_ROOT (optional)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

EXP_ROOT="${EXP_ROOT:?EXP_ROOT required}"
FOLD="${FOLD:?FOLD required}"
METHOD="${METHOD:?METHOD required}"
DATA_ROOT="${DATA_ROOT:-data/glovita_worc_nnunet/Liver}"
CHECKPOINT="${CHECKPOINT:-best}"

METRICS_DIR="Results/nnFoundation/finetune"
mkdir -p "$METRICS_DIR"
METRICS_OUT="${METRICS_DIR}/infer_Liver_${METHOD}_nnunetPre_${FOLD}_metrics.json"
TMP_PRED="${METRICS_DIR}/.tmp_infer_Liver_${METHOD}_nnunetPre_${FOLD}.pt"

# Newest run dir under EXP_ROOT that has fold/checkpoints/best.pt
mapfile -t CKPTS < <(
  find "$EXP_ROOT" -type f -path "*/${FOLD}/checkpoints/${CHECKPOINT}.pt" -printf '%T@\t%p\n' 2>/dev/null \
    | sort -nr \
    | cut -f2-
)
if [[ ${#CKPTS[@]} -eq 0 ]]; then
  echo "No ${CHECKPOINT}.pt under ${EXP_ROOT}/*/…/${FOLD}/checkpoints/" >&2
  exit 1
fi
CKPT_PATH="${CKPTS[0]}"
# .../<run_dir>/<fold>/checkpoints/best.pt → run_dir
RUN_DIR="$(dirname "$(dirname "$(dirname "$CKPT_PATH")")")"
echo "Using run: $RUN_DIR (fold=$FOLD checkpoint=$CHECKPOINT)"

glovita_infer \
  --exp_dir "$RUN_DIR" \
  --fold "$FOLD" \
  --checkpoint "$CHECKPOINT" \
  --dataloading.batch_size 1 \
  --metrics acc f1 \
  --pred_output "$TMP_PRED" \
  data:generic3d_dataset_config \
  --data.data_root_dir "$DATA_ROOT" \
  --data.fold "$FOLD" \
  --data.num_classes 2 \
  --data.subtask multiclass

python "$SCRIPT_DIR/pt_metrics.py" "$TMP_PRED" \
  --out "$METRICS_OUT" \
  --exp-dir "$RUN_DIR" \
  --fold "$FOLD" \
  --checkpoint "$CHECKPOINT"

# Metrics JSON only in finetune/
rm -f "$TMP_PRED" \
  "${TMP_PRED%.pt}.csv" \
  "${TMP_PRED%.pt}_results.json" \
  "${TMP_PRED%.pt}.json" \
  "${METRICS_DIR}/infer_Liver_${METHOD}_nnunetPre_${FOLD}.pt" \
  "${METRICS_DIR}/infer_Liver_${METHOD}_nnunetPre_${FOLD}.csv" \
  "${METRICS_DIR}/infer_Liver_${METHOD}_nnunetPre_${FOLD}_results.json"

echo "Wrote $METRICS_OUT"
