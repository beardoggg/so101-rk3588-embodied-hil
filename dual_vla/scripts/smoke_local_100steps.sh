#!/usr/bin/env bash
# Local RTX 4070 100-step smoke test for DualVLA-Edge 4-Channel Visual-Prompted ACT.
# Run in WSL `conda:train`:
#   bash /mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/dual_vla/scripts/smoke_local_100steps.sh
set -euo pipefail

PY="${HOME}/anaconda3/envs/train/bin/python"
DUAL_DIR="/mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/dual_vla"
DS_DIR="${1:-${DUAL_DIR}/datasets/dual_vla_audit_20ep_v30}"
OUT_DIR="${DUAL_DIR}/audit_out/m2_smoke_100steps"

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

"${PY}" "${DUAL_DIR}/policy/train_act_vprompt.py" \
  --dataset_dir "${DS_DIR}" \
  --output_dir "${OUT_DIR}" \
  --steps 100 \
  --batch_size 16 \
  --num_workers 4 \
  --lr 1e-4 \
  --lr_backbone 1e-5 \
  --warmup_steps 15 \
  --chunk_size 40 \
  --img_size 256 \
  --save_freq 50 \
  --log_freq 20 \
  --amp bf16
