#!/usr/bin/env bash
set -euo pipefail

PY="/home/kenny/anaconda3/envs/train/bin/python"
DUAL_WIN="/mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/dual_vla"
CACHE_DIR="/tmp/dual_vla_ft_cache"
BASE_SRC="${DUAL_WIN}/datasets/dual_vla_2600_v30"
AUG_SRC="${DUAL_WIN}/datasets/dual_vla_aug540_v30"
INIT_CKPT="${DUAL_WIN}/checkpoints/act_vprompt_40k/final"
OUT_DIR="${DUAL_WIN}/checkpoints/act_vprompt_phase2_ft"

STEPS="${STEPS:-6000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"

mkdir -p "${CACHE_DIR}" "${OUT_DIR}"

# Stage datasets on fast WSL ext4 (/tmp) to eliminate 9P random-seek bottlenecks during PyAV decoding
if [[ ! -f "${CACHE_DIR}/dual_vla_2600_v30/meta/info.json" ]]; then
  echo "[stage] Copying base 2,600-ep v3.0 dataset -> ${CACHE_DIR}/dual_vla_2600_v30 ..."
  cp -a "${BASE_SRC}" "${CACHE_DIR}/dual_vla_2600_v30"
fi
if [[ ! -f "${CACHE_DIR}/dual_vla_aug540_v30/meta/info.json" ]]; then
  echo "[stage] Copying Phase 2 540-ep v3.0 dataset -> ${CACHE_DIR}/dual_vla_aug540_v30 ..."
  cp -a "${AUG_SRC}" "${CACHE_DIR}/dual_vla_aug540_v30"
fi

echo "[train] Launching Phase 2 rehearsal fine-tuning (steps=${STEPS}, bs=${BATCH_SIZE}, 50/50 replay)..."
"${PY}" "${DUAL_WIN}/policy/train_act_vprompt.py" \
  --dataset_dir "${CACHE_DIR}/dual_vla_2600_v30" \
  --extra_dataset_dir "${CACHE_DIR}/dual_vla_aug540_v30" \
  --extra_sample_ratio 0.50 \
  --init_from_ckpt "${INIT_CKPT}" \
  --output_dir "${OUT_DIR}" \
  --steps "${STEPS}" \
  --batch_size "${BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --lr 5e-5 \
  --lr_backbone 5e-6 \
  --warmup_steps 200 \
  --save_freq 1500 \
  --log_freq 100 \
  --amp bf16 \
  --resume
