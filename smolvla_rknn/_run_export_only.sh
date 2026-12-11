#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIN_PROJ="/mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil"
ONNX_DIR="${HOME}/work/models/smolvla_smoke/onnx"
LEROBOT_PY="${HOME}/anaconda3/envs/lerobot_export/bin/python"
mkdir -p "${ONNX_DIR}"
export HF_HUB_ENABLE_HF_TRANSFER=0
cd /tmp && "${LEROBOT_PY}" "${SCRIPT_DIR}/01_export_smolvla_onnx.py" \
  --model_id "lerobot/smolvla_base" \
  --out_dir "${ONNX_DIR}" \
  --dataset_dir "${WIN_PROJ}/datasets/so101_multi_object_150" \
  --lang_len 48 \
  --opset 17
