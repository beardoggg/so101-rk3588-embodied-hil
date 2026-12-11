#!/usr/bin/env bash
# End-to-end SmolVLA (lerobot/smolvla_base) ONNX split-export + RK3588 RKNN 2.5.0 smoke test.
# Keeps `lerobot_export` and `rknn25` strictly isolated — handoff is purely via .onnx / .npz files!
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIN_PROJ="/mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil"
OUT_ROOT="${HOME}/work/models/smolvla_smoke"
ONNX_DIR="${OUT_ROOT}/onnx"
RKNN_DIR="${OUT_ROOT}/rknn25"

LEROBOT_PY="${HOME}/anaconda3/envs/lerobot_export/bin/python"
RKNN25_PY="${HOME}/anaconda3/envs/rknn25/bin/python"

if [[ ! -x "${LEROBOT_PY}" ]]; then
  echo "[smoke] 'lerobot_export' env missing; run 00_setup_wsl_lerobot_env.sh first." >&2
  exit 1
fi

echo "=== [Stage 1/2] Export lerobot/smolvla_base -> 3 static ONNX subgraphs + 3 cached text embeddings ==="
mkdir -p "${ONNX_DIR}" "${RKNN_DIR}"
export HF_HUB_ENABLE_HF_TRANSFER=0
cd /tmp && "${LEROBOT_PY}" "${SCRIPT_DIR}/01_export_smolvla_onnx.py" \
  --model_id "lerobot/smolvla_base" \
  --out_dir "${ONNX_DIR}" \
  --dataset_dir "${WIN_PROJ}/datasets/so101_multi_object_150" \
  --lang_len 48 \
  --opset 17

echo "=== [Stage 2/2] Convert static ONNX -> RK3588 .rknn (FP16 + INT8/W8A8) using rknn-toolkit2 2.5.0 ==="
cd /tmp && "${RKNN25_PY}" "${SCRIPT_DIR}/02_convert_rknn.py" \
  --onnx_dir "${ONNX_DIR}" \
  --out_dir "${RKNN_DIR}" \
  --precision both

echo "=== Smoke artifacts ready under ${OUT_ROOT} ==="
ls -lh "${ONNX_DIR}"/*.onnx "${RKNN_DIR}"/*.rknn 2>/dev/null || true
