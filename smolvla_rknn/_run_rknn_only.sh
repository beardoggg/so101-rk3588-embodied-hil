#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONNX_DIR="${HOME}/work/models/smolvla_smoke/onnx"
RKNN_DIR="${HOME}/work/models/smolvla_smoke/rknn25"
RKNN25_PY="${HOME}/anaconda3/envs/rknn25/bin/python"
mkdir -p "${RKNN_DIR}"
cd /tmp && "${RKNN25_PY}" "${SCRIPT_DIR}/02_convert_rknn.py" \
  --onnx_dir "${ONNX_DIR}" \
  --out_dir "${RKNN_DIR}" \
  --precision both "$@"
