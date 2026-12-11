#!/usr/bin/env bash
# Creates an isolated `lerobot` conda env in WSL for SmolVLA ONNX export
# without modifying existing `train`, `rknn`, `rknn25`, or `rkllm131` environments.
set -euo pipefail

CONDA_ROOT="${HOME}/anaconda3"
CONDA_BIN="${CONDA_ROOT}/bin/conda"
ENV_NAME="lerobot_export"

if [[ ! -x "${CONDA_BIN}" ]]; then
  echo "[ERROR] conda not found at ${CONDA_BIN}" >&2
  exit 1
fi

if [[ ! -d "${CONDA_ROOT}/envs/${ENV_NAME}" ]]; then
  echo "[setup] Creating isolated conda env '${ENV_NAME}' (Python 3.10)..."
  "${CONDA_BIN}" create -y -n "${ENV_NAME}" python=3.10
fi

PIP="${CONDA_ROOT}/envs/${ENV_NAME}/bin/pip"
PY="${CONDA_ROOT}/envs/${ENV_NAME}/bin/python"

echo "[setup] Installing CPU PyTorch (fast, deterministic ONNX export), LeRobot[smolvla], ONNX, and ONNXRuntime..."
"${PIP}" install --upgrade pip
"${PIP}" install "torch>=2.4,<2.7" torchvision --index-url https://download.pytorch.org/whl/cpu
"${PIP}" install "lerobot[smolvla]" onnx onnxruntime onnxscript pillow pyarrow

echo "[setup] Verifying imports..."
cd /tmp && "${PY}" -c "
import torch, transformers, lerobot, onnx, onnxruntime
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
print('OK:', torch.__version__, transformers.__version__, lerobot.__version__, onnx.__version__, onnxruntime.__version__)
"
echo "[setup] Done! Isolated env ready at ${CONDA_ROOT}/envs/${ENV_NAME}"
