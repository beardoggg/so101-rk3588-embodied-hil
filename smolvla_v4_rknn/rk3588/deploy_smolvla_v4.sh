#!/usr/bin/env bash
set -euo pipefail
BOARD="quark@192.168.66.2"
V4_DIR="/mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/smolvla_v4_rknn"
BIN="${V4_DIR}/rk3588/build/policy_server_smolvla_v4"
RKNN_DIR="${V4_DIR}/rknn"
ONNX_DIR="${V4_DIR}/onnx"

export SSH_ASKPASS="/home/kenny/bin/ap.sh"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY=":0"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8"

echo "=== [1] Stop any running DualVLA server (mutual exclusion on 4 GB RAM) & create smolvla_v4 dirs ==="
ssh ${SSH_OPTS} "${BOARD}" "
  pkill -f '[p]olicy_server_dual_vla' || true
  pkill -f '[p]olicy_server_smolvla_v4' || true
  mkdir -p ~/learn202609/vla/smolvla_v4/models ~/learn202609/vla/smolvla_v4/logs
"

echo "=== [2] Upload binary, 3 FP16 RKNN models, assets bundle, and E2E verify sample ==="
scp ${SSH_OPTS} "${BIN}" "${BOARD}:~/learn202609/vla/smolvla_v4/policy_server_smolvla_v4"
scp ${SSH_OPTS} "${RKNN_DIR}/vision_encoder_fp16_rk3588.rknn" "${BOARD}:~/learn202609/vla/smolvla_v4/models/"
scp ${SSH_OPTS} "${RKNN_DIR}/vlm_prefix_fp16_rk3588.rknn" "${BOARD}:~/learn202609/vla/smolvla_v4/models/"
scp ${SSH_OPTS} "${RKNN_DIR}/action_expert_step_fp16_rk3588.rknn" "${BOARD}:~/learn202609/vla/smolvla_v4/models/"
scp ${SSH_OPTS} "${ONNX_DIR}/smolvla_v4_assets.bin" "${BOARD}:~/learn202609/vla/smolvla_v4/models/"
scp ${SSH_OPTS} "${ONNX_DIR}/smolvla_v4_verify_e2e.bin" "${BOARD}:~/learn202609/vla/smolvla_v4/models/"

echo "=== [3] Dual-side MD5 verification ==="
echo "--- WSL side ---"
md5sum "${BIN}" \
  "${RKNN_DIR}/vision_encoder_fp16_rk3588.rknn" \
  "${RKNN_DIR}/vlm_prefix_fp16_rk3588.rknn" \
  "${RKNN_DIR}/action_expert_step_fp16_rk3588.rknn" \
  "${ONNX_DIR}/smolvla_v4_assets.bin"
echo "--- Board side ---"
ssh ${SSH_OPTS} "${BOARD}" "
  chmod +x ~/learn202609/vla/smolvla_v4/policy_server_smolvla_v4
  md5sum \
    ~/learn202609/vla/smolvla_v4/policy_server_smolvla_v4 \
    ~/learn202609/vla/smolvla_v4/models/vision_encoder_fp16_rk3588.rknn \
    ~/learn202609/vla/smolvla_v4/models/vlm_prefix_fp16_rk3588.rknn \
    ~/learn202609/vla/smolvla_v4/models/action_expert_step_fp16_rk3588.rknn \
    ~/learn202609/vla/smolvla_v4/models/smolvla_v4_assets.bin
  ls -lh ~/learn202609/vla/smolvla_v4/ ~/learn202609/vla/smolvla_v4/models/
"
