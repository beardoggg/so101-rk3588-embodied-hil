#!/usr/bin/env bash
# Serial upload of all 6 SmolVLA RKNN 2.5.0 models strictly to ~/learn202609/vla/models/ on RK3588.
set -euo pipefail

BOARD="quark@192.168.66.2"
RKNN_DIR="${HOME}/work/models/smolvla_smoke/rknn25"

export SSH_ASKPASS="${HOME}/bin/ap.sh"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY=":0"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8"

MODELS=(
  vision_encoder_fp16_rk3588.rknn
  vlm_prefix_fp16_rk3588.rknn
  action_expert_step_fp16_rk3588.rknn
  vision_encoder_int8_rk3588.rknn
  vlm_prefix_int8_rk3588.rknn
  action_expert_step_int8_rk3588.rknn
)

echo "=== Serial upload of 6 RKNN models (~1.07 GB) via direct 1 Gbps link ==="
t0=$(date +%s)
for f in "${MODELS[@]}"; do
  echo "[upload] ${f} ..."
  scp ${SSH_OPTS} "${RKNN_DIR}/${f}" "${BOARD}:~/learn202609/vla/models/${f}"
done
t1=$(date +%s)
echo "[upload] Done in $((t1 - t0)) s"

echo "=== Dual-side MD5 verification ==="
echo "--- WSL side ---"
(cd "${RKNN_DIR}" && md5sum "${MODELS[@]}")
echo "--- Board side ---"
ssh ${SSH_OPTS} "${BOARD}" '
  cd ~/learn202609/vla/models
  md5sum vision_encoder_fp16_rk3588.rknn vlm_prefix_fp16_rk3588.rknn action_expert_step_fp16_rk3588.rknn \
         vision_encoder_int8_rk3588.rknn vlm_prefix_int8_rk3588.rknn action_expert_step_int8_rk3588.rknn
  df -h / | tail -1
'
