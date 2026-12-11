#!/usr/bin/env bash
set -euo pipefail
BOARD="quark@192.168.66.2"
export SSH_ASKPASS="/home/kenny/bin/ap.sh"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY=":0"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8"

ssh ${SSH_OPTS} "${BOARD}" "
  cd ~/learn202609/vla/smolvla_v4
  LD_LIBRARY_PATH=~/learn202609/vla/lib ./policy_server_smolvla_v4 \
    --vision models/vision_encoder_fp16_rk3588.rknn \
    --prefix models/vlm_prefix_fp16_rk3588.rknn \
    --expert models/action_expert_step_fp16_rk3588.rknn \
    --assets models/smolvla_v4_assets.bin \
    --verify_bin models/smolvla_v4_verify_e2e.bin \
    --runs 5
"
