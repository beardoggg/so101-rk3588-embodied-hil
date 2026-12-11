#!/usr/bin/env bash
set -euo pipefail
BOARD="quark@192.168.66.2"
export SSH_ASKPASS="/home/kenny/bin/ap.sh"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY=":0"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8"

ssh ${SSH_OPTS} "${BOARD}" '
  cd ~/learn202609/vla/dual_vla
  echo "========================================================================"
  echo "[BOARD BENCH 1] YOLOE-11s-seg INT8 (Core 0) + ACT Phase 2 FP16 (Core 1)"
  echo "========================================================================"
  LD_LIBRARY_PATH=~/learn202609/vla/lib ./policy_server_dual_vla \
    --bench_only --runs 25 \
    --yoloe models/yoloe_11s_savpe3_512_int8_rk3588.rknn \
    --act models/act_vprompt_phase2_fp16_rk3588.rknn \
    --norm_stats models/act_norm_stats.json \
    --verify_bin models/eval_sample0.bin

  echo ""
  echo "========================================================================"
  echo "[BOARD BENCH 2] YOLOE-11s-seg INT8 (Core 0) + ACT Phase 2 INT8 (Core 1)"
  echo "========================================================================"
  LD_LIBRARY_PATH=~/learn202609/vla/lib ./policy_server_dual_vla \
    --bench_only --runs 25 \
    --yoloe models/yoloe_11s_savpe3_512_int8_rk3588.rknn \
    --act models/act_vprompt_phase2_int8_rk3588.rknn \
    --norm_stats models/act_norm_stats.json \
    --verify_bin models/eval_sample0.bin
'
