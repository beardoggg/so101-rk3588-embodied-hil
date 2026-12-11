#!/usr/bin/env bash
# Run RK3588 3-core pinned SmolVLA smoke benchmarks (All FP16, Mixed, All INT8/W8A8)
# back-to-back in a single session using ~/learn202609/vla/lib/librknnrt.so (rknn25).
set -euo pipefail

BOARD="quark@192.168.66.2"
export SSH_ASKPASS="${HOME}/bin/ap.sh"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY=":0"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8"

ssh ${SSH_OPTS} "${BOARD}" '
  set -euo pipefail
  export LD_LIBRARY_PATH="${HOME}/learn202609/vla/lib"
  BIN="${HOME}/learn202609/vla/bench_smolvla_rknn"
  M="${HOME}/learn202609/vla/models"

  echo "=== Environment Snapshot ==="
  echo "cpu4_gov=$(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_governor) npu_gov=$(cat /sys/class/devfreq/fdab0000.npu/governor) npu_cur=$(cat /sys/class/devfreq/fdab0000.npu/cur_freq)"
  free -m

  echo ""
  echo "================================================================"
  echo "  CONFIG A: ALL FP16 (vis=FP16, prefix=FP16, expert=FP16)"
  echo "================================================================"
  "${BIN}" "${M}/vision_encoder_fp16_rk3588.rknn" "${M}/vlm_prefix_fp16_rk3588.rknn" "${M}/action_expert_step_fp16_rk3588.rknn" 5 10
  free -m | grep -E "Mem|内存"

  echo ""
  echo "================================================================"
  echo "  CONFIG B: MIXED (vis=INT8, prefix=W8A8, expert=FP16)"
  echo "================================================================"
  "${BIN}" "${M}/vision_encoder_int8_rk3588.rknn" "${M}/vlm_prefix_int8_rk3588.rknn" "${M}/action_expert_step_fp16_rk3588.rknn" 5 10
  free -m | grep -E "Mem|内存"

  echo ""
  echo "================================================================"
  echo "  CONFIG C: ALL INT8/W8A8 (vis=INT8, prefix=W8A8, expert=W8A8)"
  echo "================================================================"
  "${BIN}" "${M}/vision_encoder_int8_rk3588.rknn" "${M}/vlm_prefix_int8_rk3588.rknn" "${M}/action_expert_step_int8_rk3588.rknn" 5 10
  free -m | grep -E "Mem|内存"
'
