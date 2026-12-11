#!/usr/bin/env bash
# Upload binaries and rknn25 librknnrt.so strictly to ~/learn202609/vla/ on RK3588 (192.168.66.2).
set -euo pipefail

BOARD="quark@192.168.66.2"
WIN_BUILD="/mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/rk3588/build"
RKNN_RT="${HOME}/work/third_party/rknn25_rt/librknnrt.so"

export SSH_ASKPASS="${HOME}/bin/ap.sh"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY=":0"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8"

if [[ ! -x "${SSH_ASKPASS}" ]]; then
  echo "[ERROR] ~/bin/ap.sh not found!" >&2
  ls -la "${HOME}/bin/" || true
  exit 1
fi

echo "=== [1] Board baseline check (disk / mem / governor / rknpu) ==="
ssh ${SSH_OPTS} "${BOARD}" '
  mkdir -p ~/learn202609/vla/lib ~/learn202609/vla/models
  df -h / | tail -1
  free -m
  echo "cpu4_gov=$(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_governor 2>/dev/null) cur=$(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq 2>/dev/null)"
  echo "npu_gov=$(cat /sys/class/devfreq/fdab0000.npu/governor 2>/dev/null) cur=$(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null)"
  cat /sys/kernel/debug/rknpu/version 2>/dev/null || true
'

echo "=== [2] Serial upload binaries & rknn25 librknnrt.so ==="
scp ${SSH_OPTS} "${WIN_BUILD}/policy_server" "${BOARD}:~/learn202609/vla/policy_server"
scp ${SSH_OPTS} "${WIN_BUILD}/bench_smolvla_rknn" "${BOARD}:~/learn202609/vla/bench_smolvla_rknn"
scp ${SSH_OPTS} "${RKNN_RT}" "${BOARD}:~/learn202609/vla/lib/librknnrt.so"

echo "=== [3] Dual-side MD5 verification ==="
echo "--- WSL side ---"
md5sum "${WIN_BUILD}/policy_server" "${WIN_BUILD}/bench_smolvla_rknn" "${RKNN_RT}"
echo "--- Board side ---"
ssh ${SSH_OPTS} "${BOARD}" '
  chmod +x ~/learn202609/vla/policy_server ~/learn202609/vla/bench_smolvla_rknn
  md5sum ~/learn202609/vla/policy_server ~/learn202609/vla/bench_smolvla_rknn ~/learn202609/vla/lib/librknnrt.so
  ls -lh ~/learn202609/vla/ ~/learn202609/vla/lib/
'
