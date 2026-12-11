#!/usr/bin/env bash
# Upload DualVLA-Edge binary + 3 RKNN models + norm_stats strictly to ~/learn202609/vla/dual_vla/ on RK3588.
# NEVER touches /usr/lib/librknnrt.so (uses ~/learn202609/vla/lib/librknnrt.so via LD_LIBRARY_PATH).
set -euo pipefail

BOARD="quark@192.168.66.2"
DUAL_WIN="/mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/dual_vla"
BIN_SRC="${DUAL_WIN}/rk3588/build/policy_server_dual_vla"
EXP_DIR="${DUAL_WIN}/rknn_export"

export SSH_ASKPASS="/home/kenny/bin/ap.sh"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY=":0"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8"

echo "=== [1] Create isolated target dirs on RK3588 ==="
ssh ${SSH_OPTS} "${BOARD}" 'mkdir -p ~/learn202609/vla/dual_vla/models ~/learn202609/vla/dual_vla/logs'

echo "=== [2] Upload binary, models, norm_stats, and silicon verify sample ==="
scp ${SSH_OPTS} "${BIN_SRC}" "${BOARD}:~/learn202609/vla/dual_vla/policy_server_dual_vla"
scp ${SSH_OPTS} "${EXP_DIR}/yoloe_11s_savpe3_512_int8_rk3588.rknn" "${BOARD}:~/learn202609/vla/dual_vla/models/"
scp ${SSH_OPTS} "${EXP_DIR}/act_vprompt_phase2_fp16_rk3588.rknn" "${BOARD}:~/learn202609/vla/dual_vla/models/"
scp ${SSH_OPTS} "${EXP_DIR}/act_vprompt_phase2_int8_rk3588.rknn" "${BOARD}:~/learn202609/vla/dual_vla/models/"
scp ${SSH_OPTS} "${EXP_DIR}/act_norm_stats.json" "${BOARD}:~/learn202609/vla/dual_vla/models/"
scp ${SSH_OPTS} "${EXP_DIR}/eval_sample0.bin" "${BOARD}:~/learn202609/vla/dual_vla/models/"

echo "=== [3] Dual-side MD5 integrity verification ==="
echo "--- WSL side ---"
md5sum "${BIN_SRC}" \
  "${EXP_DIR}/yoloe_11s_savpe3_512_int8_rk3588.rknn" \
  "${EXP_DIR}/act_vprompt_phase2_fp16_rk3588.rknn" \
  "${EXP_DIR}/act_vprompt_phase2_int8_rk3588.rknn" \
  "${EXP_DIR}/act_norm_stats.json"

echo "--- Board side (~/learn202609/vla/dual_vla) ---"
ssh ${SSH_OPTS} "${BOARD}" '
  chmod +x ~/learn202609/vla/dual_vla/policy_server_dual_vla
  md5sum \
    ~/learn202609/vla/dual_vla/policy_server_dual_vla \
    ~/learn202609/vla/dual_vla/models/yoloe_11s_savpe3_512_int8_rk3588.rknn \
    ~/learn202609/vla/dual_vla/models/act_vprompt_phase2_fp16_rk3588.rknn \
    ~/learn202609/vla/dual_vla/models/act_vprompt_phase2_int8_rk3588.rknn \
    ~/learn202609/vla/dual_vla/models/act_norm_stats.json \
    ~/learn202609/vla/lib/librknnrt.so
  ls -lh ~/learn202609/vla/dual_vla/ ~/learn202609/vla/dual_vla/models/
'
