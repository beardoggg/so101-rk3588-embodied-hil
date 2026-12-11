#!/usr/bin/env bash
# Start/Stop/Status control script for DualVLA-Edge C++17 RK3588 server (port 5560).
set -euo pipefail
ACTION="${1:-status}"
ACT_CORE="${2:-2}"
BOARD="quark@192.168.66.2"
export SSH_ASKPASS="/home/kenny/bin/ap.sh"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY=":0"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8"

case "${ACTION}" in
  start)
    ssh ${SSH_OPTS} "${BOARD}" "
      pkill -f '[p]olicy_server_dual_vla --port 5560' || true
      sleep 1
      cd ~/learn202609/vla/dual_vla
      nohup env LD_LIBRARY_PATH=~/learn202609/vla/lib ./policy_server_dual_vla \
        --port 5560 \
        --act_core ${ACT_CORE} \
        --yoloe models/yoloe_11s_savpe3_512_int8_rk3588.rknn \
        --act models/act_vprompt_phase2_fp16_rk3588.rknn \
        --norm_stats models/act_norm_stats.json \
        > logs/server_5560.log 2>&1 </dev/null &
      sleep 2
      tail -n 25 logs/server_5560.log
    "
    ;;
  stop)
    ssh ${SSH_OPTS} "${BOARD}" "
      pkill -f '[p]olicy_server_dual_vla --port 5560' || true
      sleep 1
      ps aux | grep '[p]olicy_server_dual_vla' || true
    "
    ;;
  status)
    ssh ${SSH_OPTS} "${BOARD}" "
      ps aux | grep '[p]olicy_server_dual_vla' || true
      tail -n 20 ~/learn202609/vla/dual_vla/logs/server_5560.log 2>/dev/null || true
    "
    ;;
  *)
    echo "Usage: $0 {start|stop|status} [act_core=1|2]"
    exit 1
    ;;
esac
