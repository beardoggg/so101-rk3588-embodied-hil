#!/usr/bin/env bash
set -euo pipefail
ACTION="${1:-status}"
BOARD="quark@192.168.66.2"
export SSH_ASKPASS="/home/kenny/bin/ap.sh"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY=":0"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8"

case "${ACTION}" in
  start)
    ssh ${SSH_OPTS} "${BOARD}" "
      pkill -x policy_server_d || true
      pkill -x policy_server_s || true
      sleep 1
      cd ~/learn202609/vla/smolvla_v4
      nohup env LD_LIBRARY_PATH=~/learn202609/vla/lib ./policy_server_smolvla_v4 \
        --port 5561 --num_steps 5 \
        --vision models/vision_encoder_fp16_rk3588.rknn \
        --prefix models/vlm_prefix_fp16_rk3588.rknn \
        --expert models/action_expert_step_fp16_rk3588.rknn \
        --assets models/smolvla_v4_assets.bin \
        > logs/server_5561.log 2>&1 </dev/null &
      echo \$! > logs/server_5561.pid
      for i in \$(seq 1 20); do
        if grep -q 'Listening on 0.0.0.0:5561' logs/server_5561.log 2>/dev/null; then
          break
        fi
        sleep 1
      done
      tail -n 35 logs/server_5561.log
    "
    ;;
  stop)
    ssh ${SSH_OPTS} "${BOARD}" "
      if [ -f ~/learn202609/vla/smolvla_v4/logs/server_5561.pid ]; then
        kill \$(cat ~/learn202609/vla/smolvla_v4/logs/server_5561.pid) 2>/dev/null || true
        rm -f ~/learn202609/vla/smolvla_v4/logs/server_5561.pid
      fi
      pkill -x policy_server_s || true
      sleep 1
      ps -eo pid,rss,comm | grep policy_server || echo '[OK] No policy_server running'
      free -m
    "
    ;;
  status)
    ssh ${SSH_OPTS} "${BOARD}" "
      ps -eo pid,rss,comm | grep policy_server || echo '[INFO] No policy_server running'
      tail -n 20 ~/learn202609/vla/smolvla_v4/logs/server_5561.log 2>/dev/null || true
    "
    ;;
  *)
    echo "Usage: $0 {start|stop|status}"
    exit 1
    ;;
esac
