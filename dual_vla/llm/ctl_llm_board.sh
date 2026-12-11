#!/usr/bin/env bash
set -euo pipefail

# Control RK3588 Qwen3-0.6B CPU Slow Brain (`llama-server`) strictly pinned to 4x Cortex-A76 (cpu4-7)
ACTION="${1:-status}"
BOARD="quark@192.168.66.2"
PORT="${2:-8081}"
RDIR="/home/quark/learn202609/vla/dual_vla/llm"

export SSH_ASKPASS="/home/kenny/bin/ap.sh"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY=":0"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8"

case "${ACTION}" in
  start)
    ssh ${SSH_OPTS} "${BOARD}" "
      pkill -x llama-server || true
      pkill -x policy_server_s || true
      sleep 1
      cd ${RDIR}
      nohup taskset -c 4-7 ./llama-server \
        -m Qwen3-0.6B-Q4_K_M.gguf \
        --host 0.0.0.0 --port ${PORT} \
        -t 4 -tb 4 \
        -c 512 -b 128 -ub 128 \
        -ctk q8_0 -ctv q8_0 \
        -np 1 --no-warmup --load-mode none --no-repack \
        --reasoning-budget 0 \
        > logs/llama_${PORT}.log 2>&1 </dev/null &
      echo \$! > logs/llama_${PORT}.pid
      for i in \$(seq 1 30); do
        if curl -sf http://127.0.0.1:${PORT}/health >/dev/null 2>&1; then
          break
        fi
        sleep 1
      done
      echo '=== Health ==='
      curl -s http://127.0.0.1:${PORT}/health || true
      echo ''
      echo '=== CPU Affinity & Memory ==='
      PID=\$(cat logs/llama_${PORT}.pid)
      taskset -pc \"\${PID}\" || true
      grep -E 'VmRSS|VmHWM' /proc/\"\${PID}\"/status || true
      tail -n 15 logs/llama_${PORT}.log
    "
    ;;
  stop)
    ssh ${SSH_OPTS} "${BOARD}" "
      if [ -f ${RDIR}/logs/llama_${PORT}.pid ]; then
        kill \$(cat ${RDIR}/logs/llama_${PORT}.pid) 2>/dev/null || true
        rm -f ${RDIR}/logs/llama_${PORT}.pid
      fi
      pkill -x llama-server || true
      sleep 1
      ps -eo pid,rss,comm | grep llama-server || echo '[OK] llama-server stopped'
      free -m
    "
    ;;
  status)
    ssh ${SSH_OPTS} "${BOARD}" "
      ps -eo pid,rss,psr,comm | grep -E 'llama-server|policy_server' || echo '[INFO] No servers running'
      curl -s http://127.0.0.1:${PORT}/health || true
      echo ''
      free -m
    "
    ;;
  *)
    echo "Usage: $0 {start|stop|status} [port=8081]"
    exit 1
    ;;
esac
