#!/usr/bin/env bash
set -euo pipefail
BOARD="quark@192.168.66.2"
export SSH_ASKPASS="${HOME}/bin/ap.sh"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY=":0"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=8"

ACTION="${1:-start}"
if [[ "${ACTION}" == "start" ]]; then
  ssh ${SSH_OPTS} "${BOARD}" '
    if [ -f ~/learn202609/vla/policy_server.pid ]; then
      kill "$(cat ~/learn202609/vla/policy_server.pid)" 2>/dev/null || true
      rm -f ~/learn202609/vla/policy_server.pid
      sleep 0.3
    fi
    cd ~/learn202609/vla
    ldd ./policy_server | grep -E "not found|jpeg|rga" || true
    nohup ./policy_server --port 5555 > ~/learn202609/vla/policy_server.log 2>&1 < /dev/null &
    echo $! > ~/learn202609/vla/policy_server.pid
    sleep 1
    cat ~/learn202609/vla/policy_server.log
  '
else
  ssh ${SSH_OPTS} "${BOARD}" '
    if [ -f ~/learn202609/vla/policy_server.pid ]; then
      kill "$(cat ~/learn202609/vla/policy_server.pid)" 2>/dev/null || true
      rm -f ~/learn202609/vla/policy_server.pid
      sleep 0.3
    fi
    cat ~/learn202609/vla/policy_server.log 2>/dev/null || true
  '
fi
