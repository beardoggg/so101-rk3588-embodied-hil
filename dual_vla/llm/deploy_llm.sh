#!/usr/bin/env bash
set -euo pipefail

# Stage B Step 3: Deploy cross-compiled llama-server + Qwen3-0.6B-Q4_K_M.gguf + GBNF to RK3588
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BOARD="quark@192.168.66.2"
RDIR="~/learn202609/vla/dual_vla/llm"

export SSH_ASKPASS="/home/kenny/bin/ap.sh"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY=":0"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10"

BIN_SERVER="${SCRIPT_DIR}/build_rk3588/llama-server"
BIN_CLI="${SCRIPT_DIR}/build_rk3588/llama-cli"
GGUF="${SCRIPT_DIR}/models/Qwen3-0.6B-Q4_K_M.gguf"
GBNF="${SCRIPT_DIR}/skill_queue.gbnf"

echo "=== [1] Stop any running llama-server & prepare ${RDIR} ==="
ssh ${SSH_OPTS} "${BOARD}" "pkill -x llama-server || true; mkdir -p ${RDIR}/logs"

echo "=== [2] Upload llama-server, llama-cli, Qwen3-0.6B-Q4_K_M.gguf, skill_queue.gbnf ==="
scp ${SSH_OPTS} "${BIN_SERVER}" "${BIN_CLI}" "${GGUF}" "${GBNF}" "${BOARD}:${RDIR}/"
ssh ${SSH_OPTS} "${BOARD}" "chmod +x ${RDIR}/llama-server ${RDIR}/llama-cli"

echo "=== [3] Dual-side MD5 verification ==="
echo "--- WSL side ---"
md5sum "${BIN_SERVER}" "${BIN_CLI}" "${GGUF}" "${GBNF}"
echo "--- Board side ---"
ssh ${SSH_OPTS} "${BOARD}" "md5sum ${RDIR}/llama-server ${RDIR}/llama-cli ${RDIR}/Qwen3-0.6B-Q4_K_M.gguf ${RDIR}/skill_queue.gbnf; ls -lh ${RDIR}"
