#!/usr/bin/env bash
# Cross-compile RK3588 C++ policy_server in WSL Ubuntu-22.04.
# Follows board discipline: NEVER compile on board; upload ONLY to ~/learn202609/vla/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/build"
mkdir -p "${OUT_DIR}"

# Load verified toolchain & sysroot paths from existing edge-vision setup
if [[ -f "${HOME}/work/projects/edge-vision/configs/paths.env" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/work/projects/edge-vision/configs/paths.env"
fi

CROSS_PREFIX="${CROSS_PREFIX:-${HOME}/work/third_party/toolchain/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu/bin/aarch64-none-linux-gnu-}"
SYS="${RK_SYSROOT:-${HOME}/work/third_party/rk_board_sysroot}"

CXX="${CROSS_PREFIX}g++"
OBJDUMP="${CROSS_PREFIX}objdump"

if ! command -v "${CXX}" >/dev/null 2>&1; then
  echo "[ERROR] Cross compiler not found on PATH: ${CXX}" >&2
  exit 1
fi

echo "[build] CXX=${CXX}"
echo "[build] SYS=${SYS}"

"${CXX}" -O3 -std=c++17 -Wall -Wextra -DUSE_RGA=1 \
  -I"${SYS}/include" -I"${SYS}/include/rga" \
  "${SCRIPT_DIR}/policy_server.cpp" \
  -o "${OUT_DIR}/policy_server" \
  -L"${SYS}/lib" -ljpeg -lrga -lpthread -Wl,--allow-shlib-undefined

echo "[build] OK: ${OUT_DIR}/policy_server"
ls -lh "${OUT_DIR}/policy_server"
md5sum "${OUT_DIR}/policy_server"
echo "[build] NEEDED shared libs:"
"${OBJDUMP}" -p "${OUT_DIR}/policy_server" | grep NEEDED

cat << 'EOF'

--- Upload & Run on RK3588 (192.168.66.2, direct Ethernet) ---
  ssh quark@192.168.66.2 'mkdir -p ~/learn202609/vla'
  scp build/policy_server quark@192.168.66.2:~/learn202609/vla/policy_server
  ssh quark@192.168.66.2 'cd ~/learn202609/vla && ./policy_server --port 5555'

--- Then from Windows PC ---
  .venv\Scripts\python.exe hil_client.py --host 192.168.66.2 --port 5555 --episodes_per_task 2
EOF
