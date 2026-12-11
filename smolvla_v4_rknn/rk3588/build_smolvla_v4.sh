#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/build"
mkdir -p "${OUT_DIR}"

if [[ -f "${HOME}/work/projects/edge-vision/configs/paths.env" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/work/projects/edge-vision/configs/paths.env"
fi

CROSS_PREFIX="${CROSS_PREFIX:-${HOME}/work/third_party/toolchain/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu/bin/aarch64-none-linux-gnu-}"
SYS="${RK_SYSROOT:-${HOME}/work/third_party/rk_board_sysroot}"
RKNN_RT_DIR="${HOME}/work/third_party/rknn25_rt"
RKNN_INC="${HOME}/work/third_party/rkllm-1.3.1/examples/multimodal_model_demo/deploy/3rdparty/librknnrt/Linux/librknn_api/include"
if [[ -d "${RKNN_RT_DIR}/include" ]]; then
  RKNN_INC="${RKNN_RT_DIR}/include"
fi

CXX="${CROSS_PREFIX}g++"
OBJDUMP="${CROSS_PREFIX}objdump"

"${CXX}" -O3 -std=c++17 -Wall -Wextra -DUSE_RGA=1 \
  -I"${SYS}/include" -I"${SYS}/include/rga" -I"${RKNN_INC}" \
  "${SCRIPT_DIR}/policy_server_smolvla_v4.cpp" \
  -o "${OUT_DIR}/policy_server_smolvla_v4" \
  -L"${RKNN_RT_DIR}" -L"${SYS}/lib" \
  -lrknnrt -ljpeg -lrga -lpthread -Wl,--allow-shlib-undefined

echo "[build] OK: ${OUT_DIR}/policy_server_smolvla_v4"
ls -lh "${OUT_DIR}/policy_server_smolvla_v4"
md5sum "${OUT_DIR}/policy_server_smolvla_v4"
"${OBJDUMP}" -p "${OUT_DIR}/policy_server_smolvla_v4" | grep NEEDED
