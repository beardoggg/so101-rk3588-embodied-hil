#!/usr/bin/env bash
# Cross-compile RK3588 3-core SmolVLA smoke benchmark in WSL against rknn25_rt/librknnrt.so.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/build"
mkdir -p "${OUT_DIR}"

if [[ -f "${HOME}/work/projects/edge-vision/configs/paths.env" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/work/projects/edge-vision/configs/paths.env"
fi

CXX="${CROSS_PREFIX}g++"
RKNN_RT_DIR="${HOME}/work/third_party/rknn25_rt"
RKNN_INC="${HOME}/work/third_party/rkllm-1.3.1/examples/multimodal_model_demo/deploy/3rdparty/librknnrt/Linux/librknn_api/include"

if [[ -d "${RKNN_RT_DIR}/include" ]]; then
  RKNN_INC="${RKNN_RT_DIR}/include"
fi

"${CXX}" -O3 -std=c++17 -Wall -Wextra \
  -I"${RKNN_INC}" \
  "${SCRIPT_DIR}/bench_smolvla_rknn.cpp" \
  -o "${OUT_DIR}/bench_smolvla_rknn" \
  -L"${RKNN_RT_DIR}" -lrknnrt -lpthread -Wl,--allow-shlib-undefined

echo "[build] OK: ${OUT_DIR}/bench_smolvla_rknn"
ls -lh "${OUT_DIR}/bench_smolvla_rknn"
md5sum "${OUT_DIR}/bench_smolvla_rknn"

cat << 'EOF'

--- Upload to RK3588 (never touch /usr/lib; put rknn25 librknnrt.so inside ~/learn202609/vla/lib/) ---
  ssh quark@192.168.66.2 'mkdir -p ~/learn202609/vla/lib ~/learn202609/vla/models'
  scp ~/work/third_party/rknn25_rt/librknnrt.so quark@192.168.66.2:~/learn202609/vla/lib/
  scp build/bench_smolvla_rknn quark@192.168.66.2:~/learn202609/vla/
  # After uploading .rknn models to ~/learn202609/vla/models/:
  ssh quark@192.168.66.2 'LD_LIBRARY_PATH=~/learn202609/vla/lib ~/learn202609/vla/bench_smolvla_rknn \
      ~/learn202609/vla/models/vision_encoder_fp16_rk3588.rknn \
      ~/learn202609/vla/models/vlm_prefix_fp16_rk3588.rknn \
      ~/learn202609/vla/models/action_expert_step_fp16_rk3588.rknn 10 10'
EOF
