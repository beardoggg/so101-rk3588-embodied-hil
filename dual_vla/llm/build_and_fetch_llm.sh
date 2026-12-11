#!/usr/bin/env bash
set -euo pipefail

# Stage B Step 1 & 2: Cross-compile llama.cpp (aarch64 ARMv8.2 fp16+dotprod) + fetch Qwen3-0.6B Q4_K_M GGUF
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_SRC="/home/kenny/work/third_party/llama.cpp"
BUILD_DIR="/home/kenny/work/third_party/llama_build_rk3588"
TC_BIN="/home/kenny/work/third_party/toolchain/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu/bin"
CC="${TC_BIN}/aarch64-none-linux-gnu-gcc"
CXX="${TC_BIN}/aarch64-none-linux-gnu-g++"

OUT_BIN_DIR="${SCRIPT_DIR}/build_rk3588"
OUT_MOD_DIR="${SCRIPT_DIR}/models"
mkdir -p "${OUT_BIN_DIR}" "${OUT_MOD_DIR}"

echo "=== [1/2] Fetch Qwen3-0.6B-Q4_K_M.gguf (hf-mirror -> modelscope fallback) ==="
GGUF_PATH="${OUT_MOD_DIR}/Qwen3-0.6B-Q4_K_M.gguf"
if [ ! -f "${GGUF_PATH}" ] || [ "$(stat -c%s "${GGUF_PATH}")" -lt 300000000 ]; then
  URLS=(
    "https://hf-mirror.com/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf"
    "https://hf-mirror.com/bartowski/Qwen_Qwen3-0.6B-GGUF/resolve/main/Qwen_Qwen3-0.6B-Q4_K_M.gguf"
    "https://modelscope.cn/models/unsloth/Qwen3-0.6B-GGUF/resolve/master/Qwen3-0.6B-Q4_K_M.gguf"
  )
  OK=0
  for U in "${URLS[@]}"; do
    echo "  Trying ${U} ..."
    if curl -fL --retry 3 --connect-timeout 15 -o "${GGUF_PATH}.part" "${U}"; then
      SZ="$(stat -c%s "${GGUF_PATH}.part")"
      if [ "${SZ}" -gt 300000000 ]; then
        mv -f "${GGUF_PATH}.part" "${GGUF_PATH}"
        echo "  [OK] Downloaded Qwen3-0.6B-Q4_K_M.gguf (${SZ} bytes)"
        OK=1
        break
      fi
    fi
    rm -f "${GGUF_PATH}.part"
  done
  if [ "${OK}" -ne 1 ]; then
    echo "[ERROR] Failed to download Qwen3-0.6B-Q4_K_M.gguf from all mirrors!" >&2
    exit 1
  fi
else
  echo "  [SKIP] Already have ${GGUF_PATH} ($(stat -c%s "${GGUF_PATH}") bytes)"
fi
md5sum "${GGUF_PATH}"

echo "=== [2/2] Cross-compile llama.cpp (llama-server + llama-cli) for RK3588 aarch64 ==="
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

# Write clean CMake toolchain file for RK3588 Cortex-A76 (ARMv8.2-A + fp16 + dotprod)
TC_FILE="${BUILD_DIR}/rk3588_toolchain.cmake"
cat > "${TC_FILE}" <<EOF
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER "${CC}")
set(CMAKE_CXX_COMPILER "${CXX}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
EOF

# GCC 9.2 <arm_neon.h> lacks vld1*_x4 intrinsics (added in GCC 10); provide zero-overhead inline shims
COMPAT_H="${BUILD_DIR}/gcc9_neon_compat.h"
cat > "${COMPAT_H}" <<'EOF'
#ifndef GCC9_NEON_COMPAT_H
#define GCC9_NEON_COMPAT_H
#if defined(__aarch64__) && defined(__GNUC__) && (__GNUC__ < 10)
#include <arm_neon.h>
static inline int8x16x4_t vld1q_s8_x4(const int8_t *p) {
    int8x16x4_t r;
    r.val[0] = vld1q_s8(p);
    r.val[1] = vld1q_s8(p + 16);
    r.val[2] = vld1q_s8(p + 32);
    r.val[3] = vld1q_s8(p + 48);
    return r;
}
static inline uint8x16x4_t vld1q_u8_x4(const uint8_t *p) {
    uint8x16x4_t r;
    r.val[0] = vld1q_u8(p);
    r.val[1] = vld1q_u8(p + 16);
    r.val[2] = vld1q_u8(p + 32);
    r.val[3] = vld1q_u8(p + 48);
    return r;
}
static inline int8x8x4_t vld1_s8_x4(const int8_t *p) {
    int8x8x4_t r;
    r.val[0] = vld1_s8(p);
    r.val[1] = vld1_s8(p + 8);
    r.val[2] = vld1_s8(p + 16);
    r.val[3] = vld1_s8(p + 24);
    return r;
}
static inline uint8x8x4_t vld1_u8_x4(const uint8_t *p) {
    uint8x8x4_t r;
    r.val[0] = vld1_u8(p);
    r.val[1] = vld1_u8(p + 8);
    r.val[2] = vld1_u8(p + 16);
    r.val[3] = vld1_u8(p + 24);
    return r;
}
#endif
#endif
EOF

ARCH_FLAGS="-O3 -march=armv8.2-a+fp16+dotprod -mtune=cortex-a76 -fno-finite-math-only -include ${COMPAT_H}"
cmake -S "${LLAMA_SRC}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="${TC_FILE}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="${ARCH_FLAGS}" \
  -DCMAKE_CXX_FLAGS="${ARCH_FLAGS}" \
  -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc -pthread" \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=OFF \
  -DGGML_OPENMP=OFF \
  -DGGML_CPU_ARM_ARCH="armv8.2-a+fp16+dotprod" \
  -DGGML_LLAMAFILE=OFF \
  -DLLAMA_CURL=OFF \
  -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_SERVER=ON

ninja -C "${BUILD_DIR}" -j"$(nproc)" llama-server llama-cli

cp -f "${BUILD_DIR}/bin/llama-server" "${OUT_BIN_DIR}/llama-server"
cp -f "${BUILD_DIR}/bin/llama-cli" "${OUT_BIN_DIR}/llama-cli"
chmod +x "${OUT_BIN_DIR}/llama-server" "${OUT_BIN_DIR}/llama-cli"

echo "=== [DONE] Cross-compiled RK3588 binaries ==="
ls -lh "${OUT_BIN_DIR}/llama-server" "${OUT_BIN_DIR}/llama-cli"
file "${OUT_BIN_DIR}/llama-server"
"${TC_BIN}/aarch64-none-linux-gnu-readelf" -d "${OUT_BIN_DIR}/llama-server" | grep NEEDED || true
md5sum "${OUT_BIN_DIR}/llama-server" "${OUT_BIN_DIR}/llama-cli"
