#!/usr/bin/env bash
set -euo pipefail

echo "=== WSL Host ==="
uname -a
echo "HOME=${HOME}"

echo "=== paths.env ==="
if [[ -f "${HOME}/work/projects/edge-vision/configs/paths.env" ]]; then
  cat "${HOME}/work/projects/edge-vision/configs/paths.env"
else
  echo "paths.env NOT FOUND"
fi

echo "=== Toolchain & Sysroot ==="
ls -ld "${HOME}/work/third_party/toolchain/"* 2>/dev/null || true
SYS="${HOME}/work/third_party/rk_board_sysroot"
ls -la "${SYS}" 2>/dev/null || true
ls -la "${SYS}/include" 2>/dev/null || true
ls -la "${SYS}/lib" 2>/dev/null || true

echo "=== Conda Envs ==="
ls -d "${HOME}/anaconda3/envs/"* "${HOME}/miniconda3/envs/"* 2>/dev/null || true

echo "=== rknn env packages ==="
if [[ -x "${HOME}/anaconda3/envs/rknn/bin/python" ]]; then
  cd /tmp && "${HOME}/anaconda3/envs/rknn/bin/python" -c "
import sys
print('python:', sys.version.split()[0])
for mod in ('rknn', 'rknn.api', 'onnx', 'onnxruntime', 'torch', 'transformers', 'lerobot'):
    try:
        m = __import__(mod)
        print(mod, getattr(m, '__version__', 'OK'))
    except Exception as e:
        print(mod, 'MISSING:', type(e).__name__)
"
fi
