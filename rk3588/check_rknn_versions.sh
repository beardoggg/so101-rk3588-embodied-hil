#!/usr/bin/env bash
set -euo pipefail
for env in rknn rknn25 train; do
  PY="${HOME}/anaconda3/envs/${env}/bin/python"
  if [[ -x "${PY}" ]]; then
    echo "=== conda env: ${env} ==="
    cd /tmp && "${PY}" -c "
import importlib.metadata as md, sys
print('python:', sys.version.split()[0])
for pkg in ('rknn-toolkit2', 'onnx', 'onnxruntime', 'torch', 'transformers', 'lerobot'):
    try:
        print(f'  {pkg}: {md.version(pkg)}')
    except Exception:
        pass
"
  fi
done
echo "=== librknnrt.so files in WSL ==="
find "${HOME}/work" -name "librknnrt.so*" 2>/dev/null | head -20
