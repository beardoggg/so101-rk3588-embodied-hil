#!/usr/bin/env bash
# Convert completed 2,600-ep v2.1 atomic dataset -> LeRobot v3.0 + PyAV/Mask verify + tar.gz package.
set -euo pipefail

DUAL_DIR="/mnt/c/Users/kenny/Desktop/work/gemini_202612/so101_vla_hil/dual_vla"
SRC_V21="${DUAL_DIR}/datasets/dual_vla_2600_v21"
DST_V30="${DUAL_DIR}/datasets/dual_vla_2600_v30"
TAR_OUT="${DUAL_DIR}/datasets/dual_vla_2600_v30.tar.gz"
PY="${HOME}/anaconda3/envs/lerobot_export/bin/python"

echo "[1/3] Converting 2600-ep v2.1 -> LeRobot v3.0 & verifying PyAV + lossless masks..."
"${PY}" "${DUAL_DIR}/convert_atomic_v30.py" \
  --src_v21 "${SRC_V21}" \
  --dst_v30 "${DST_V30}" \
  --repo_id "local/dual_vla_2600"

echo "[2/3] Packaging ${TAR_OUT} ..."
tar -czf "${TAR_OUT}" -C "${DUAL_DIR}/datasets" dual_vla_2600_v30

echo "[3/3] Computing size & MD5..."
ls -lh "${TAR_OUT}"
md5sum "${TAR_OUT}"
