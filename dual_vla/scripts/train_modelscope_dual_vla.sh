#!/usr/bin/env bash
# ==============================================================================
# DualVLA-Edge 4-Channel Visual-Prompted ACT — ModelScope Cloud Training Script
#
# Target Hardware:
#   - Primary   : ModelScope Free AMD MI300X (192 GB VRAM, 23 vCPU, 200 GB RAM)
#                 Image: ubuntu22.04-rocm7.2.3-py312-torch2.12.0
#   - Compatible: ModelScope Free NVIDIA A10 (24 GB VRAM)
#                 Image: ubuntu22.04-cuda13.0.3-py312-torch2.13.0
#
# Compliance:
#   - Uses ModelScope Private Dataset / Model Hub for compliant intranet transfer
#     (NO SSH reverse tunnels, NO remote notebook forwarding, NO Modal).
#   - Locks container-native PyTorch/ROCm/CUDA via pip constraints.
#   - Auto-injects pure PyAV patch into `lerobot/datasets/video_utils.py` if
#     `lerobot==0.4.4` is installed alongside newer torchvision without VideoReader.
#
# Usage on ModelScope DSW Notebook Terminal:
#   export MODELSCOPE_API_TOKEN="<your_token>"
#   export MS_DATASET_REPO="<username>/dual-vla-so101-2600"
#   export MS_MODEL_REPO="<username>/dual-vla-act-vprompt"
#   bash /mnt/workspace/train_modelscope_dual_vla.sh 2>&1 | tee -a /mnt/workspace/train_dual_vla.log
# ==============================================================================
set -euo pipefail

WORKSPACE="${WORKSPACE:-/mnt/workspace}"
MS_DATASET_REPO="${MS_DATASET_REPO:-}"
MS_MODEL_REPO="${MS_MODEL_REPO:-}"
TAR_NAME="${TAR_NAME:-dual_vla_2600_v30.tar.gz}"
TAR_PATH="${TAR_PATH:-${WORKSPACE}/${TAR_NAME}}"
DATASET_DIR="${DATASET_DIR:-${WORKSPACE}/datasets/dual_vla_2600_v30}"
CODE_DIR="${CODE_DIR:-${WORKSPACE}/dual_vla_policy}"
RUN_DIR="${RUN_DIR:-${WORKSPACE}/runs/dual_vla_act_2600}"

STEPS="${STEPS:-40000}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
LR="${LR:-1e-4}"
LR_BACKBONE="${LR_BACKBONE:-1e-5}"
CHUNK_SIZE="${CHUNK_SIZE:-40}"
IMG_SIZE="${IMG_SIZE:-256}"
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

mkdir -p "${WORKSPACE}/datasets" "${RUN_DIR}"

echo "=================================================================="
echo "[INFO] DualVLA-Edge 4-Ch ACT ModelScope Training Launcher"
echo "  WORKSPACE   : ${WORKSPACE}"
echo "  DATASET_DIR : ${DATASET_DIR}"
echo "  RUN_DIR     : ${RUN_DIR}"
echo "  CODE_DIR    : ${CODE_DIR}"
echo "  MS_DATASET  : ${MS_DATASET_REPO:-<local tar only>}"
echo "  MS_MODEL    : ${MS_MODEL_REPO:-<no auto upload>}"
echo "  PLAN        : steps=${STEPS}, save_freq=${SAVE_FREQ}, lr=${LR}/${LR_BACKBONE}, chunk=${CHUNK_SIZE}"
echo "=================================================================="

# ------------------------------------------------------------------------------
# [Step 1/5] Detect GPU (AMD MI300X ROCm vs NVIDIA A10 CUDA) & set batch/workers
# ------------------------------------------------------------------------------
echo "[Step 1/5] Detecting GPU hardware & auto-tuning batch_size / workers..."
GPU_INFO="$(python3 - <<'PYEOF'
import torch
is_rocm = bool(getattr(torch.version, "hip", None))
avail = torch.cuda.is_available()
name = torch.cuda.get_device_name(0) if avail else "CPU"
vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if avail else 0.0
print(f"{int(avail)}|{int(is_rocm)}|{vram_gb:.1f}|{name}")
PYEOF
)"
IFS='|' read -r CUDA_AVAIL IS_ROCM VRAM_GB GPU_NAME <<< "${GPU_INFO}"
echo "  GPU   : ${GPU_NAME} (${VRAM_GB} GB VRAM, rocm=${IS_ROCM}, avail=${CUDA_AVAIL})"

if [[ "${CUDA_AVAIL}" != "1" ]]; then
  echo "[ERROR] No GPU detected by PyTorch! Abort." >&2
  exit 1
fi

# Auto-select optimal batch_size & dataloader workers unless user explicitly overrode
if [[ -z "${BATCH_SIZE:-}" ]]; then
  if python3 -c "import sys; sys.exit(0 if float('${VRAM_GB}') >= 80.0 else 1)"; then
    BATCH_SIZE=128   # AMD MI300X (192 GB VRAM): fast high-throughput training
    NUM_WORKERS=12
  elif python3 -c "import sys; sys.exit(0 if float('${VRAM_GB}') >= 20.0 else 1)"; then
    BATCH_SIZE=48    # NVIDIA A10 (24 GB VRAM)
    NUM_WORKERS=6
  else
    BATCH_SIZE=24
    NUM_WORKERS=4
  fi
fi
NUM_WORKERS="${NUM_WORKERS:-8}"
echo "  Tuned : batch_size=${BATCH_SIZE}, num_workers=${NUM_WORKERS}, amp=bf16"

# ------------------------------------------------------------------------------
# [Step 2/5] Lock container-native PyTorch via pip constraints & install deps
# ------------------------------------------------------------------------------
echo "[Step 2/5] Locking native PyTorch/ROCm/CUDA and installing aligned dependencies..."
CONSTRAINTS_FILE="/tmp/ms_dual_vla_torch_constraints.txt"
python3 - <<PYEOF
import importlib.metadata as md, pathlib
pkgs = []
for name in ("torch", "torchvision", "torchaudio", "triton"):
    try:
        v = md.version(name).split("+")[0]
        pkgs.append(f"{name}=={v}")
    except md.PackageNotFoundError:
        pass
pathlib.Path("${CONSTRAINTS_FILE}").write_text("\n".join(pkgs) + "\n", encoding="utf-8")
print("  Locked constraints:", pkgs)
PYEOF

if ! python3 -c "import av, pyarrow, cv2, modelscope" 2>/dev/null; then
  pip install -q -i "${PIP_INDEX}" -c "${CONSTRAINTS_FILE}" \
    av pyarrow opencv-python-headless modelscope huggingface_hub safetensors einops
  pip install -q --no-deps -i "${PIP_INDEX}" lerobot==0.4.4 || true
else
  echo "  Core deps already present (av, pyarrow, cv2, modelscope)."
fi

# Inject pure-PyAV VideoReader compatibility patch into lerobot==0.4.4 if present
python3 - <<'PYEOF'
import importlib.util, pathlib, torchvision
spec = importlib.util.find_spec("lerobot.datasets.video_utils")
if spec is None or spec.origin is None:
    print("  lerobot.datasets.video_utils not installed (not needed by native PyAV Dataset).")
else:
    has_vr = hasattr(getattr(torchvision, "io", None), "VideoReader")
    vu_path = pathlib.Path(spec.origin)
    src = vu_path.read_text(encoding="utf-8")
    if not has_vr and "PURE_PYAV_PATCH_APPLIED" not in src:
        patch_fn = '''
# PURE_PYAV_PATCH_APPLIED
def decode_video_frames_torchvision(video_path, timestamps, tolerance_s, backend="pyav", log_loaded_timestamps=False):
    import av, torch
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    tb = float(stream.time_base)
    frames, ts_list = [], []
    min_ts, max_ts = min(timestamps), max(timestamps)
    container.seek(max(0, int((min_ts - 0.5) / tb)), stream=stream, backward=True)
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        t = float(frame.pts) * tb
        if t >= min_ts - tolerance_s - 0.25:
            arr = frame.to_ndarray(format="rgb24")
            frames.append(torch.from_numpy(arr).permute(2, 0, 1))
            ts_list.append(t)
        if t > max_ts + tolerance_s + 0.25:
            break
    container.close()
    q_ts = torch.tensor(timestamps, dtype=torch.float64)
    l_ts = torch.tensor(ts_list, dtype=torch.float64)
    _, argmin = torch.cdist(q_ts[:, None], l_ts[:, None], p=1).min(1)
    return torch.stack([frames[int(i)] for i in argmin]).float() / 255.0
'''
        vu_path.write_text(src + "\n" + patch_fn, encoding="utf-8")
        print(f"  [OK] Patched pure-PyAV VideoReader fallback in {vu_path}")
    else:
        print(f"  [OK] lerobot video_utils compatible (VideoReader={has_vr})")
PYEOF

# ------------------------------------------------------------------------------
# [Step 3/5] Download dataset from ModelScope Private Dataset Hub & extract
# ------------------------------------------------------------------------------
echo "[Step 3/5] Preparing DualVLA-Edge LeRobot v3.0 dataset..."
if [[ ! -f "${DATASET_DIR}/meta/info.json" ]]; then
  if [[ ! -f "${TAR_PATH}" ]]; then
    if [[ -z "${MS_DATASET_REPO}" ]]; then
      echo "[ERROR] Neither ${DATASET_DIR} nor ${TAR_PATH} exists, and MS_DATASET_REPO is empty!" >&2
      exit 1
    fi
    echo "  Downloading ${TAR_NAME} from ModelScope dataset ${MS_DATASET_REPO} ..."
    python3 - <<PYEOF
import os
from modelscope.hub.api import HubApi
from modelscope.hub.snapshot_download import dataset_snapshot_download

token = os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
if token:
    HubApi().login(token)
local_dir = dataset_snapshot_download(
    dataset_id="${MS_DATASET_REPO}",
    allow_patterns=["${TAR_NAME}", "dual_vla_policy/*"],
    local_dir="${WORKSPACE}/ms_dl_cache",
)
print("  Downloaded into:", local_dir)
PYEOF
    if [[ -f "${WORKSPACE}/ms_dl_cache/${TAR_NAME}" ]]; then
      ln -sf "${WORKSPACE}/ms_dl_cache/${TAR_NAME}" "${TAR_PATH}"
    fi
    if [[ -d "${WORKSPACE}/ms_dl_cache/dual_vla_policy" && ! -f "${CODE_DIR}/train_act_vprompt.py" ]]; then
      cp -r "${WORKSPACE}/ms_dl_cache/dual_vla_policy" "${CODE_DIR}"
    fi
  fi
  echo "  Extracting ${TAR_PATH} -> ${WORKSPACE}/datasets/ ..."
  tar -xzf "${TAR_PATH}" -C "${WORKSPACE}/datasets/"
fi

# Verify dataset integrity before burning GPU hours
python3 - <<PYEOF
import json, pathlib
ds = pathlib.Path("${DATASET_DIR}")
info = json.loads((ds / "meta/info.json").read_text())
manifest = json.loads((ds / "masks/manifest.json").read_text())
print(f"  [OK] Dataset verified: version={info.get('codebase_version')}, "
      f"episodes={info['total_episodes']}, frames={info['total_frames']}, "
      f"mask_entries={len(manifest['episodes'])}")
assert info["total_episodes"] == len(manifest["episodes"])
PYEOF

if [[ ! -f "${CODE_DIR}/train_act_vprompt.py" ]]; then
  echo "[ERROR] Training code not found at ${CODE_DIR}/train_act_vprompt.py" >&2
  exit 1
fi

# ------------------------------------------------------------------------------
# [Step 4/5] Launch 4-Channel Visual-Prompted ACT training (with auto-resume)
# ------------------------------------------------------------------------------
echo "[Step 4/5] Launching DualVLA-Edge 4-Ch ACT training (${STEPS} steps, BS=${BATCH_SIZE})..."
# Pre-download ResNet-18 ImageNet weights with retry so PyTorch hub never fails mid-download
export TORCH_HOME="${WORKSPACE}/torch_cache"
mkdir -p "${TORCH_HOME}/hub/checkpoints"
if [[ ! -s "${TORCH_HOME}/hub/checkpoints/resnet18-f37072fd.pth" ]]; then
  echo "  Pre-fetching ResNet-18 ImageNet weights..."
  curl -fsSL --retry 5 --retry-delay 3 -o "${TORCH_HOME}/hub/checkpoints/resnet18-f37072fd.pth" \
    "https://download.pytorch.org/models/resnet18-f37072fd.pth" || rm -f "${TORCH_HOME}/hub/checkpoints/resnet18-f37072fd.pth"
fi

python3 "${CODE_DIR}/train_act_vprompt.py" \
  --dataset_dir "${DATASET_DIR}" \
  --output_dir "${RUN_DIR}" \
  --steps "${STEPS}" \
  --batch_size "${BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --lr "${LR}" \
  --lr_backbone "${LR_BACKBONE}" \
  --chunk_size "${CHUNK_SIZE}" \
  --img_size "${IMG_SIZE}" \
  --save_freq "${SAVE_FREQ}" \
  --log_freq 100 \
  --amp bf16 \
  --resume \
  --ms_upload_repo "${MS_MODEL_REPO}"

# ------------------------------------------------------------------------------
# [Step 5/5] Package final checkpoint archive & final ModelScope Hub sync
# ------------------------------------------------------------------------------
echo "[Step 5/5] Packaging final checkpoint archive..."
FINAL_TAR="${WORKSPACE}/dual_vla_act_final_step${STEPS}.tar.gz"
tar -czf "${FINAL_TAR}" -C "${RUN_DIR}" final train_summary.json
ls -lh "${FINAL_TAR}"

if [[ -n "${MS_MODEL_REPO}" && -n "${MODELSCOPE_API_TOKEN:-}" ]]; then
  python3 - <<PYEOF
import os
from modelscope.hub.api import HubApi
api = HubApi()
api.login(os.environ["MODELSCOPE_API_TOKEN"].strip())
api.upload_file(
    path_or_fileobj="${FINAL_TAR}",
    path_in_repo="$(basename "${FINAL_TAR}")",
    repo_id="${MS_MODEL_REPO}",
    repo_type="model",
    commit_message="Upload final DualVLA-Edge 4-ch ACT tar.gz archive",
)
print("  [OK] Uploaded archive to modelscope://${MS_MODEL_REPO}")
PYEOF
fi

echo "=================================================================="
echo "[DONE] DualVLA-Edge training finished! Final archive: ${FINAL_TAR}"
echo "=================================================================="
