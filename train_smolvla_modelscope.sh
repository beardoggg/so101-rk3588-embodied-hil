#!/usr/bin/env bash
# ==============================================================================
# SO-ARM101 Multi-Object SmolVLA (450M) Fine-Tuning on ModelScope Free A10 (24GB)
# 镜像适配: ubuntu22.04-cuda13.0.3-py312-torch2.13.0
#
# 使用方法:
#   1. 将本地 datasets/so101_multi_object_450_paired_v30.tar.gz 上传到:
#        /mnt/workspace/so101_multi_object_450_paired_v30.tar.gz
#   2. 将本脚本放到 /mnt/workspace/train_smolvla_modelscope.sh
#   3. 运行（推荐用 nohup 或 tmux 后台运行，断连后重跑会自动断点续训）:
#        chmod +x /mnt/workspace/train_smolvla_modelscope.sh
#        bash /mnt/workspace/train_smolvla_modelscope.sh 2>&1 | tee -a /mnt/workspace/train_smolvla.log
# ==============================================================================

set -euo pipefail

# ---------------------------- 1. 全局路径与超参配置 ----------------------------
export WORKSPACE="${WORKSPACE:-/mnt/workspace}"
DATASET_NAME="so101_multi_object_450_paired"
REPO_ID="local/${DATASET_NAME}"
JOB_NAME="so101_smolvla_450_paired"

TAR_PATH="${WORKSPACE}/${DATASET_NAME}_v30.tar.gz"
DATASET_ROOT="${WORKSPACE}/datasets"
DS_DIR="${DATASET_ROOT}/${REPO_ID}"
RUN_DIR="${WORKSPACE}/runs/${JOB_NAME}"
HF_CACHE_DIR="${WORKSPACE}/hf_cache"
MS_CACHE_DIR="${WORKSPACE}/ms_cache"
EXPORT_TAR="${WORKSPACE}/${JOB_NAME}_20k_pretrained.tar.gz"

# 与阶段 1/3 严格对齐的超参数（官方冻结视觉+VLM 策略）
STEPS="${STEPS:-20000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SAVE_FREQ="${SAVE_FREQ:-2500}"
LOG_FREQ="${LOG_FREQ:-100}"
LR="${LR:-1e-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-42}"
# 设为 1 可仅保留最新一份 training_state（省约 50% 磁盘），全部 2500 步 pretrained_model 均保留
PRUNE_OLD_TRAINING_STATES="${PRUNE_OLD_TRAINING_STATES:-1}"

# 国内镜像源与 AMP/CUDA 环境变量
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST:-pypi.tuna.tsinghua.edu.cn}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_CACHE_DIR}"
export MODELSCOPE_CACHE="${MS_CACHE_DIR}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export TOKENIZERS_PARALLELISM="false"
export ACCELERATE_MIXED_PRECISION="bf16"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "${DATASET_ROOT}" "${RUN_DIR}" "${HF_CACHE_DIR}" "${MS_CACHE_DIR}"

echo "=================================================================="
echo "[INFO] ModelScope A10 SmolVLA 微调启动"
echo "  WORKSPACE : ${WORKSPACE}"
echo "  TAR_PATH  : ${TAR_PATH}"
echo "  RUN_DIR   : ${RUN_DIR}"
echo "  HF_MIRROR : ${HF_ENDPOINT}"
echo "  PIP_INDEX : ${PIP_INDEX_URL}"
echo "  CONFIG    : steps=${STEPS}, bs=${BATCH_SIZE}, lr=${LR}, save_freq=${SAVE_FREQ}, AMP=bf16"
echo "=================================================================="

# ---------------------------- 2. GPU & 数据集压缩包检查 ----------------------------
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[ERROR] 未检测到 nvidia-smi，请确认已选择 GPU 实例（A10 24GB）。"
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader

if [[ ! -f "${DS_DIR}/meta/info.json" && ! -f "${TAR_PATH}" ]]; then
  echo "[ERROR] 未找到数据集压缩包: ${TAR_PATH}"
  echo "请先将本地 so101_multi_object_450_paired_v30.tar.gz 上传到 /mnt/workspace/ 目录。"
  exit 1
fi

# ---------------------------- 3. 无损安装 lerobot==0.4.4 ----------------------------
# 关键：锁定容器自带的 torch / torchvision / torchaudio 版本，严禁卸载重装破坏 CUDA 13.0
echo "[Step 1/5] 锁定容器原装 PyTorch 并安装 lerobot==0.4.4 对齐依赖..."

export ORIG_TORCH_VER="$(python3 -c 'import torch; print(torch.__version__)')"
echo "  原装 torch 版本: ${ORIG_TORCH_VER}"

python3 - <<'PYEOF'
import importlib.metadata as meta

constraints = []
for pkg in ("torch", "torchvision", "torchaudio"):
    try:
        v = meta.version(pkg)
        constraints.append(f"{pkg}=={v}")
    except meta.PackageNotFoundError:
        pass

with open("/tmp/ms_torch_constraints.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(constraints) + "\n")
print("  已写入版本保护约束 /tmp/ms_torch_constraints.txt:", constraints)
PYEOF

NEED_INSTALL="$(python3 - <<'PYEOF'
import importlib.metadata as meta

def ver(p):
    try:
        return meta.version(p)
    except meta.PackageNotFoundError:
        return ""

ok = (
    ver("lerobot") == "0.4.4"
    and ver("transformers") == "4.57.6"
    and ver("num2words") == "0.5.14"
    and ver("draccus") == "0.10.0"
    and ver("av").startswith("15.")
)
print("0" if ok else "1")
PYEOF
)"

if [[ "${NEED_INSTALL}" == "1" ]]; then
  # 先装非 torch 的运行依赖（带 -c 约束保护原装 torch/torchvision）
  python3 -m pip install -q --upgrade-strategy only-if-needed \
    -c /tmp/ms_torch_constraints.txt \
    "transformers==4.57.6" \
    "num2words==0.5.14" \
    "draccus==0.10.0" \
    "accelerate>=1.10.0,<2.0.0" \
    "safetensors>=0.4.3,<1.0.0" \
    "datasets>=4.0.0,<5.0.0" \
    "diffusers>=0.27.2,<0.36.0" \
    "huggingface-hub>=0.34.2,<0.36.0" \
    "einops>=0.8.0,<0.9.0" \
    "opencv-python-headless>=4.9.0,<4.13.0" \
    "jsonlines>=4.0.0,<5.0.0" \
    "packaging>=24.2,<26.0" \
    "pynput>=1.7.7,<1.9.0" \
    "pyserial>=3.5,<4.0" \
    "gymnasium>=1.1.1,<2.0.0" \
    "deepdiff>=7.0.1,<9.0.0" \
    "imageio[ffmpeg]>=2.34.0,<3.0.0" \
    "termcolor>=2.4.0,<4.0.0" \
    "wandb>=0.24.0,<0.25.0"

  # 优先安装精确对齐的 av==15.1.0，若 py312 镜像源缺失则退回 15.x
  if ! python3 -m pip install -q -c /tmp/ms_torch_constraints.txt "av==15.1.0"; then
    echo "  [WARN] av==15.1.0 未命中预编译轮子，自动安装 av>=15.0.0,<16.0.0..."
    python3 -m pip install -q -c /tmp/ms_torch_constraints.txt "av>=15.0.0,<16.0.0"
  fi

  # 关键：使用 --no-deps 安装 lerobot==0.4.4，跳过其 torch<2.11 与 torchcodec 限制
  python3 -m pip install -q --no-deps "lerobot==0.4.4"
else
  echo "  依赖已就绪，跳过 pip install。"
fi

# 严格校验 CUDA / 原装 PyTorch 未被破坏，并兼容 torchvision>=0.26 移除 VideoReader 的变动
python3 - <<'PYEOF'
import av, inspect, lerobot, os, shutil, torch, torchvision, transformers
from pathlib import Path
from lerobot.datasets import video_utils

orig_torch = os.environ["ORIG_TORCH_VER"]
print(f"  torch        : {torch.__version__} (cuda={torch.version.cuda}, avail={torch.cuda.is_available()})")
print(f"  torchvision  : {torchvision.__version__} (VideoReader={hasattr(torchvision.io, 'VideoReader')})")
print(f"  lerobot      : {lerobot.__version__}")
print(f"  transformers : {transformers.__version__}")
print(f"  pyav (av)    : {av.__version__}")
assert torch.__version__ == orig_torch, f"PyTorch 版本发生意外变动: {torch.__version__} != {orig_torch}"
assert torch.cuda.is_available(), "CUDA 不可用！请检查 GPU 环境。"
assert lerobot.__version__ == "0.4.4", f"lerobot 版本错误: {lerobot.__version__}"
assert transformers.__version__ == "4.57.6", f"transformers 版本错误: {transformers.__version__}"

# torchvision 0.28+ 已彻底移除 torchvision.io.VideoReader；
# 若检测到缺失，为 lerobot/datasets/video_utils.py 打上纯 PyAV (import av) 兼容补丁（DataLoader 多进程同样生效）
if not hasattr(torchvision.io, "VideoReader"):
    vu_path = Path(inspect.getfile(video_utils))
    src = vu_path.read_text(encoding="utf-8")
    marker = "# [MS_PURE_PYAV_PATCH]"
    if marker not in src:
        backup = vu_path.with_suffix(".py.orig")
        if not backup.exists():
            shutil.copy2(vu_path, backup)
        patch_code = r'''

# [MS_PURE_PYAV_PATCH] Pure PyAV replacement for removed torchvision.io.VideoReader (torchvision>=0.28)
def decode_video_frames_torchvision(
    video_path,
    timestamps,
    tolerance_s,
    backend="pyav",
    log_loaded_timestamps=False,
):
    video_path = str(video_path)
    first_ts = float(min(timestamps))
    last_ts = float(max(timestamps))
    loaded_frames = []
    loaded_ts = []
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = float(stream.time_base)
        if first_ts > 0.0:
            seek_pts = max(0, int((first_ts - 0.05) / tb))
            container.seek(seek_pts, backward=True, any_frame=False, stream=stream)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            current_ts = float(frame.pts * stream.time_base)
            if current_ts < first_ts - max(float(tolerance_s), 0.25):
                continue
            rgb = frame.to_ndarray(format="rgb24")
            loaded_frames.append(torch.from_numpy(rgb).permute(2, 0, 1))
            loaded_ts.append(current_ts)
            if current_ts >= last_ts:
                break
    if not loaded_frames:
        raise FrameTimestampError(f"No frames decoded from {video_path} for timestamps={timestamps}")
    query_ts = torch.tensor(timestamps, dtype=torch.float64)
    loaded_ts_t = torch.tensor(loaded_ts, dtype=torch.float64)
    dist = torch.cdist(query_ts[:, None], loaded_ts_t[:, None], p=1)
    min_, argmin_ = dist.min(1)
    is_within_tol = min_ < tolerance_s
    if not is_within_tol.all():
        raise FrameTimestampError(
            f"Timestamp tolerance violated ({min_[~is_within_tol]} > {tolerance_s}): "
            f"queried={query_ts}, loaded={loaded_ts_t}, video={video_path}, backend={backend}"
        )
    closest_frames = torch.stack([loaded_frames[idx] for idx in argmin_]).type(torch.float32) / 255.0
    if len(timestamps) != len(closest_frames):
        raise FrameTimestampError(
            f"Number of retrieved frames ({len(closest_frames)}) does not match number of queried timestamps ({len(timestamps)})"
        )
    return closest_frames
'''
        vu_path.write_text(src + patch_code, encoding="utf-8")
        print(f"  [PATCH] 已为 {vu_path} 注入纯 PyAV 解码兼容补丁（替代已移除的 torchvision.io.VideoReader）")
    else:
        print(f"  [PATCH] 纯 PyAV 解码补丁已存在: {vu_path}")

print("  [OK] 环境校验通过:", torch.cuda.get_device_name(0))
PYEOF

# ---------------------------- 4. 解压并校验 v3.0 数据集 ----------------------------
echo "[Step 2/5] 解压并校验 LeRobot v3.0 数据集..."
if [[ -f "${DS_DIR}/meta/info.json" ]]; then
  echo "  [SKIP] 已存在解压后数据集: ${DS_DIR}"
else
  echo "  正在解压 ${TAR_PATH} -> ${DATASET_ROOT} ..."
  tar -xzf "${TAR_PATH}" -C "${DATASET_ROOT}"
fi

python3 - <<PYEOF
import json
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ds_dir = Path("${DS_DIR}")
info = json.loads((ds_dir / "meta" / "info.json").read_text(encoding="utf-8"))
assert info.get("codebase_version") == "v3.0", f"非 v3.0 数据集: {info.get('codebase_version')}"

ds = LeRobotDataset("${REPO_ID}", root=str(ds_dir), video_backend="pyav")
s0 = ds[0]
print(f"  [OK] v3.0 数据集校验通过: episodes={ds.num_episodes}, frames={ds.num_frames}, fps={ds.fps}")
print("  top_cam  :", tuple(s0["observation.images.top_cam"].shape))
print("  wrist_cam:", tuple(s0["observation.images.wrist_cam"].shape))
print("  state    :", tuple(s0["observation.state"].shape))
print("  action   :", tuple(s0["action"].shape))
assert ds.num_episodes == 450, f"期望 450 条 episode，实际 {ds.num_episodes}"
PYEOF

# ---------------------------- 5. 预下载底座模型（ModelScope 内网优先 + hf-mirror 兜底） ----------------------------
echo "[Step 3/5] 预拉取 lerobot/smolvla_base 与 SmolVLM2-500M（ModelScope 内网优先，hf-mirror 兜底）..."
POLICY_PATH="${WORKSPACE}/pretrained_cache/smolvla_base"
python3 - <<'PYEOF'
import json
import os
import shutil
from pathlib import Path

workspace = Path(os.environ.get("WORKSPACE", "/mnt/workspace"))
policy_local_root = workspace / "pretrained_cache" / "smolvla_base"
vlm_local_root = workspace / "pretrained_cache" / "SmolVLM2-500M-Video-Instruct"

def _is_complete_repo(local_dir: Path, min_weight_mb: int = 100) -> bool:
    if not (local_dir / "config.json").exists():
        return False
    weights = list(local_dir.glob("*.safetensors"))
    return any(w.stat().st_size >= min_weight_mb * 1024 * 1024 for w in weights)

def _dl_repo(repo_id: str, local_dir: Path) -> Path:
    if _is_complete_repo(local_dir):
        print(f"  [CACHE] 本地完整缓存已就绪: {local_dir}", flush=True)
        return local_dir
    local_dir.mkdir(parents=True, exist_ok=True)

    # 1) 优先走魔搭内网 ModelScope SDK（百兆/秒，10 秒内拉完）
    try:
        from modelscope.hub.snapshot_download import snapshot_download as ms_download
        print(f"  [MODELSCOPE] 内网高速下载 {repo_id} -> {local_dir} ...", flush=True)
        ms_download(repo_id, local_dir=str(local_dir))
        if _is_complete_repo(local_dir):
            print(f"  [OK] ModelScope 下载完成: {repo_id}", flush=True)
            return local_dir
    except Exception as exc:
        print(f"  [WARN] ModelScope 未命中或失败 ({repo_id}): {exc}", flush=True)

    # 2) 兜底走 HF_ENDPOINT (hf-mirror.com)，实时输出每个文件的下载进度
    try:
        from huggingface_hub import snapshot_download
        print(f"  [HF-MIRROR] 兜底下载 {repo_id} -> {local_dir} ...", flush=True)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            max_workers=4,
        )
        if _is_complete_repo(local_dir):
            print(f"  [OK] hf-mirror 下载完成: {repo_id}", flush=True)
            return local_dir
    except Exception as exc:
        print(f"  [WARN] hf-mirror 下载 {repo_id} 失败: {exc}", flush=True)

    raise RuntimeError(
        f"无法完整下载 {repo_id}！请检查网络，或手动下载后放置到 {local_dir} 再重新运行本脚本。"
    )

policy_dir = _dl_repo("lerobot/smolvla_base", policy_local_root)
vlm_dir = _dl_repo("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", vlm_local_root)

# 将 smolvla_base/config.json 中的 vlm_model_name 指向本地已缓存 VLM，彻底离线无卡顿
cfg_path = policy_dir / "config.json"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
if cfg.get("vlm_model_name") != str(vlm_dir):
    backup = policy_dir / "config.json.orig"
    if not backup.exists():
        shutil.copy2(cfg_path, backup)
    cfg["vlm_model_name"] = str(vlm_dir)
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
PYEOF

if [[ ! -f "${POLICY_PATH}/config.json" || ! -f "${POLICY_PATH}/model.safetensors" ]]; then
  echo "[ERROR] 底座模型不完整，缺少 config.json 或 model.safetensors: ${POLICY_PATH}"
  exit 1
fi
echo "  [OK] 本地底座模型路径: ${POLICY_PATH}"

# ---------------------------- 6. 启动 SmolVLA 微调（支持自动断点续训） ----------------------------
echo "[Step 4/5] 启动 SmolVLA 微调（BF16 AMP，支持自动断点续训）..."

python3 - <<PYEOF
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from lerobot.scripts import lerobot_train

# Ampere A10 启用 TF32 加速矩阵乘法（兼顾 BF16 AMP 速度与数值稳定性）
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

repo_id = "${REPO_ID}"
ds_dir = Path("${DS_DIR}")
run_dir = Path("${RUN_DIR}")
job_name = "${JOB_NAME}"
policy_path = "${POLICY_PATH}"
steps = int("${STEPS}")
batch_size = int("${BATCH_SIZE}")
save_freq = int("${SAVE_FREQ}")
log_freq = int("${LOG_FREQ}")
lr = float("${LR}")
num_workers = int("${NUM_WORKERS}")
seed = int("${SEED}")
prune_old_ts = "${PRUNE_OLD_TRAINING_STATES}" == "1"

rename_map = {
    "observation.images.top_cam": "observation.images.camera1",
    "observation.images.wrist_cam": "observation.images.camera2",
}

def _is_resumable_ckpt(ckpt_dir: Path) -> bool:
    return (
        (ckpt_dir / "pretrained_model" / "train_config.json").exists()
        and (ckpt_dir / "pretrained_model" / "model.safetensors").exists()
        and (ckpt_dir / "training_state" / "training_step.json").exists()
        and (ckpt_dir / "training_state" / "optimizer_state.safetensors").exists()
    )

def _find_latest_resumable(ckpt_root: Path):
    if not ckpt_root.exists():
        return None
    found = []
    for child in ckpt_root.iterdir():
        if child.is_dir() and child.name.isdigit() and _is_resumable_ckpt(child):
            found.append((int(child.name), child))
    if not found:
        return None
    found.sort(key=lambda x: x[0])
    return found[-1]

ckpt_root = run_dir / "checkpoints"
latest = _find_latest_resumable(ckpt_root)

if latest is not None and latest[0] >= steps:
    print(f"[DONE] 检测到已完成 checkpoint step={latest[0]} >= target={steps}，跳过训练。", flush=True)
    sys.exit(0)

if latest is not None:
    latest_step, ckpt_dir = latest
    cfg_file = ckpt_dir / "pretrained_model" / "train_config.json"
    cfg_obj = json.loads(cfg_file.read_text(encoding="utf-8"))
    cfg_obj["output_dir"] = str(run_dir)
    if "dataset" in cfg_obj and isinstance(cfg_obj["dataset"], dict):
        cfg_obj["dataset"]["root"] = str(ds_dir)
    cfg_file.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")

    print(f"[RESUME] 从 step {latest_step} 自动断点续训: {cfg_file}", flush=True)
    cli_args = [
        f"--config_path={cfg_file}",
        "--resume=true",
        f"--steps={steps}",
        f"--save_freq={save_freq}",
        f"--log_freq={log_freq}",
        f"--batch_size={batch_size}",
        f"--num_workers={num_workers}",
    ]
else:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    print(f"[FRESH] 从头启动 SmolVLA 微调 ({steps} steps, GPU={torch.cuda.get_device_name(0)})", flush=True)
    cli_args = [
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={ds_dir}",
        "--dataset.video_backend=pyav",
        "--dataset.image_transforms.enable=false",
        f"--policy.path={policy_path}",
        "--policy.device=cuda",
        "--policy.use_amp=true",
        "--policy.push_to_hub=false",
        "--policy.chunk_size=50",
        "--policy.n_action_steps=50",
        "--policy.num_steps=10",
        "--policy.resize_imgs_with_padding=[512,512]",
        "--policy.empty_cameras=0",
        "--policy.freeze_vision_encoder=true",
        "--policy.train_expert_only=true",
        "--policy.train_state_proj=true",
        f"--policy.optimizer_lr={lr}",
        f"--rename_map={json.dumps(rename_map)}",
        f"--batch_size={batch_size}",
        f"--steps={steps}",
        f"--save_freq={save_freq}",
        f"--log_freq={log_freq}",
        f"--num_workers={num_workers}",
        f"--seed={seed}",
        f"--output_dir={run_dir}",
        f"--job_name={job_name}",
        "--wandb.enable=false",
    ]

t_start = time.time()
saved_steps = []
orig_update_last = lerobot_train.update_last_checkpoint

def _on_checkpoint_saved(checkpoint_dir: Path) -> None:
    orig_update_last(checkpoint_dir)
    step_label = checkpoint_dir.name
    saved_steps.append(step_label)
    elapsed_min = (time.time() - t_start) / 60.0

    # 仅保留最新一份 training_state（省磁盘），所有里程碑 pretrained_model 全部保留
    if prune_old_ts and ckpt_root.exists():
        for sibling in ckpt_root.iterdir():
            if sibling.is_dir() and sibling.name.isdigit() and sibling.name != step_label:
                old_ts = sibling / "training_state"
                if old_ts.exists():
                    shutil.rmtree(old_ts)

    status = {
        "job_name": job_name,
        "dataset_name": "${DATASET_NAME}",
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "amp": "bf16",
        "freeze_vision_encoder": True,
        "train_expert_only": True,
        "lr": lr,
        "batch_size": batch_size,
        "target_steps": steps,
        "latest_checkpoint": step_label,
        "saved_checkpoints": saved_steps,
        "elapsed_min": round(elapsed_min, 2),
        "updated_unix": int(time.time()),
    }
    (run_dir / "modelscope_train_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(
        f"[CKPT] 已落盘 checkpoint {step_label} -> {checkpoint_dir} "
        f"(本次累计耗时 {elapsed_min:.1f} min)",
        flush=True,
    )

lerobot_train.update_last_checkpoint = _on_checkpoint_saved
print("Launching lerobot_train with args:", flush=True)
for a in cli_args:
    print(" ", a, flush=True)

sys.argv = ["lerobot-train", *cli_args]
try:
    lerobot_train.main()
finally:
    lerobot_train.update_last_checkpoint = orig_update_last

print(f"\n[COMPLETE] 微调完成！本次耗时 {(time.time() - t_start) / 60.0:.1f} min。", flush=True)
PYEOF

# ---------------------------- 7. 自动打包最终 pretrained_model ----------------------------
echo "[Step 5/5] 校验并打包最终 pretrained_model -> ${EXPORT_TAR} ..."
python3 - <<PYEOF
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ckpt_root = Path("${RUN_DIR}") / "checkpoints"
export_tar = Path("${EXPORT_TAR}")

ckpts = sorted(
    [
        (int(p.name), p / "pretrained_model")
        for p in ckpt_root.iterdir()
        if p.is_dir() and p.name.isdigit() and (p / "pretrained_model" / "model.safetensors").exists()
    ],
    key=lambda x: x[0],
)
assert ckpts, f"未在 {ckpt_root} 找到任何有效的 pretrained_model！"

best_step, best_pm = ckpts[-1]
print(f"  最新权重里程碑: step={best_step:06d} -> {best_pm}")

# 打包到临时目录并将 config.json 中 vlm_model_name 还原为标准 HF ID，确保拉回本地 Windows/WSL 开箱即用
with tempfile.TemporaryDirectory(prefix="smolvla_export_") as tmpdir:
    stage = Path(tmpdir) / "pretrained_model"
    shutil.copytree(best_pm, stage)
    cfg_p = stage / "config.json"
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        if str(cfg.get("vlm_model_name", "")).startswith("/"):
            cfg["vlm_model_name"] = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
            cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            print("  [PORTABLE] 已将导出版 config.json 的 vlm_model_name 归一化为 HuggingFaceTB/SmolVLM2-500M-Video-Instruct")

    for f in sorted(p for p in stage.iterdir() if p.is_file()):
        print(f"    - {f.name:65s} {f.stat().st_size / (1024 * 1024):8.2f} MB")

    subprocess.check_call(["tar", "-czf", str(export_tar), "-C", str(stage), "."])

h = hashlib.md5()
with open(export_tar, "rb") as fp:
    for chunk in iter(lambda: fp.read(4 * 1024 * 1024), b""):
        h.update(chunk)

print(f"\n[OK] 最终权重打包完成: {export_tar}")
print(f"     Size : {export_tar.stat().st_size / (1024 * 1024):.1f} MB")
print(f"     MD5  : {h.hexdigest()}")
print("     下载回 Windows 解压至 so101_vla_hil/checkpoints/so101_smolvla_450_paired_20k/ 即可跑本地闭环评测。")
PYEOF
