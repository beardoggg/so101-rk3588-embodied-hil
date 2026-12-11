"""Modal A100-40GB / L40S fine-tuning script for SmolVLA (450M) on SO-ARM101.

Supports both Phase 2 v1 (150 eps, frozen VLM+Vision) and v2 (600 eps, full unfreeze:
`freeze_vision_encoder=False`, `train_expert_only=False`, `lr=5e-5`, with automatic
SigLIP vision_model gradient checkpointing so `batch_size=32` fits cleanly in A100-40GB).

Strictly aligned with Phase 1 dataset & RK3588 pure-NPU export:
  - Package:    lerobot==0.4.4, transformers==4.57.6, torch==2.6.0+cu124, pyav video backend
  - Base model: lerobot/smolvla_base (450M total)
  - Cameras:    dual 512x512 RGB (observation.images.top_cam -> camera1, wrist_cam -> camera2, empty_cameras=0)
  - Horizon:    chunk_size=50, n_action_steps=50, num_steps=10 (20 Hz -> 2.5 s per chunk)
  - State/Act:  6-DoF MEAN_STD normalization from dataset stats (observation.state, action)
  - Persistence: modal.Volume ("so101-smolvla-vol") with guaranteed volume.commit() on every checkpoint,
                 automatic resume from the latest numeric checkpoint, and 5-hour container timeout guard.

Recommended true fire-and-forget launch (never cancels when local CLI exits):
  1. Upload 600-ep dataset & convert v2.1 -> v3.0 on CPU:
       .venv\\Scripts\\python.exe -u -m modal run train_smolvla_modal.py --action upload --dataset-name so101_multi_object_600 --dataset-dir datasets/so101_multi_object_600
  2. Deploy persistent app & spawn A100-40GB full-unfreeze training:
       .venv\\Scripts\\python.exe -u -m modal deploy train_smolvla_modal.py
       .venv\\Scripts\\python.exe train_smolvla_modal.py --gpu a100 --dataset-name so101_multi_object_600 --job-name so101_smolvla_600_full --steps 20000 --batch-size 32 --save-freq 2500 --lr 5e-5
"""

from __future__ import annotations

import json
import pathlib
import shutil
import sys
import time

import modal

APP_NAME = "so101-smolvla-finetune"
VOLUME_NAME = "so101-smolvla-vol"
VOL_MOUNT = "/vol"

V30_ROOT_DIR = f"{VOL_MOUNT}/datasets"
RUNS_DIR = f"{VOL_MOUNT}/runs"
HF_CACHE_DIR = f"{VOL_MOUNT}/hf_cache"

# Hard safety cap: 5 hours max per container invocation (~$11.25 on A100-40GB, ~$10.50 on L40S)
TRAIN_TIMEOUT_S = 5 * 3600

RENAME_MAP = {
    "observation.images.top_cam": "observation.images.camera1",
    "observation.images.wrist_cam": "observation.images.camera2",
}

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.6.0+cu124",
        "torchvision==0.21.0+cu124",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "lerobot[smolvla]==0.4.4",
        "transformers==4.57.6",
        "av==15.1.0",
        "num2words==0.5.14",
        "accelerate>=1.10.0",
        "safetensors>=0.8.0",
        "hf_transfer>=0.1.8",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)


def _dataset_paths(dataset_name: str) -> tuple[str, str, str, str]:
  """Returns (repo_id, v21_remote_rel, v21_container_dir, v30_dataset_dir)."""
  repo_id = f"local/{dataset_name}"
  v21_rel = f"datasets/{dataset_name}_v21"
  v21_dir = f"{VOL_MOUNT}/{v21_rel}"
  v30_dir = f"{V30_ROOT_DIR}/{repo_id}"
  return repo_id, v21_rel, v21_dir, v30_dir


def _ensure_v30_dataset_in_container(dataset_name: str) -> tuple[str, pathlib.Path]:
  """Converts uploaded v2.1 dataset to LeRobot v3.0 once and commits it to Volume."""
  repo_id, _, v21_container_dir, v30_dataset_dir = _dataset_paths(dataset_name)
  ds_dir = pathlib.Path(v30_dataset_dir)
  info_path = ds_dir / "meta" / "info.json"
  if info_path.exists():
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("codebase_version") == "v3.0":
      print(
          f"[dataset] v3.0 ready at {ds_dir} "
          f"(episodes={info.get('total_episodes')}, frames={info.get('total_frames')})"
      )
      return repo_id, ds_dir

  v21_src = pathlib.Path(v21_container_dir)
  if not (v21_src / "meta" / "info.json").exists():
    raise FileNotFoundError(
        f"Uploaded v2.1 dataset not found at {v21_src}. "
        f"Run `modal run train_smolvla_modal.py --action upload --dataset-name {dataset_name}` first."
    )

  # Convert on fast local container SSD (/tmp) instead of FUSE-to-FUSE copy of 1,800 tiny files!
  tmp_root = pathlib.Path("/tmp/v30_work")
  if tmp_root.exists():
    shutil.rmtree(tmp_root)
  tmp_ds_dir = tmp_root / repo_id
  tmp_ds_dir.parent.mkdir(parents=True, exist_ok=True)
  print(f"[dataset] Copying v2.1 {v21_src} -> local SSD {tmp_ds_dir} for fast v3.0 conversion...")
  t0 = time.time()
  shutil.copytree(v21_src, tmp_ds_dir)
  print(f"[dataset] Copied to local SSD in {time.time() - t0:.1f}s. Running convert_dataset...")

  from lerobot.datasets.lerobot_dataset import LeRobotDataset
  from lerobot.datasets.v30.convert_dataset_v21_to_v30 import convert_dataset

  convert_dataset(repo_id, root=str(tmp_root), push_to_hub=False)
  old_backup = tmp_ds_dir.parent / f"{tmp_ds_dir.name}_old"
  if old_backup.exists():
    shutil.rmtree(old_backup)

  # Persist consolidated v3.0 folder (only ~10 files!) to Volume
  if ds_dir.exists():
    shutil.rmtree(ds_dir)
  ds_dir.parent.mkdir(parents=True, exist_ok=True)
  shutil.copytree(tmp_ds_dir, ds_dir)
  shutil.rmtree(tmp_root)

  # Verify v3.0 dataset loads cleanly with pyav
  ds = LeRobotDataset(repo_id, root=str(ds_dir), video_backend="pyav")
  sample = ds[0]
  print(
      f"[dataset] Converted & verified v3.0 in {time.time() - t0:.1f}s: "
      f"episodes={ds.num_episodes}, frames={ds.num_frames}, keys={sorted(sample.keys())}"
  )
  vol.commit()
  print("[modal] Committed v3.0 dataset to Volume.")
  return repo_id, ds_dir


def _find_latest_checkpoint(run_dir: pathlib.Path) -> tuple[int, pathlib.Path] | None:
  """Finds the highest-step numeric checkpoint directory containing train_config.json."""
  ckpt_root = run_dir / "checkpoints"
  if not ckpt_root.exists():
    return None
  candidates: list[tuple[int, pathlib.Path]] = []
  for child in ckpt_root.iterdir():
    if child.is_dir() and child.name.isdigit():
      cfg_file = child / "pretrained_model" / "train_config.json"
      if cfg_file.exists():
        candidates.append((int(child.name), cfg_file))
  if not candidates:
    return None
  candidates.sort(key=lambda x: x[0])
  return candidates[-1]


def _run_smolvla_train(
    *,
    dataset_name: str,
    job_name: str,
    steps: int,
    batch_size: int,
    save_freq: int,
    log_freq: int,
    num_workers: int,
    lr: float,
    seed: int,
    resume: bool,
    enable_aug: bool,
    freeze_vision_encoder: bool,
    train_expert_only: bool,
    gpu_label: str,
) -> dict:
  """Core SmolVLA training routine with per-checkpoint Volume commit and auto-resume."""
  import torch
  from lerobot.scripts import lerobot_train

  vol.reload()
  repo_id, ds_dir = _ensure_v30_dataset_in_container(dataset_name)

  # Enable TF32 for fast Ampere/Ada matmuls while keeping BF16/FP32 accuracy
  torch.backends.cuda.matmul.allow_tf32 = True
  torch.backends.cudnn.allow_tf32 = True
  gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
  print(
      f"[modal] Device: {gpu_name} (requested={gpu_label}), CUDA={torch.version.cuda}, "
      f"freeze_vision={freeze_vision_encoder}, train_expert_only={train_expert_only}, lr={lr}"
  )

  run_dir = pathlib.Path(RUNS_DIR) / job_name
  run_dir.parent.mkdir(parents=True, exist_ok=True)

  latest = _find_latest_checkpoint(run_dir) if resume else None
  if latest is not None:
    latest_step, cfg_file = latest
    if latest_step >= steps:
      print(
          f"[modal] Run '{job_name}' already reached step {latest_step} >= target {steps}. "
          f"Skipping training to avoid extra GPU cost."
      )
      return {"status": "already_complete", "job_name": job_name, "latest_step": latest_step}
    print(f"[modal] Auto-resuming '{job_name}' from step {latest_step}: {cfg_file}")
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
    if run_dir.exists() and not resume:
      raise FileExistsError(
          f"Run directory {run_dir} already exists and resume=False. "
          f"Pass --resume (default) or choose a new --job-name."
      )
    if run_dir.exists() and resume:
      print(f"[modal] Cleaning partial run dir with no checkpoints: {run_dir}")
      shutil.rmtree(run_dir)

    cli_args = [
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={ds_dir}",
        "--dataset.video_backend=pyav",
        f"--dataset.image_transforms.enable={'true' if enable_aug else 'false'}",
        "--policy.path=lerobot/smolvla_base",
        "--policy.device=cuda",
        "--policy.use_amp=true",
        "--policy.push_to_hub=false",
        "--policy.chunk_size=50",
        "--policy.n_action_steps=50",
        "--policy.num_steps=10",
        "--policy.resize_imgs_with_padding=[512,512]",
        "--policy.empty_cameras=0",
        f"--policy.freeze_vision_encoder={'true' if freeze_vision_encoder else 'false'}",
        f"--policy.train_expert_only={'true' if train_expert_only else 'false'}",
        "--policy.train_state_proj=true",
        f"--policy.optimizer_lr={lr}",
        f"--rename_map={json.dumps(RENAME_MAP)}",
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

  # Hook make_policy to enable SigLIP gradient checkpointing when vision encoder is unfrozen
  # (keeps 512x512 dual-cam batch_size=32 comfortably inside A100-40GB VRAM!)
  orig_make_policy = lerobot_train.make_policy

  def _make_policy_with_gc(*args, **kwargs):
    pol = orig_make_policy(*args, **kwargs)
    if not freeze_vision_encoder:
      try:
        vm = pol.model.vlm_with_expert.get_vlm_model().vision_model
        vm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        print("[modal] Enabled SigLIP vision_model gradient checkpointing (use_reentrant=False)")
      except Exception as exc:
        print(f"[modal][WARN] Could not enable vision gradient checkpointing: {exc}")
    return pol

  # Hook lerobot_train.update_last_checkpoint so EVERY saved checkpoint is committed immediately!
  t_start = time.time()
  committed_steps: list[str] = []
  orig_update_last = lerobot_train.update_last_checkpoint

  def _update_and_commit(checkpoint_dir: pathlib.Path) -> None:
    orig_update_last(checkpoint_dir)
    elapsed_min = (time.time() - t_start) / 60.0
    step_label = checkpoint_dir.name
    committed_steps.append(step_label)
    meta = {
        "job_name": job_name,
        "dataset_name": dataset_name,
        "gpu": gpu_name,
        "freeze_vision_encoder": freeze_vision_encoder,
        "train_expert_only": train_expert_only,
        "lr": lr,
        "latest_checkpoint": step_label,
        "committed_checkpoints": committed_steps,
        "target_steps": steps,
        "batch_size": batch_size,
        "elapsed_min": round(elapsed_min, 2),
        "updated_unix": int(time.time()),
    }
    (run_dir / "modal_train_status.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    t_c = time.time()
    vol.commit()
    print(
        f"[modal] Committed checkpoint {step_label} to Volume '{VOLUME_NAME}' "
        f"in {time.time() - t_c:.1f}s (total elapsed {elapsed_min:.1f} min)"
    )

  lerobot_train.make_policy = _make_policy_with_gc
  lerobot_train.update_last_checkpoint = _update_and_commit

  print("[modal] Launching lerobot_train with args:")
  for a in cli_args:
    print(f"  {a}")

  sys.argv = ["lerobot-train", *cli_args]
  try:
    lerobot_train.main()
  finally:
    lerobot_train.make_policy = orig_make_policy
    lerobot_train.update_last_checkpoint = orig_update_last
    print("[modal] Final volume.commit() before container exit...")
    vol.commit()

  wall_s = time.time() - t_start
  final_ckpt = _find_latest_checkpoint(run_dir)
  summary = {
      "status": "completed",
      "job_name": job_name,
      "dataset_name": dataset_name,
      "gpu": gpu_name,
      "wall_min": round(wall_s / 60.0, 2),
      "committed_checkpoints": committed_steps,
      "latest_step": final_ckpt[0] if final_ckpt else 0,
      "download_path": (
          f"/runs/{job_name}/checkpoints/{final_ckpt[0]:06d}/pretrained_model"
          if final_ckpt
          else f"/runs/{job_name}/checkpoints"
      ),
  }
  print("\n=== MODAL SMOLVLA TRAINING COMPLETE ===")
  print(json.dumps(summary, indent=2))
  return summary


@app.function(
    image=image,
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={VOL_MOUNT: vol},
)
def prepare_dataset_v30(dataset_name: str = "so101_multi_object_600") -> str:
  """CPU-only job: converts uploaded v2.1 dataset to LeRobot v3.0 on the Volume."""
  vol.reload()
  _, ds_dir = _ensure_v30_dataset_in_container(dataset_name)
  return str(ds_dir)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8.0,
    memory=32768,
    timeout=TRAIN_TIMEOUT_S,
    volumes={VOL_MOUNT: vol},
)
def train_a100(
    dataset_name: str = "so101_multi_object_600",
    job_name: str = "so101_smolvla_600_full",
    steps: int = 20000,
    batch_size: int = 32,
    save_freq: int = 2500,
    log_freq: int = 100,
    num_workers: int = 6,
    lr: float = 5e-5,
    seed: int = 1000,
    resume: bool = True,
    enable_aug: bool = False,
    freeze_vision_encoder: bool = False,
    train_expert_only: bool = False,
) -> dict:
  return _run_smolvla_train(
      dataset_name=dataset_name,
      job_name=job_name,
      steps=steps,
      batch_size=batch_size,
      save_freq=save_freq,
      log_freq=log_freq,
      num_workers=num_workers,
      lr=lr,
      seed=seed,
      resume=resume,
      enable_aug=enable_aug,
      freeze_vision_encoder=freeze_vision_encoder,
      train_expert_only=train_expert_only,
      gpu_label="A100-40GB",
  )


@app.function(
    image=image,
    gpu="L40S",
    cpu=8.0,
    memory=32768,
    timeout=TRAIN_TIMEOUT_S,
    volumes={VOL_MOUNT: vol},
)
def train_l40s(
    dataset_name: str = "so101_multi_object_600",
    job_name: str = "so101_smolvla_600_full",
    steps: int = 20000,
    batch_size: int = 32,
    save_freq: int = 2500,
    log_freq: int = 100,
    num_workers: int = 6,
    lr: float = 5e-5,
    seed: int = 1000,
    resume: bool = True,
    enable_aug: bool = False,
    freeze_vision_encoder: bool = False,
    train_expert_only: bool = False,
) -> dict:
  return _run_smolvla_train(
      dataset_name=dataset_name,
      job_name=job_name,
      steps=steps,
      batch_size=batch_size,
      save_freq=save_freq,
      log_freq=log_freq,
      num_workers=num_workers,
      lr=lr,
      seed=seed,
      resume=resume,
      enable_aug=enable_aug,
      freeze_vision_encoder=freeze_vision_encoder,
      train_expert_only=train_expert_only,
      gpu_label="L40S",
  )


@app.function(
    image=image,
    cpu=2.0,
    memory=4096,
    timeout=300,
    volumes={VOL_MOUNT: vol},
)
def list_status(
    dataset_name: str = "so101_multi_object_600",
    job_name: str = "so101_smolvla_600_full",
) -> dict:
  """Inspects dataset & saved checkpoints on the Modal Volume."""
  vol.reload()
  _, _, _, v30_dir = _dataset_paths(dataset_name)
  out: dict = {
      "volume": VOLUME_NAME,
      "dataset_name": dataset_name,
      "job_name": job_name,
      "v30_ready": False,
      "checkpoints": [],
  }
  v30_info = pathlib.Path(v30_dir) / "meta" / "info.json"
  if v30_info.exists():
    info = json.loads(v30_info.read_text(encoding="utf-8"))
    out["v30_ready"] = info.get("codebase_version") == "v3.0"
    out["dataset_episodes"] = info.get("total_episodes")
    out["dataset_frames"] = info.get("total_frames")

  run_dir = pathlib.Path(RUNS_DIR) / job_name
  status_file = run_dir / "modal_train_status.json"
  if status_file.exists():
    out["last_status"] = json.loads(status_file.read_text(encoding="utf-8"))

  ckpt_root = run_dir / "checkpoints"
  if ckpt_root.exists():
    for d in sorted(ckpt_root.iterdir()):
      if d.is_dir() and d.name.isdigit():
        pm = d / "pretrained_model"
        size_mb = sum(f.stat().st_size for f in pm.rglob("*") if f.is_file()) / (1024 * 1024) if pm.exists() else 0.0
        out["checkpoints"].append(
            {
                "step": int(d.name),
                "volume_path": f"/runs/{job_name}/checkpoints/{d.name}/pretrained_model",
                "size_mb": round(size_mb, 1),
            }
        )
  print(json.dumps(out, indent=2))
  return out


@app.local_entrypoint()
def main(
    action: str = "train",
    gpu: str = "a100",
    dataset_name: str = "so101_multi_object_600",
    dataset_dir: str = "datasets/so101_multi_object_600",
    job_name: str = "so101_smolvla_600_full",
    steps: int = 20000,
    batch_size: int = 32,
    save_freq: int = 2500,
    log_freq: int = 100,
    num_workers: int = 6,
    lr: float = 5e-5,
    seed: int = 1000,
    resume: bool = True,
    enable_aug: bool = False,
    freeze_vision_encoder: bool = False,
    train_expert_only: bool = False,
) -> None:
  """Unified local CLI entrypoint (upload / prepare / train / status)."""
  action = action.lower().strip()
  _, v21_rel, _, _ = _dataset_paths(dataset_name)
  if action == "upload":
    local_ds = pathlib.Path(dataset_dir).resolve()
    if not (local_ds / "meta" / "info.json").exists():
      raise FileNotFoundError(f"Local dataset not found at {local_ds}")
    print(f"[local] Uploading {local_ds} -> modal://{VOLUME_NAME}/{v21_rel} ...")
    t0 = time.time()
    with vol.batch_upload(force=True) as batch:
      batch.put_directory(str(local_ds), f"/{v21_rel}")
    print(f"[local] Upload complete in {time.time() - t0:.1f}s. Running CPU v2.1 -> v3.0 conversion...")
    res = prepare_dataset_v30.remote(dataset_name=dataset_name)
    print(f"[local] Dataset ready on Modal Volume: {res}")
    return

  if action == "prepare":
    res = prepare_dataset_v30.remote(dataset_name=dataset_name)
    print(f"[local] Dataset ready on Modal Volume: {res}")
    return

  if action == "status":
    list_status.remote(dataset_name=dataset_name, job_name=job_name)
    return

  if action == "train":
    gpu_key = gpu.lower().strip()
    if gpu_key in ("a100", "a100-40gb"):
      fn = train_a100
    elif gpu_key == "l40s":
      fn = train_l40s
    else:
      raise ValueError(f"Unsupported --gpu={gpu!r}. Choose 'a100' or 'l40s'.")
    summary = fn.remote(
        dataset_name=dataset_name,
        job_name=job_name,
        steps=steps,
        batch_size=batch_size,
        save_freq=save_freq,
        log_freq=log_freq,
        num_workers=num_workers,
        lr=lr,
        seed=seed,
        resume=resume,
        enable_aug=enable_aug,
        freeze_vision_encoder=freeze_vision_encoder,
        train_expert_only=train_expert_only,
    )
    print("[local] Training finished:", json.dumps(summary, indent=2))
    return

  raise ValueError(f"Unknown --action={action!r}. Expected one of: upload, prepare, train, status.")


if __name__ == "__main__":
  # True fire-and-forget trigger against deployed app (never cancels on local CLI exit!):
  #   1) .venv\Scripts\python.exe -u -m modal deploy train_smolvla_modal.py
  #   2) .venv\Scripts\python.exe train_smolvla_modal.py --gpu a100 --dataset-name so101_multi_object_600 --job-name so101_smolvla_600_full --steps 20000 --batch-size 32 --save-freq 2500 --lr 5e-5
  import argparse

  p = argparse.ArgumentParser(description="Spawn truly detached SmolVLA training on deployed Modal app")
  p.add_argument("--gpu", choices=["a100", "l40s"], default="a100")
  p.add_argument("--dataset-name", type=str, default="so101_multi_object_600")
  p.add_argument("--job-name", type=str, default="so101_smolvla_600_full")
  p.add_argument("--steps", type=int, default=20000)
  p.add_argument("--batch-size", type=int, default=32)
  p.add_argument("--save-freq", type=int, default=2500)
  p.add_argument("--log-freq", type=int, default=100)
  p.add_argument("--num-workers", type=int, default=6)
  p.add_argument("--lr", type=float, default=5e-5)
  p.add_argument("--seed", type=int, default=1000)
  p.add_argument("--no-resume", action="store_true")
  p.add_argument("--enable-aug", action="store_true")
  p.add_argument("--freeze-vision-encoder", action="store_true")
  p.add_argument("--train-expert-only", action="store_true")
  a = p.parse_args()

  fn_name = "train_a100" if a.gpu == "a100" else "train_l40s"
  fn = modal.Function.from_name(APP_NAME, fn_name)
  call = fn.spawn(
      dataset_name=a.dataset_name,
      job_name=a.job_name,
      steps=a.steps,
      batch_size=a.batch_size,
      save_freq=a.save_freq,
      log_freq=a.log_freq,
      num_workers=a.num_workers,
      lr=a.lr,
      seed=a.seed,
      resume=not a.no_resume,
      enable_aug=a.enable_aug,
      freeze_vision_encoder=a.freeze_vision_encoder,
      train_expert_only=a.train_expert_only,
  )
  print(f"[spawn] Launched deployed Modal job: app={APP_NAME} fn={fn_name} call_id={call.object_id}")
  print(
      f"[spawn] dataset={a.dataset_name} job={a.job_name} steps={a.steps} bs={a.batch_size} "
      f"lr={a.lr} freeze_vision={a.freeze_vision_encoder} train_expert_only={a.train_expert_only}"
  )
  print(f"[spawn] Dashboard: https://modal.com/apps/uuuxvvvywwwz/main/deployed/{APP_NAME}")
  print("[spawn] Local process exiting cleanly; cloud container will run independently until completion.")
