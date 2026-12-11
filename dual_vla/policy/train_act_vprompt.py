"""Unified training & local-smoke entrypoint for DualVLA-Edge 4-Channel Visual-Prompted ACT.

Supports:
- Local RTX 4070 100-step smoke test (`--steps 100 --batch_size 16`)
- ModelScope free AMD MI300X 192 GB (ROCm, BF16 AMP, `--batch_size 128 --steps 40000`)
- ModelScope free NVIDIA A10 24 GB (CUDA, BF16 AMP, `--batch_size 48 --steps 40000`)

Features:
- Separate AdamW learning rates: `lr` (default 1e-4) for Transformer/heads, `lr_backbone` (default 1e-5) for ResNet-18.
- Cosine LR schedule with linear warmup + gradient norm clipping.
- Automatic checkpoint resume (`--resume`) scanning latest `step_XXXXXX` under `--output_dir`.
- Optional automatic ModelScope Hub upload callback (`--ms_upload_repo`) after each checkpoint & final save.
- Built-in end-of-run inference sanity check (reload checkpoint -> static forward -> verify finite unnormalized actions).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

POLICY_DIR = pathlib.Path(__file__).resolve().parent
if str(POLICY_DIR) not in sys.path:
  sys.path.insert(0, str(POLICY_DIR))

from act_vprompt import (  # noqa: E402
    ActVPromptConfig,
    ActVPromptInferenceWrapper,
    ActVPromptPolicy,
    count_parameters,
)
from dataset_vprompt import (  # noqa: E402
    DualVlaVPromptDataset,
    unnormalize_action_6d,
)


def _find_latest_checkpoint(out_dir: pathlib.Path) -> pathlib.Path | None:
  cands = sorted(out_dir.glob("step_*"))
  valid = [c for c in cands if (c / "train_state.pt").exists()]
  return valid[-1] if valid else None


def _save_checkpoint(
    ckpt_dir: pathlib.Path,
    model: ActVPromptPolicy,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None,
    step: int,
    norm_stats: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
  ckpt_dir.mkdir(parents=True, exist_ok=True)
  torch.save(model.state_dict(), ckpt_dir / "model.pt")
  (ckpt_dir / "config.json").write_text(json.dumps(model.cfg.to_dict(), indent=2), encoding="utf-8")
  (ckpt_dir / "norm_stats.json").write_text(json.dumps(norm_stats, indent=2), encoding="utf-8")
  (ckpt_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
  torch.save(
      {
          "step": step,
          "optimizer": optimizer.state_dict(),
          "scaler": scaler.state_dict() if scaler is not None else None,
      },
      ckpt_dir / "train_state.pt",
  )


def _try_upload_modelscope(ckpt_dir: pathlib.Path, repo_id: str, step: int) -> None:
  if not repo_id:
    return
  token = os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
  if not token:
    print("[hub] MODELSCOPE_API_TOKEN not set; skipping automatic ModelScope upload.", flush=True)
    return
  try:
    from modelscope.hub.api import HubApi

    api = HubApi()
    api.login(token)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(ckpt_dir),
        path_in_repo=ckpt_dir.name,
        commit_message=f"Upload DualVLA 4-ch ACT checkpoint at step {step}",
        repo_type="model",
    )
    print(f"[hub] Uploaded {ckpt_dir.name} -> modelscope://{repo_id}/{ckpt_dir.name}", flush=True)
  except Exception as exc:
    print(f"[hub][WARN] Upload failed (training unaffected): {type(exc).__name__}: {exc}", flush=True)


def _run_inference_selfcheck(ckpt_dir: pathlib.Path, dataset: DualVlaVPromptDataset, device: torch.device) -> dict[str, Any]:
  """Reloads saved checkpoint from disk, runs static inference wrapper, verifies finite joint ranges."""
  cfg = ActVPromptConfig.from_dict(json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8")))
  cfg.pretrained_backbone = False
  norm_stats = json.loads((ckpt_dir / "norm_stats.json").read_text(encoding="utf-8"))

  pol = ActVPromptPolicy(cfg)
  pol.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True))
  pol.eval().to(device)
  wrapper = ActVPromptInferenceWrapper(pol).eval()

  sample = dataset[0]
  top_4ch = sample["top_4ch"].unsqueeze(0).to(device)
  wrist_3ch = sample["wrist_3ch"].unsqueeze(0).to(device)
  state_8d = sample["state_8d"].unsqueeze(0).to(device)
  gt_act_rad = unnormalize_action_6d(sample["actions"].numpy(), norm_stats)

  with torch.no_grad():
    t0 = time.perf_counter()
    pred_norm = wrapper(top_4ch, wrist_3ch, state_8d).squeeze(0).cpu().numpy()
    infer_ms = (time.perf_counter() - t0) * 1000.0

  pred_rad = unnormalize_action_6d(pred_norm, norm_stats)
  assert np.all(np.isfinite(pred_rad)), "Non-finite prediction detected!"
  l1_rad = float(np.mean(np.abs(pred_rad - gt_act_rad)))
  return {
      "ok": True,
      "ckpt_dir": str(ckpt_dir),
      "pred_shape": list(pred_rad.shape),
      "infer_ms": round(infer_ms, 2),
      "sample0_l1_rad": round(l1_rad, 4),
      "pred_min_rad": [round(float(v), 3) for v in pred_rad.min(axis=0)],
      "pred_max_rad": [round(float(v), 3) for v in pred_rad.max(axis=0)],
      "conv1_ch4_weight_abs_max": round(float(pol.top_backbone.conv1.weight[:, 3].abs().max().item()), 6),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description="Train DualVLA-Edge 4-Channel Visual-Prompted ACT")
  parser.add_argument("--dataset_dir", type=str, required=True)
  parser.add_argument("--extra_dataset_dir", type=str, default="")
  parser.add_argument("--extra_sample_ratio", type=float, default=0.50)
  parser.add_argument("--dagger_dataset_dir", type=str, default="")
  parser.add_argument("--dagger_sample_ratio", type=float, default=0.35)
  parser.add_argument("--contact_loss_weight", type=float, default=1.0)
  parser.add_argument("--init_from_ckpt", type=str, default="")
  parser.add_argument("--output_dir", type=str, required=True)
  parser.add_argument("--steps", type=int, default=40000)
  parser.add_argument("--batch_size", type=int, default=64)
  parser.add_argument("--num_workers", type=int, default=8)
  parser.add_argument("--lr", type=float, default=1e-4)
  parser.add_argument("--lr_backbone", type=float, default=1e-5)
  parser.add_argument("--weight_decay", type=float, default=1e-4)
  parser.add_argument("--warmup_steps", type=int, default=500)
  parser.add_argument("--grad_clip", type=float, default=10.0)
  parser.add_argument("--chunk_size", type=int, default=40)
  parser.add_argument("--img_size", type=int, default=256)
  parser.add_argument("--kl_weight", type=float, default=10.0)
  parser.add_argument("--save_freq", type=int, default=5000)
  parser.add_argument("--log_freq", type=int, default=50)
  parser.add_argument("--amp", choices=["bf16", "fp16", "off"], default="bf16")
  parser.add_argument("--resume", action="store_true")
  parser.add_argument("--no_pretrained_backbone", action="store_true")
  parser.add_argument("--ms_upload_repo", type=str, default="")
  parser.add_argument("--seed", type=int, default=42)
  args = parser.parse_args()

  torch.manual_seed(args.seed)
  np.random.seed(args.seed)

  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
  is_rocm = bool(getattr(torch.version, "hip", None))

  # Resolve AMP dtype cleanly across ROCm MI300X, CUDA A10/RTX4070, and CPU
  use_amp = device.type == "cuda" and args.amp != "off"
  amp_dtype = torch.bfloat16 if (args.amp == "bf16" and (is_rocm or torch.cuda.is_bf16_supported())) else torch.float16
  scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

  out_dir = pathlib.Path(args.output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  print("=" * 72, flush=True)
  print(f"[DualVLA-ACT] Device : {dev_name} (rocm={is_rocm}, amp={amp_dtype if use_amp else 'off'})", flush=True)
  print(f"[DualVLA-ACT] Dataset: {args.dataset_dir}", flush=True)
  print(f"[DualVLA-ACT] Output : {out_dir}", flush=True)
  print(f"[DualVLA-ACT] Plan   : steps={args.steps}, bs={args.batch_size}, lr={args.lr}/{args.lr_backbone}, chunk={args.chunk_size}", flush=True)
  print("=" * 72, flush=True)

  init_norm_stats: dict[str, Any] | None = None
  if args.init_from_ckpt:
    ns_p = pathlib.Path(args.init_from_ckpt) / "norm_stats.json"
    if ns_p.exists():
      init_norm_stats = json.loads(ns_p.read_text(encoding="utf-8"))
      print(f"[init] Locked norm_stats from {ns_p}", flush=True)

  dataset = DualVlaVPromptDataset(
      args.dataset_dir,
      chunk_size=args.chunk_size,
      img_size=args.img_size,
      augment=True,
      contact_loss_weight=args.contact_loss_weight,
      override_norm_stats=init_norm_stats,
  )
  print(
      f"[dataset] Base: {len(dataset)} frames across {len(dataset.ep_spans)} episodes "
      f"(fps={dataset.fps}, img={args.img_size}, chunk={args.chunk_size}, contact_w={args.contact_loss_weight})",
      flush=True,
  )

  ds_parts: list[tuple[str, DualVlaVPromptDataset, float]] = [("base", dataset, 1.0)]
  if args.extra_dataset_dir:
    extra_ds = DualVlaVPromptDataset(
        args.extra_dataset_dir,
        chunk_size=args.chunk_size,
        img_size=args.img_size,
        augment=True,
        contact_loss_weight=args.contact_loss_weight,
        override_norm_stats=dataset.norm_stats,
    )
    ds_parts.append(("extra", extra_ds, float(args.extra_sample_ratio)))
  if args.dagger_dataset_dir:
    dagger_ds = DualVlaVPromptDataset(
        args.dagger_dataset_dir,
        chunk_size=args.chunk_size,
        img_size=args.img_size,
        augment=True,
        contact_loss_weight=args.contact_loss_weight,
        override_norm_stats=dataset.norm_stats,
    )
    ds_parts.append(("dagger", dagger_ds, float(args.dagger_sample_ratio)))

  if len(ds_parts) > 1:
    other_sum = sum(r for _, _, r in ds_parts[1:])
    base_ratio = max(0.10, 1.0 - other_sum)
    ratios = [base_ratio] + [r for _, _, r in ds_parts[1:]]
    r_tot = sum(ratios)
    ratios = [r / r_tot for r in ratios]
    weight_chunks = []
    tot_samples = 0
    for (name, sub_ds, _), r_norm in zip(ds_parts, ratios):
      n_sub = len(sub_ds)
      tot_samples += n_sub
      weight_chunks.append(torch.full((n_sub,), r_norm / float(n_sub), dtype=torch.double))
      print(f"[dataset] Mix '{name}': {n_sub} frames ({len(sub_ds.ep_spans)} eps) -> target ratio={r_norm:.2f}", flush=True)
    sample_weights = torch.cat(weight_chunks)
    train_ds: Any = ConcatDataset([d for _, d, _ in ds_parts])
    sampler = WeightedRandomSampler(sample_weights, num_samples=tot_samples, replacement=True)
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        multiprocessing_context=("spawn" if args.num_workers > 0 else None),
        timeout=(90 if args.num_workers > 0 else 0),
    )
  else:
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(dataset) >= args.batch_size),
        persistent_workers=(args.num_workers > 0),
        multiprocessing_context=("spawn" if args.num_workers > 0 else None),
        timeout=(90 if args.num_workers > 0 else 0),
    )

  cfg = ActVPromptConfig(
      img_size=args.img_size,
      chunk_size=args.chunk_size,
      kl_weight=args.kl_weight,
      pretrained_backbone=(not args.no_pretrained_backbone and not bool(args.init_from_ckpt)),
  )
  model = ActVPromptPolicy(cfg).to(device)
  p_info = count_parameters(model)
  if args.init_from_ckpt:
    ckpt_pt = pathlib.Path(args.init_from_ckpt) / "model.pt"
    model.load_state_dict(torch.load(ckpt_pt, map_location=device, weights_only=True), strict=True)
    ch4_max = float(model.top_backbone.conv1.weight[:, 3].abs().max().item())
    print(
        f"[init] Warm-started weights from {ckpt_pt} | params={p_info['total_m']}M | ch4 abs max={ch4_max:.6f}",
        flush=True,
    )
  else:
    ch4_init_max = float(model.top_backbone.conv1.weight[:, 3].abs().max().item())
    print(
        f"[model] Params: total={p_info['total_m']}M, infer_only={p_info['inference_only_m']}M | "
        f"top_conv1 ch4 init max={ch4_init_max:.6f} (must be 0.0)",
        flush=True,
    )
    assert ch4_init_max == 0.0, f"Channel 4 conv1 weight not zero-initialized: {ch4_init_max}"

  # Split backbone vs non-backbone parameter groups (ACT best practice)
  backbone_params = [
      p for n, p in model.named_parameters()
      if p.requires_grad and ("top_backbone" in n or "wrist_backbone" in n)
  ]
  other_params = [
      p for n, p in model.named_parameters()
      if p.requires_grad and not ("top_backbone" in n or "wrist_backbone" in n)
  ]
  optimizer = torch.optim.AdamW(
      [
          {"params": other_params, "lr": args.lr},
          {"params": backbone_params, "lr": args.lr_backbone},
      ],
      weight_decay=args.weight_decay,
  )

  def _lr_scale(step_i: int) -> float:
    if step_i < args.warmup_steps:
      return float(step_i + 1) / float(max(args.warmup_steps, 1))
    progress = float(step_i - args.warmup_steps) / float(max(args.steps - args.warmup_steps, 1))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

  start_step = 0
  if args.resume:
    latest = _find_latest_checkpoint(out_dir)
    if latest is not None:
      print(f"[resume] Restoring from {latest}", flush=True)
      model.load_state_dict(torch.load(latest / "model.pt", map_location=device, weights_only=True))
      ts = torch.load(latest / "train_state.pt", map_location=device, weights_only=False)
      start_step = int(ts["step"])
      optimizer.load_state_dict(ts["optimizer"])
      if ts.get("scaler") is not None and scaler.is_enabled():
        scaler.load_state_dict(ts["scaler"])
      print(f"[resume] Resumed at step {start_step}/{args.steps}", flush=True)

  model.train()
  data_iter = iter(loader)
  t_train0 = time.perf_counter()
  t_log0 = t_train0
  loss_acc, l1_acc, kl_acc, gnorm_acc, n_acc = 0.0, 0.0, 0.0, 0.0, 0
  nan_count = 0
  history: list[dict[str, Any]] = []

  for step in range(start_step + 1, args.steps + 1):
    try:
      batch = next(data_iter)
    except StopIteration:
      data_iter = iter(loader)
      batch = next(data_iter)

    # Update cosine LR per step
    scale = _lr_scale(step - 1)
    optimizer.param_groups[0]["lr"] = args.lr * scale
    optimizer.param_groups[1]["lr"] = args.lr_backbone * scale

    top_4ch = batch["top_4ch"].to(device, non_blocking=True)
    wrist_3ch = batch["wrist_3ch"].to(device, non_blocking=True)
    state_8d = batch["state_8d"].to(device, non_blocking=True)
    actions = batch["actions"].to(device, non_blocking=True)
    action_is_pad = batch["action_is_pad"].to(device, non_blocking=True)
    action_weights = batch["action_weights"].to(device, non_blocking=True) if "action_weights" in batch else None

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
      out = model(
          top_4ch, wrist_3ch, state_8d,
          actions=actions, action_is_pad=action_is_pad, action_weights=action_weights,
      )
      loss = out["loss"]

    if not torch.isfinite(loss):
      nan_count += 1
      print(f"[WARN] Non-finite loss at step {step}; skipping step.", flush=True)
      continue

    if scaler.is_enabled():
      scaler.scale(loss).backward()
      scaler.unscale_(optimizer)
      gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
      scaler.step(optimizer)
      scaler.update()
    else:
      loss.backward()
      gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
      optimizer.step()

    loss_acc += float(loss.item())
    l1_acc += float(out["l1_loss"].item())
    kl_acc += float(out["kl_loss"].item())
    gnorm_acc += gnorm
    n_acc += 1

    if step % args.log_freq == 0 or step == 1 or step == args.steps:
      now = time.perf_counter()
      dt = max(now - t_log0, 1e-6)
      sps = n_acc / dt
      eta_m = (args.steps - step) / max(sps, 1e-6) / 60.0
      row = {
          "step": step,
          "loss": round(loss_acc / n_acc, 5),
          "l1_loss": round(l1_acc / n_acc, 5),
          "kl_loss": round(kl_acc / n_acc, 5),
          "grad_norm": round(gnorm_acc / n_acc, 3),
          "lr": round(optimizer.param_groups[0]["lr"], 7),
          "step_per_s": round(sps, 2),
      }
      history.append(row)
      print(
          f"[step {step:6d}/{args.steps}] loss={row['loss']:.4f} (l1={row['l1_loss']:.4f}, kl={row['kl_loss']:.4f}) "
          f"gnorm={row['grad_norm']:.2f} lr={row['lr']:.2e} | {sps:.2f} step/s | eta={eta_m:.1f}m",
          flush=True,
      )
      loss_acc = l1_acc = kl_acc = gnorm_acc = 0.0
      n_acc = 0
      t_log0 = now

    if step % args.save_freq == 0 or step == args.steps:
      ckpt_dir = out_dir / f"step_{step:06d}"
      _save_checkpoint(
          ckpt_dir, model, optimizer, scaler if scaler.is_enabled() else None,
          step, dataset.norm_stats,
          {"step": step, "nan_count": nan_count, "recent": history[-1] if history else {}},
      )
      print(f"[ckpt] Saved {ckpt_dir}", flush=True)
      _try_upload_modelscope(ckpt_dir, args.ms_upload_repo, step)

  # Save final exportable checkpoint mirror under `final/`
  final_dir = out_dir / "final"
  _save_checkpoint(
      final_dir, model, optimizer, scaler if scaler.is_enabled() else None,
      args.steps, dataset.norm_stats,
      {"step": args.steps, "nan_count": nan_count, "elapsed_min": round((time.perf_counter() - t_train0) / 60.0, 2)},
  )
  _try_upload_modelscope(final_dir, args.ms_upload_repo, args.steps)

  # Run automatic reload & inference self-check
  dataset_eval = DualVlaVPromptDataset(
      args.dataset_dir, chunk_size=args.chunk_size, img_size=args.img_size, augment=False
  )
  selfcheck = _run_inference_selfcheck(final_dir, dataset_eval, device)
  summary = {
      "device": dev_name,
      "rocm": is_rocm,
      "params": p_info,
      "steps": args.steps,
      "batch_size": args.batch_size,
      "nan_count": nan_count,
      "elapsed_s": round(time.perf_counter() - t_train0, 2),
      "first_log": history[0] if history else {},
      "last_log": history[-1] if history else {},
      "inference_selfcheck": selfcheck,
  }
  (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
  print("\n=== TRAINING & INFERENCE SELF-CHECK SUMMARY ===", flush=True)
  print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
  main()
