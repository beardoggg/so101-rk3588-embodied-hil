"""Early ONNX static export + PyTorch parity verification for 4-Channel ACT (pre-training safety check)."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

DUAL_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(DUAL_DIR / "policy"))

from act_vprompt import ActVPromptConfig, ActVPromptInferenceWrapper, ActVPromptPolicy  # noqa: E402

CKPT = DUAL_DIR / "audit_out" / "m2_smoke_100steps" / "final"
OUT_ONNX = DUAL_DIR / "audit_out" / "m2_smoke_100steps" / "act_vprompt_smoke.onnx"


def main() -> None:
  cfg = ActVPromptConfig.from_dict(json.loads((CKPT / "config.json").read_text(encoding="utf-8")))
  cfg.pretrained_backbone = False
  pol = ActVPromptPolicy(cfg)
  pol.load_state_dict(torch.load(CKPT / "model.pt", map_location="cpu", weights_only=True))
  pol.eval()
  wrap = ActVPromptInferenceWrapper(pol).eval()

  rng = np.random.default_rng(0)
  top = torch.from_numpy(rng.normal(0, 1, (1, 4, cfg.img_size, cfg.img_size)).astype(np.float32))
  wrist = torch.from_numpy(rng.normal(0, 1, (1, 3, cfg.img_size, cfg.img_size)).astype(np.float32))
  state = torch.from_numpy(rng.normal(0, 1, (1, 8)).astype(np.float32))

  with torch.no_grad():
    pt_out = wrap(top, wrist, state).numpy()

  torch.onnx.export(
      wrap,
      (top, wrist, state),
      str(OUT_ONNX),
      opset_version=14,
      input_names=["top_4ch", "wrist_3ch", "state_8d"],
      output_names=["actions"],
      do_constant_folding=True,
  )
  om = onnx.load(str(OUT_ONNX))
  onnx.checker.check_model(om)
  ops = sorted({n.op_type for n in om.graph.node})

  sess = ort.InferenceSession(str(OUT_ONNX), providers=["CPUExecutionProvider"])
  ort_out = sess.run(
      None,
      {"top_4ch": top.numpy(), "wrist_3ch": wrist.numpy(), "state_8d": state.numpy()},
  )[0]
  max_err = float(np.max(np.abs(pt_out - ort_out)))

  rep = {
      "ok": max_err < 1e-4,
      "onnx_path": str(OUT_ONNX),
      "size_mb": round(OUT_ONNX.stat().st_size / 1048576.0, 2),
      "pt_vs_onnx_max_abs_err": max_err,
      "unique_ops": ops,
  }
  print(json.dumps(rep, indent=2))


if __name__ == "__main__":
  main()
