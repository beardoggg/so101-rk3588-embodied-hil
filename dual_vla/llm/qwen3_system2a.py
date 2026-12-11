"""System 2A (Phase B): Qwen3-0.6B CPU Slow Brain Client with GBNF Grammar & Spatial Context.

Connects to RK3588 `llama-server` (strictly pinned to 4x Cortex-A76 CPU cores via `taskset -c 4-7`,
`n_ctx=512`, thinking hard-disabled via `/no_think` + prefilled `<think>\\n\\n</think>\\n`,
and GBNF grammar guaranteeing 100% schema-valid skill-queue JSON).

Supports:
  - Colloquial / paraphrased Chinese & English instructions
  - Multi-step chained commands (including trailing "回家 / go home" and "停 / stop")
  - Spatial-relation reasoning grounded on YOLOE `[id, label, cx, cy]` detections
    (e.g., "把离纸箱最近的方块放进蓝碗", "把最左边的方块放到白盘里")
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import time
import urllib.error
import urllib.request
from typing import Any, Sequence

from dual_vla.system2.intent_parser import (
    CANONICAL_CONTAINERS,
    CANONICAL_CUBES,
    SkillStep,
)

GBNF_PATH = pathlib.Path(__file__).resolve().parent / "skill_queue.gbnf"
SKILL_QUEUE_GBNF = GBNF_PATH.read_text(encoding="utf-8")

# Ultra-compact bilingual prompt (~260 tokens, KV-cached via cache_prompt=True) leaving >140 output tokens in n_ctx=512.
SYSTEM_PROMPT = """/no_think
Map tabletop robot commands to JSON {"steps":[...]}.
Cubes: red cube, green cube, yellow cube.
Dest: blue bowl(蓝碗/蓝盘/蓝色盘子), white plate(白盘/白色盘子/灰盘/瓷盘), cardboard box(纸箱), table(桌面).
Ops: pick(cube)+place(dest); home(ONLY if 回家/回原位/go home); stop(停/急停).
Ignore source in "from X to Y"/"把X里的A放Y". Output ALL steps in order. Use Spatial if given.

Ex1: 回家 -> {"steps":[{"op":"home"}]}
Ex2: 急停 -> {"steps":[{"op":"stop"}]}
Ex3: Spatial: 离纸箱最近=green cube | 把离纸箱最近的方块放桌面 -> {"steps":[{"op":"pick","target":"green cube"},{"op":"place","target":"table"}]}
Ex4: 先红块放蓝碗再黄块放白盘 -> {"steps":[{"op":"pick","target":"red cube"},{"op":"place","target":"blue bowl"},{"op":"pick","target":"yellow cube"},{"op":"place","target":"white plate"}]}"""


def _extract_spatial_facts(instruction: str, cubes: list[tuple[str, float, float]], conts: list[tuple[str, float, float]]) -> list[str]:
  """Computes concise geometric relations from YOLOE `[id, label, cx, cy]` detections.

  To keep tiny 0.6B attention sharp inside `n_ctx=512`, only emits spatial facts when the
  instruction mentions a spatial relation, and prioritizes the queried relation(s).
  """
  if not cubes:
    return []
  low = instruction.lower()
  has_spatial = any(
      kw in low for kw in (
          "最近", "最远", "最左", "最右", "最上", "最下", "左边", "右边", "旁边", "附近",
          "near", "closest", "far", "left", "right", "top", "bottom",
      )
  )
  if not has_spatial:
    return []

  by_x = sorted(cubes, key=lambda t: t[1])
  by_y = sorted(cubes, key=lambda t: t[2])
  facts: list[str] = []

  want_left = any(k in low for k in ("左", "left"))
  want_right = any(k in low for k in ("右", "right"))
  want_top = any(k in low for k in ("上", "top"))
  want_bot = any(k in low for k in ("下", "bottom"))
  want_near = any(k in low for k in ("近", "旁", "附", "near", "closest"))
  want_far = any(k in low for k in ("远", "far"))

  if want_left:
    facts.append(f"最左/leftmost={by_x[0][0]}")
  if want_right:
    facts.append(f"最右/rightmost={by_x[-1][0]}")
  if want_top:
    facts.append(f"最上/topmost={by_y[0][0]}")
  if want_bot:
    facts.append(f"最下/bottommost={by_y[-1][0]}")

  cont_kw = {
      "cardboard box": ("纸箱", "箱", "box"),
      "white plate": ("白盘", "盘", "plate", "dish"),
      "blue bowl": ("蓝碗", "碗", "bowl"),
  }
  cont_cn = {"cardboard box": "纸箱", "white plate": "白盘", "blue bowl": "蓝碗"}
  # When both a reference container ("nearest to white plate") and destination ("on cardboard box")
  # appear, pick the container mentioned closest to the spatial cue (near/far/最近/最远).
  cue_positions = [
      low.find(k) for k in ("最近", "最远", "旁边", "附近", "near", "closest", "far") if low.find(k) >= 0
  ]
  if (want_near or want_far) and cue_positions:
    cue_pos = min(cue_positions)
    scored_conts = []
    for clbl, ccx, ccy in conts:
      hits = [low.find(k) for k in cont_kw.get(clbl, (clbl,)) if low.find(k) >= 0]
      if hits:
        dist_char = min(abs(h - cue_pos) for h in hits)
        scored_conts.append((dist_char, clbl, ccx, ccy))
    scored_conts.sort(key=lambda t: t[0])
    for _, clbl, ccx, ccy in scored_conts[:1]:
      ranked = sorted(cubes, key=lambda t: math.hypot(t[1] - ccx, t[2] - ccy))
      cn = cont_cn.get(clbl, clbl)
      if want_near:
        facts.append(f"离{cn}最近/nearest_{clbl}={ranked[0][0]}")
      if want_far:
        facts.append(f"离{cn}最远/farthest_{clbl}={ranked[-1][0]}")

  # Fallback: if generic spatial cue matched none of the specific filters, emit all basic relations
  if not facts:
    facts.append(f"最左={by_x[0][0]}")
    facts.append(f"最右={by_x[-1][0]}")
    for clbl, ccx, ccy in conts:
      ranked = sorted(cubes, key=lambda t: math.hypot(t[1] - ccx, t[2] - ccy))
      facts.append(f"离{cont_cn.get(clbl, clbl)}最近={ranked[0][0]}")
  return facts


def summarize_spatial_context(instruction: str, detections: Sequence[dict[str, Any]] | None) -> str:
  """Formats YOLOE `[id, label, cx, cy]` detections + targeted spatial summary for n_ctx=512."""
  if not detections:
    return "Det: []"

  items = []
  cubes = []
  conts = []
  for idx, d in enumerate(detections):
    oid = d.get("id", idx)
    lbl = str(d.get("label", "")).strip()
    cx = float(d.get("cx", 0.0))
    cy = float(d.get("cy", 0.0))
    items.append(f"[{oid},{lbl},{cx:.0f},{cy:.0f}]")
    if lbl in CANONICAL_CUBES:
      cubes.append((lbl, cx, cy))
    elif lbl in CANONICAL_CONTAINERS and lbl != "table":
      conts.append((lbl, cx, cy))

  lines = ["Det: " + " ".join(items)]
  facts = _extract_spatial_facts(instruction, cubes, conts)
  if facts:
    lines.append("Spatial: " + "; ".join(facts))
  return "\n".join(lines)


# Color-first container alias normalization (aligned 1:1 with `intent_parser.py` Tier-1 strict rules):
# Prevents 0.6B pretraining bias ("盘子 -> plate", "碗 -> bowl") from overriding explicit user color qualifiers
# like "蓝盘子里" / "蓝色盘子" / "blue plate" -> `blue bowl` or "白碗" / "灰托盘" / "white bowl" -> `white plate`.
_COLOR_CONTAINER_ALIASES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"蓝色?(?:的)?(?:圆?盘子?|碟子?|托盘|容器)"), "蓝碗"),
    (re.compile(r"(?:白色?|浅灰|灰色?|陶瓷)(?:的)?(?:圆?碗|托盘|容器)"), "白盘"),
    (re.compile(r"\bblue\s+(?:plate|dish|tray|container)\b", re.IGNORECASE), "blue bowl"),
    (re.compile(r"\b(?:white|ceramic|gray|grey)\s+(?:bowl|tray|container)\b", re.IGNORECASE), "white plate"),
)


def _normalize_color_container_aliases(text: str) -> str:
  out = text
  for pat, repl in _COLOR_CONTAINER_ALIASES:
    out = pat.sub(repl, out)
  return out


def build_qwen3_prompt(instruction: str, detections: Sequence[dict[str, Any]] | None = None) -> str:
  """Builds raw Qwen3 ChatML prompt with hard-closed empty `<think>\\n\\n</think>` prefix."""
  norm_inst = _normalize_color_container_aliases(instruction.strip())
  scene_txt = summarize_spatial_context(norm_inst, detections)
  user_msg = f"{scene_txt}\nCmd: {norm_inst}"
  return (
      f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
      f"<|im_start|>user\n{user_msg}<|im_end|>\n"
      f"<|im_start|>assistant\n<think>\n\n</think>\n"
  )


class Qwen3System2AClient:
  """HTTP client for RK3588 CPU-pinned `llama-server` running Qwen3-0.6B Q4_K_M + GBNF."""

  def __init__(
      self,
      host: str = "192.168.66.2",
      port: int = 8081,
      timeout_s: float = 15.0,
      n_predict: int = 128,
  ) -> None:
    self.base_url = f"http://{host}:{port}"
    self.timeout_s = timeout_s
    self.n_predict = n_predict
    # Always bypass Windows system proxy for direct LAN Ethernet (192.168.66.2)
    self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

  def health(self) -> dict[str, Any]:
    req = urllib.request.Request(f"{self.base_url}/health", method="GET")
    with self._opener.open(req, timeout=3.0) as resp:
      return json.loads(resp.read().decode("utf-8"))

  def parse(
      self,
      instruction: str,
      detections: Sequence[dict[str, Any]] | None = None,
  ) -> tuple[list[SkillStep], dict[str, Any]]:
    """Calls RK3588 `llama-server /completion` with GBNF constraint and returns `(steps, meta)`."""
    prompt = build_qwen3_prompt(instruction, detections)
    payload = {
        "prompt": prompt,
        "grammar": SKILL_QUEUE_GBNF,
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": self.n_predict,
        "cache_prompt": True,
        "stop": ["<|im_end|>", "\n"],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{self.base_url}/completion",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with self._opener.open(req, timeout=self.timeout_s) as resp:
      raw_resp = json.loads(resp.read().decode("utf-8"))
    rtt_ms = (time.perf_counter() - t0) * 1000.0

    content = str(raw_resp.get("content", "")).strip()
    parsed = json.loads(content)
    steps: list[SkillStep] = []
    for item in parsed.get("steps", []):
      op = str(item["op"])
      tgt = str(item.get("target", ""))
      steps.append(SkillStep(op=op, target=tgt))

    timings = raw_resp.get("timings", {}) or {}
    meta = {
        "raw_json": content,
        "rtt_ms": round(rtt_ms, 2),
        "prompt_n": int(timings.get("prompt_n", raw_resp.get("tokens_evaluated", 0)) or 0),
        "cache_n": int(timings.get("cache_n", raw_resp.get("tokens_cached", 0)) or 0),
        "predicted_n": int(timings.get("predicted_n", raw_resp.get("tokens_predicted", 0)) or 0),
        "prompt_ms": round(float(timings.get("prompt_ms", 0.0) or 0.0), 2),
        "predicted_ms": round(float(timings.get("predicted_ms", 0.0) or 0.0), 2),
        "predicted_per_second": round(float(timings.get("predicted_per_second", 0.0) or 0.0), 2),
    }
    return steps, meta
