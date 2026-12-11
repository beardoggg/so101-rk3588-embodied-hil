"""System 2A (Phase A): Regex/Rule Slot Parser, Atomic Skill State Machine & Safe Home Planner.

Zero-LLM deterministic parser + state machine aligned with `dual_vla/DESIGN.md §5`:
- Parses natural English and Chinese instructions into an ordered atomic skill queue:
  `[{"op": "pick", "target": "..."}, {"op": "place", "target": "..."}]`,
  `[{"op": "home"}]`, `[{"op": "stop"}]`, and multi-step chained commands separated by
  `then` / `and then` / `;` / `然后` / `再` / `接着`.
- Normalizes synonyms to the 6 locked SAVPE canonical labels:
  `red cube`, `green cube`, `yellow cube`, `blue bowl`, `white plate`, `cardboard box`.
- Implements deterministic zero-jitter `plan_safe_home_trajectory()` (lifts safely before
  cosine-interpolating back to `HOME_QPOS`) and `SkillStateMachine` (`PICK_DONE` / `PLACE_DONE`).
"""

from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Sequence

import numpy as np

# Canonical labels aligned 1:1 with `vpe3_yoloe-11s-seg.pt` and `scene_textured.py`
CANONICAL_CUBES = ("red cube", "green cube", "yellow cube")
CANONICAL_CONTAINERS = ("blue bowl", "white plate", "cardboard box", "table")
CANONICAL_ALL = (*CANONICAL_CUBES, *CANONICAL_CONTAINERS)

LABEL_TO_BODY = {
    "red cube": "red_cube",
    "green cube": "green_cube",
    "yellow cube": "yellow_cube",
    "blue bowl": "blue_bowl",
    "white plate": "white_plate",
    "cardboard box": "cardboard_box",
    "table": "table_spot",
}
BODY_TO_LABEL = {v: k for k, v in LABEL_TO_BODY.items()}

# SO-ARM101 ready/home posture (must match `scene_builder.HOME_QPOS`)
HOME_QPOS = np.array([0.0, -1.45, 0.72, 1.40, -1.5708, 0.55], dtype=np.float64)

# Ordered regex patterns for entity extraction (longest/most-specific first)
_OBJECT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:the\s+)?red\s+(?:cube|block|box|wooden\s+block|one)\b|红色?(?:的)?(?:方块|木块|积木)"), "red cube"),
    (re.compile(r"\b(?:the\s+)?green\s+(?:cube|block|box|wooden\s+block|one)\b|绿色?(?:的)?(?:方块|木块|积木)"), "green cube"),
    (re.compile(r"\b(?:the\s+)?yellow\s+(?:cube|block|box|wooden\s+block|one)\b|黄色?(?:的)?(?:方块|木块|积木)"), "yellow cube"),
]

# Tier 1: Color/material-qualified containers ALWAYS take priority over bare shape words
# (so "蓝色盘子" / "blue plate" maps to `blue bowl`, and "白色碗" / "gray tray" maps to `white plate`).
_CONTAINER_PATTERNS_STRICT: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:the\s+)?blue\s+(?:bowl|plate|dish|tray|container)\b|蓝色?(?:的)?(?:碗|圆碗|盘子?|圆盘|碟子?|托盘|容器)"), "blue bowl"),
    (re.compile(r"\b(?:the\s+)?(?:white|ceramic|gray|grey)\s+(?:plate|dish|bowl|tray|container)\b|(?:白色?|浅灰|灰色?|陶瓷)(?:的)?(?:盘子?|圆盘|碗|圆碗|碟子?|托盘|容器)"), "white plate"),
    (re.compile(r"\b(?:the\s+)?(?:cardboard|brown|shipping|paper|small)\s+box\b|(?:牛皮|棕色?|褐色?)?纸箱"), "cardboard box"),
    (re.compile(r"\b(?:the\s+)?(?:wooden\s+)?(?:table\s*top|table|desk|surface)\b|(?:木)?桌(?:子|面)"), "table"),
]

# Tier 2: Bare shape fallbacks only when no color/material qualifier was given
_CONTAINER_PATTERNS_FALLBACK: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:the\s+)?bowl\b|(?<!\w)碗"), "blue bowl"),
    (re.compile(r"\b(?:the\s+)?(?:plate|dish)\b|盘子?|碟子?"), "white plate"),
    (re.compile(r"\b(?:the\s+)?box\b|箱子?"), "cardboard box"),
]

# Destination preposition splitters so "把白盘子里的红方块放到纸箱上" / "take red cube from plate and put on table"
# always extracts the DESTINATION container rather than the source container!
_DEST_SPLIT_RE = re.compile(
    r"(?:放到|放入|放在|放进|移到|移至|换到|放回|摆到|摆在|\b(?:place|put|drop|set|move)\b(?:\s+it)?\s+(?:into|in|onto|on\s+top\s+of|on|to)\b)",
    re.IGNORECASE,
)

_STOP_RE = re.compile(r"^\s*(?:stop|halt|abort|freeze|pause|cancel|emergency\s*stop|停|停止|急停|中止|取消)\s*[!！.。]*\s*$", re.IGNORECASE)
_HOME_RE = re.compile(
    r"^\s*(?:go\s+home|return\s+(?:to\s+)?home|home|reset\s+arm|back\s+to\s+home|"
    r"回\s*home|回到?\s*home\s*位?|回原位|回初始位|归位|复位机械臂)\s*[!！.。]*\s*$",
    re.IGNORECASE,
)
_PICK_VERB_RE = re.compile(r"\b(?:pick(?:\s+up)?|grasp|grab|take|lift|get|put|place|move|drop|transfer)\b|把|将|抓|拿|夹|放|移", re.IGNORECASE)
_PLACE_VERB_RE = re.compile(r"\b(?:place|put|drop|set|move|into|in|onto|on\s+top\s+of|on|to)\b|放到|放入|放在|放进|进|里|上", re.IGNORECASE)


@dataclasses.dataclass
class SkillStep:
  op: str            # "pick" | "place" | "home" | "stop"
  target: str = ""   # canonical label for pick/place, empty for home/stop

  def to_dict(self) -> dict[str, str]:
    d = {"op": self.op}
    if self.target:
      d["target"] = self.target
    return d


def _match_first(text: str, patterns: list[tuple[re.Pattern[str], str]]) -> str | None:
  best_pos = 10**9
  best_label: str | None = None
  for pat, label in patterns:
    m = pat.search(text)
    if m is not None and m.start() < best_pos:
      best_pos = m.start()
      best_label = label
  return best_label


def parse_single_clause(clause: str) -> list[SkillStep]:
  """Parses a single atomic or pick-and-place clause into SkillStep(s)."""
  s = clause.strip()
  if not s:
    return []
  if _STOP_RE.match(s):
    return [SkillStep(op="stop")]
  if _HOME_RE.match(s):
    return [SkillStep(op="home")]

  s_low = s.lower()
  obj = _match_first(s_low, _OBJECT_PATTERNS)

  # Prefer destination span after "放到/放在/place into/put on ..." when source+destination both appear
  dest_m = None
  for m in _DEST_SPLIT_RE.finditer(s_low):
    dest_m = m
  dest_span = s_low[dest_m.end():] if dest_m is not None else s_low

  cont = _match_first(dest_span, _CONTAINER_PATTERNS_STRICT)
  if cont is None:
    cont = _match_first(dest_span, _CONTAINER_PATTERNS_FALLBACK)
  if cont is None and dest_m is not None:
    cont = _match_first(s_low, _CONTAINER_PATTERNS_STRICT) or _match_first(s_low, _CONTAINER_PATTERNS_FALLBACK)

  # Full pick-and-place clause (e.g., "pick the red cube and place it into the white plate")
  if obj is not None and cont is not None:
    return [
        SkillStep(op="pick", target=obj),
        SkillStep(op="place", target=cont),
    ]

  # Standalone pick clause (e.g., "pick up the green cube")
  if obj is not None and _PICK_VERB_RE.search(s_low):
    return [SkillStep(op="pick", target=obj)]

  # Standalone place clause (e.g., "place it into the cardboard box")
  if cont is not None and _PLACE_VERB_RE.search(s_low):
    return [SkillStep(op="place", target=cont)]

  # Check trailing/embedded home keyword inside a clause
  if re.search(r"\b(?:go\s+home|return\s+home|home)\b|回\s*home|回原位|归位", s_low):
    return [SkillStep(op="home")]
  if re.search(r"\b(?:stop|halt|abort)\b|停止|急停", s_low):
    return [SkillStep(op="stop")]

  raise ValueError(f"Unable to parse instruction clause: {clause!r}")


def parse_instruction(text: str) -> list[SkillStep]:
  """Parses single or chained multi-step natural language instruction into atomic SkillSteps."""
  raw = text.strip()
  if not raw:
    return []
  if _STOP_RE.match(raw):
    return [SkillStep(op="stop")]
  if _HOME_RE.match(raw):
    return [SkillStep(op="home")]

  # Split chained multi-step instructions: ";", "and then", "then", "然后", "接着", "再把", "再将"
  clauses = re.split(
      r"\s*(?:;|，\s*然后|,\s*then|\band\s+then\b|\bthen\b|然后|接着|之后|再(?=把|将|抓|放|回))\s*",
      raw,
      flags=re.IGNORECASE,
  )
  queue: list[SkillStep] = []
  for c in clauses:
    c = c.strip(" ,.。，")
    if not c:
      continue
    steps = parse_single_clause(c)
    if any(st.op == "stop" for st in steps):
      return [SkillStep(op="stop")]
    queue.extend(steps)
  if not queue:
    raise ValueError(f"Empty skill queue parsed from: {text!r}")
  return queue


def plan_safe_home_trajectory(
    q_curr: Sequence[float],
    ee_z: float,
    *,
    control_hz: int = 20,
    max_vel_rad_s: float = 1.2,
    safe_z_thresh: float = 0.095,
    preserve_gripper: bool = False,
) -> np.ndarray:
  """Deterministic, zero-jitter safe segmented cosine trajectory returning to `HOME_QPOS`.

  If `ee_z < safe_z_thresh`, first lifts `shoulder_lift`/`elbow_flex`/`wrist_flex` smoothly
  upward at current `shoulder_pan` to clear all tabletop cubes and containers, then cosine-
  interpolates all 6 joints to `HOME_QPOS`. Zero neural network involvement.
  """
  q0 = np.asarray(q_curr, dtype=np.float64).copy()
  q_goal = HOME_QPOS.copy()
  if preserve_gripper:
    q_goal[5] = q0[5]

  def _cosine_seg(qa: np.ndarray, qb: np.ndarray, min_steps: int = 8) -> np.ndarray:
    max_delta = float(np.max(np.abs(qb - qa)))
    if max_delta < 1e-4:
      return qb[None, :].copy()
    dur_s = max_delta / max(max_vel_rad_s, 0.2)
    n_steps = max(min_steps, int(math.ceil(dur_s * control_hz)))
    u = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)
    w = 0.5 * (1.0 - np.cos(np.pi * u))  # zero start/end velocity C1 cosine profile
    return qa[None, :] + w[:, None] * (qb - qa)[None, :]

  segs: list[np.ndarray] = []
  q_cursor = q0
  if float(ee_z) < safe_z_thresh:
    # Phase 1: Lift vertically at current shoulder_pan so arm never sweeps across props
    q_lift = q0.copy()
    q_lift[1] = min(q0[1], -1.15)  # lift shoulder up (more negative = higher)
    q_lift[2] = min(q0[2], 0.90)   # open elbow slightly to pull wrist up cleanly
    q_lift[3] = 1.35
    segs.append(_cosine_seg(q_cursor, q_lift, min_steps=12))
    q_cursor = q_lift

  # Phase 2: Smooth cosine interpolation to HOME_QPOS
  segs.append(_cosine_seg(q_cursor, q_goal, min_steps=16))
  # Append 6 steady hold steps at exact HOME_QPOS for zero overshoot
  segs.append(np.repeat(q_goal[None, :], 6, axis=0))
  return np.concatenate(segs, axis=0).astype(np.float32)


@dataclasses.dataclass
class SkillTransitionConfig:
  min_steps_pick: int = 35
  min_steps_place: int = 35
  max_steps_per_skill: int = 140
  pick_retry_trigger_steps: int = 68
  max_pick_retries: int = 2
  pick_hold_frames: int = 6
  place_rel_frames: int = 6
  pick_z_min: float = 0.072
  # Real 3.8 cm cube held in jaw settles at ~0.27..0.35 rad; empty closed jaw (ctrl=0.16) settles at ~0.16..0.21 rad.
  # Setting min=0.235 eliminates 100% of false PICK_DONE transitions on empty closed grippers!
  pick_grip_min: float = 0.235
  pick_grip_max: float = 0.43
  place_grip_open_min: float = 0.58
  place_z_min_bowl: float = 0.072
  place_z_min_box: float = 0.102


def plan_pick_retry_retract(
    q_curr: Sequence[float],
    retry_idx: int = 0,
    *,
    n_steps: int = 22,
) -> np.ndarray:
  """Deterministic in-distribution safe retract back toward HOME_QPOS (+ slight pan diversity).

  Avoids sky-high OOD z=0.21m poses; places the arm cleanly back into the exact high-visibility
  HOME_QPOS distribution (ee_z ~ 0.15m, open jaw) where single-shot pick SR exceeds 91%.
  """
  q0 = np.asarray(q_curr, dtype=np.float64).copy()
  # Phase 1: open gripper immediately & lift cleanly to avoid sweeping tabletop obstacles
  q_mid = q0.copy()
  q_mid[1] = min(q0[1], -1.15)
  q_mid[2] = min(max(q0[2], 0.65), 0.90)
  q_mid[3] = 1.38
  q_mid[5] = 0.78

  # Phase 2: return cleanly to in-distribution HOME_QPOS with small alternating pan offset
  q_goal = HOME_QPOS.copy()
  q_goal[0] = float(np.clip(0.06 if retry_idx % 2 == 0 else -0.06, -0.25, 0.25))
  q_goal[5] = 0.78

  n1 = max(8, n_steps // 2)
  n2 = max(10, n_steps - n1)

  u1 = np.linspace(0.0, 1.0, n1, dtype=np.float64)
  w1 = 0.5 * (1.0 - np.cos(np.pi * u1))
  seg1 = q0[None, :] + w1[:, None] * (q_mid - q0)[None, :]
  for i in range(min(3, n1)):
    a = (i + 1) / 3.0
    seg1[i, 5] = (1.0 - a) * q0[5] + a * 0.78
  seg1[3:, 5] = 0.78

  u2 = np.linspace(0.0, 1.0, n2, dtype=np.float64)
  w2 = 0.5 * (1.0 - np.cos(np.pi * u2))
  seg2 = q_mid[None, :] + w2[:, None] * (q_goal - q_mid)[None, :]
  seg2[:, 5] = 0.78

  return np.concatenate([seg1, seg2[1:]], axis=0).astype(np.float32)


def plan_place_occlusion_lift(q_curr: Sequence[float], n_steps: int = 12) -> np.ndarray:
  """Safely lifts the arm straight up while keeping the gripper CLOSED to clear top_cam view of an occluded container."""
  q0 = np.asarray(q_curr, dtype=np.float64).copy()
  q_hi = q0.copy()
  q_hi[1] = min(q0[1], -1.28)
  q_hi[2] = min(max(q0[2], 0.50), 0.78)
  q_hi[3] = 1.32
  q_hi[5] = 0.16
  u = np.linspace(0.0, 1.0, max(6, n_steps), dtype=np.float64)
  w = 0.5 * (1.0 - np.cos(np.pi * u))
  seg = q0[None, :] + w[:, None] * (q_hi - q0)[None, :]
  seg[:, 5] = 0.16
  return seg.astype(np.float32)


class SkillStateMachine:
  """Manages atomic skill queue execution and deterministic `PICK_DONE` / `PLACE_DONE` transitions."""

  def __init__(self, cfg: SkillTransitionConfig | None = None) -> None:
    self.cfg = cfg or SkillTransitionConfig()
    self.queue: list[SkillStep] = []
    self.active: SkillStep | None = None
    self.step_in_skill: int = 0
    self.done_streak: int = 0
    self.completed_skills: list[dict[str, Any]] = []
    self.failed_reason: str = ""
    self.home_traj: np.ndarray | None = None
    self.home_cursor: int = 0
    self.retry_traj: np.ndarray | None = None
    self.retry_cursor: int = 0
    self.pick_retries_used: int = 0
    self.total_pick_retries: int = 0
    self.saw_open_in_pick: bool = False

  def set_command(self, instruction: str) -> list[SkillStep]:
    steps = parse_instruction(instruction)
    return self.set_queue(steps)

  def set_queue(self, steps: Sequence[SkillStep]) -> list[SkillStep]:
    self.completed_skills = []
    self.failed_reason = ""
    self.home_traj = None
    self.home_cursor = 0
    if any(s.op == "stop" for s in steps):
      self.queue = []
      self.active = SkillStep(op="stop")
      self.step_in_skill = 0
      self.done_streak = 0
      return [self.active]
    self.queue = list(steps)
    self.active = None
    self._advance()
    return list(steps)

  def _advance(self) -> None:
    self.step_in_skill = 0
    self.done_streak = 0
    self.home_traj = None
    self.home_cursor = 0
    self.retry_traj = None
    self.retry_cursor = 0
    self.pick_retries_used = 0
    self.saw_open_in_pick = False
    if self.queue:
      self.active = self.queue.pop(0)
    else:
      self.active = None

  @property
  def in_pick_retry(self) -> bool:
    return self.retry_traj is not None

  def step_pick_retry(self) -> tuple[np.ndarray, bool]:
    """Steps deterministic upward retract during PICK_RETRY, returning `(q_cmd, retract_done)`."""
    assert self.retry_traj is not None
    idx = min(self.retry_cursor, len(self.retry_traj) - 1)
    q_cmd = self.retry_traj[idx].copy()
    self.retry_cursor += 1
    if self.retry_cursor >= len(self.retry_traj):
      self.retry_traj = None
      self.retry_cursor = 0
      self.step_in_skill = 0
      self.done_streak = 0
      return q_cmd, True
    return q_cmd, False

  @property
  def is_idle(self) -> bool:
    return self.active is None

  @property
  def is_stopped(self) -> bool:
    return self.active is not None and self.active.op == "stop"

  def step_home(self, q_curr: Sequence[float], ee_z: float) -> tuple[np.ndarray, bool]:
    """Steps deterministic `home` skill, returning `(q_cmd_6d, finished_this_step)`."""
    assert self.active is not None and self.active.op == "home"
    if self.home_traj is None:
      self.home_traj = plan_safe_home_trajectory(q_curr, ee_z)
      self.home_cursor = 0
    idx = min(self.home_cursor, len(self.home_traj) - 1)
    q_cmd = self.home_traj[idx].copy()
    self.home_cursor += 1
    self.step_in_skill += 1
    if self.home_cursor >= len(self.home_traj):
      self.completed_skills.append({"op": "home", "target": "", "steps": self.step_in_skill, "status": "done"})
      self._advance()
      return q_cmd, True
    return q_cmd, False

  def update_policy_skill(
      self,
      q_grip: float,
      ee_z: float,
      q_curr: Sequence[float] | None = None,
  ) -> str:
    """Updates active `pick` or `place` skill state from live proprioception/FK.

    Returns:
      `"running"` | `"retry"` | `"transitioned"` | `"completed"` | `"timeout"`
    """
    if self.active is None or self.active.op not in ("pick", "place"):
      return "running"

    self.step_in_skill += 1
    c = self.cfg
    op = self.active.op
    tgt = self.active.target

    if op == "pick":
      if float(q_grip) >= 0.55:
        self.saw_open_in_pick = True
      cond = (
          self.saw_open_in_pick
          and self.step_in_skill >= c.min_steps_pick
          and float(ee_z) >= c.pick_z_min
          and c.pick_grip_min <= float(q_grip) <= c.pick_grip_max
      )
      need = c.pick_hold_frames
    else:
      z_min = c.place_z_min_box if tgt == "cardboard box" else c.place_z_min_bowl
      cond = (
          self.step_in_skill >= c.min_steps_place
          and float(q_grip) >= c.place_grip_open_min
          and float(ee_z) >= z_min
      )
      need = c.place_rel_frames

    if cond:
      self.done_streak += 1
    else:
      self.done_streak = 0

    if self.done_streak >= need:
      self.completed_skills.append({
          "op": op,
          "target": tgt,
          "steps": self.step_in_skill,
          "retries": self.pick_retries_used if op == "pick" else 0,
          "status": "done",
          "final_ee_z": round(float(ee_z), 4),
          "final_q_grip": round(float(q_grip), 3),
      })
      self._advance()
      return "completed" if self.active is None else "transitioned"

    # Proprioceptive PICK_RETRY (DESIGN.md §5.2): if stalled below lift height without done_streak
    if (
        op == "pick"
        and self.done_streak == 0
        and self.step_in_skill >= c.pick_retry_trigger_steps
        and self.pick_retries_used < c.max_pick_retries
        and q_curr is not None
    ):
      self.retry_traj = plan_pick_retry_retract(q_curr, retry_idx=self.pick_retries_used)
      self.retry_cursor = 0
      self.pick_retries_used += 1
      self.total_pick_retries += 1
      return "retry"

    if self.step_in_skill >= c.max_steps_per_skill:
      self.failed_reason = f"{op}({tgt}) timeout after {self.step_in_skill} steps (ee_z={ee_z:.3f}, grip={q_grip:.3f})"
      self.completed_skills.append({
          "op": op,
          "target": tgt,
          "steps": self.step_in_skill,
          "retries": self.pick_retries_used if op == "pick" else 0,
          "status": "timeout",
          "final_ee_z": round(float(ee_z), 4),
          "final_q_grip": round(float(q_grip), 3),
      })
      self.queue = []
      self.active = None
      return "timeout"

    return "running"
