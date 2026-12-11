"""Shared message definitions between sim_plugin.py and viewer_plugin.py."""

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class SceneConfig(messages.Snapshot):
  """UI -> sim: randomize seed and select active language instruction."""

  seed: int = 0
  task_index: int = 0


@dataclasses.dataclass(frozen=True)
class ResetHomeEvent(messages.Event):
  """UI -> sim: return SO-101 to ready pose and re-randomize cubes."""


@dataclasses.dataclass(frozen=True)
class BakeEvent(messages.Event):
  """UI -> sim: write current MjSpec to scene.xml in workspace."""


@dataclasses.dataclass(frozen=True)
class SceneTelemetry(messages.Snapshot):
  """sim -> UI: latest-wins readout of robot state, cube poses, and task status."""

  seed: int = 0
  task_index: int = 0
  sim_time: float = 0.0
  qpos: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  red_xy: tuple[float, float] = (0.0, 0.0)
  green_xy: tuple[float, float] = (0.0, 0.0)
  yellow_xy: tuple[float, float] = (0.0, 0.0)
  task_success: bool = False
