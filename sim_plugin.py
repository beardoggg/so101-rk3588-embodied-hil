"""Simulation-side MuJoCo Studio plugin for the SO-ARM101 multi-object scene."""

import os

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import scene_builder

SCENE_XML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "scene.xml"
)


class SimPlugin(plugin.SimPlugin):
  """Builds the SO-ARM101 multi-object tabletop scene and streams telemetry."""

  seed: int = 0
  task_index: int = 0
  spec: mujoco.MjSpec | None = None
  reset_requested: bool = False

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    self.spec = scene_builder.build_scene_spec(seed=self.seed)
    self.handle.set_model(
        self.spec,
        watch=scene_builder.watched_asset_paths(),
    )
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    model, data = event.model, event.data
    if self.reset_requested or float(data.time) == 0.0:
      self.reset_requested = False
      mujoco.mj_resetDataKeyframe(model, data, 0)
      mujoco.mj_forward(model, data)

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.handle.reload()

  @messages.handler
  def on_scene_config(self, snapshot: user_messages.SceneConfig) -> None:
    seed_changed = snapshot.seed != self.seed
    self.seed = snapshot.seed
    self.task_index = snapshot.task_index
    if seed_changed:
      self.reset_requested = True
      self.handle.reload()

  @messages.handler
  def on_reset_home(self, event: user_messages.ResetHomeEvent) -> None:
    del event
    self.reset_requested = True
    self.handle.reload()

  @messages.handler
  def on_bake(self, event: user_messages.BakeEvent) -> None:
    del event
    if self.spec is None:
      return
    with open(SCENE_XML, "w", encoding="utf-8") as f:
      f.write(self.spec.to_xml())
    self.handle.dispatch(messages.LoadModelEvent(path=SCENE_XML))

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    model, data = event.model, event.data
    qpos = tuple(
        float(data.qpos[model.joint(j).qposadr[0]])
        for j in scene_builder.ALL_JOINT_NAMES
    )
    red_p = data.body("red_cube").xpos
    green_p = data.body("green_cube").xpos
    yellow_p = data.body("yellow_cube").xpos
    task_text = scene_builder.TASKS[self.task_index % len(scene_builder.TASKS)]
    success = scene_builder.check_task_success(model, data, task_text)

    self.handle.send_to_viewer(
        user_messages.SceneTelemetry(
            seed=self.seed,
            task_index=self.task_index,
            sim_time=float(data.time),
            qpos=qpos,
            red_xy=(float(red_p[0]), float(red_p[1])),
            green_xy=(float(green_p[0]), float(green_p[1])),
            yellow_xy=(float(yellow_p[0]), float(yellow_p[1])),
            task_success=success,
        )
    )
