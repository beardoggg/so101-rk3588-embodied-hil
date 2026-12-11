"""Viewer-side Dear ImGui Studio plugin for the SO-ARM101 multi-object scene."""

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins
import scene_builder

imgui = app_plugins.imgui


class ViewerPlugin(plugin.ViewerPlugin):
  """Interactive controls and telemetry for SO-ARM101 VLA tabletop scene."""

  seed: int = 0
  task_index: int = 0
  telemetry: user_messages.SceneTelemetry = user_messages.SceneTelemetry()
  window_open: bool = True

  @messages.handler
  def on_telemetry(self, snapshot: user_messages.SceneTelemetry) -> None:
    self.telemetry = snapshot

  def _send_config(self) -> None:
    self.viewer.send_to_sim(
        user_messages.SceneConfig(
            seed=self.seed,
            task_index=self.task_index,
        )
    )

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    if not self.window_open:
      return
    expanded, self.window_open = imgui.Begin(
        "SO-ARM101 VLA Tabletop###SO101VLATabletopWindow", self.window_open
    )
    try:
      if not expanded:
        return

      imgui.TextUnformatted(
          f"Control: {scene_builder.CONTROL_HZ} Hz  |  "
          f"Cameras: top_cam, wrist_cam ({scene_builder.CAMERA_WIDTH}x"
          f"{scene_builder.CAMERA_HEIGHT})"
      )
      imgui.Separator()

      seed_changed, new_seed = imgui.InputInt("Random Seed", self.seed)
      if seed_changed:
        self.seed = max(0, int(new_seed))
        self._send_config()

      if imgui.Button("Randomize Cubes"):
        self.seed += 1
        self._send_config()
      imgui.SameLine()
      if imgui.Button("Reset Home"):
        self.viewer.send_to_sim(user_messages.ResetHomeEvent())

      imgui.Separator()
      imgui.TextUnformatted("Language Instruction:")
      for idx, text in enumerate(scene_builder.TASKS):
        selected = idx == self.task_index
        if imgui.RadioButton(f"Task {idx + 1}##task_{idx}", selected):
          self.task_index = idx
          self._send_config()
        imgui.SameLine()
        imgui.TextWrapped(text)

      imgui.Separator()
      t = self.telemetry
      imgui.TextUnformatted(
          f"Sim t = {t.sim_time:.2f} s  |  "
          f"Success: {'YES' if t.task_success else 'NO'}"
      )
      imgui.TextUnformatted(
          f"Red:    ({t.red_xy[0]:.3f}, {t.red_xy[1]:+.3f}) m"
      )
      imgui.TextUnformatted(
          f"Green:  ({t.green_xy[0]:.3f}, {t.green_xy[1]:+.3f}) m"
      )
      imgui.TextUnformatted(
          f"Yellow: ({t.yellow_xy[0]:.3f}, {t.yellow_xy[1]:+.3f}) m"
      )
      q_str = ", ".join(f"{v:+.2f}" for v in t.qpos)
      imgui.TextUnformatted(f"qpos (rad): [{q_str}]")

      imgui.Separator()
      if imgui.Button("Bake to scene.xml"):
        self.viewer.send_to_sim(user_messages.BakeEvent())
      imgui.SetItemTooltip(
          "Export the current Python MjSpec scene to scene.xml."
      )
    finally:
      imgui.End()
