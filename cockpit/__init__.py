"""SO-ARM101 RK3588 3-Mode HIL Web Cockpit (Stage C).

Integrates:
  - E2E-VLA · SmolVLA   (RK3588 3-Core FP16, port 5561, solid-color XML)
  - DualSys · VP-ACT    (RK3588 YOLOE INT8 + ACT FP16, port 5560, v2 textured XML)
  - DualSys · Geo-IK    (RK3588 YOLOE INT8 + 5-DoF IK, port 5560, v2 textured XML)
  - System 2A Switch    (Rule <0.2ms vs Qwen3-0.6B on RK3588 4xA76 CPU, port 8081)
"""
