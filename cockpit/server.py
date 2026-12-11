"""FastAPI + WebSocket Backend Server for SO-ARM101 RK3588 3-Mode HIL Web Cockpit.

Usage (Windows PowerShell, from repo root `so101_vla_hil`):
  .venv\\Scripts\\python.exe -m cockpit.server --port 8000
Then open http://127.0.0.1:8000 in Chrome/Edge.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import uvicorn

from cockpit.board_manager import BOARD_IP, RK3588BoardManager
from cockpit.sim_engine import CockpitSimEngine

STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"


class ModeReq(BaseModel):
  mode: str


class BrainReq(BaseModel):
  brain: str


class CmdReq(BaseModel):
  text: str


class ControlReq(BaseModel):
  action: str
  value: Any = None


def create_app(
    board_host: str = BOARD_IP,
    act_core: int = 2,
    initial_mode: str = "dual_ik",
    auto_board_switch: bool = True,
) -> FastAPI:
  board_mgr = RK3588BoardManager(host=board_host, act_core=act_core, poll_interval_s=1.5)
  engine = CockpitSimEngine(
      board_mgr=board_mgr,
      host=board_host,
      initial_mode=initial_mode,
      initial_brain="rule",
      auto_board_switch=auto_board_switch,
  )
  board_mgr._log_cb = lambda m: engine.add_log(m, "err" if "ERR" in m else "board")

  @asynccontextmanager
  async def lifespan(_app: FastAPI):
    board_mgr.start_telemetry()
    engine.start()
    try:
      yield
    finally:
      engine.stop()
      board_mgr.stop_telemetry()

  app = FastAPI(title="SO-ARM101 RK3588 HIL Cockpit", lifespan=lifespan)

  @app.get("/")
  async def index():
    return FileResponse(STATIC_DIR / "index.html")

  @app.get("/api/state")
  async def get_state():
    return JSONResponse({
        "sim": engine.get_state_snapshot(),
        "board": board_mgr.get_telemetry(),
    })

  @app.post("/api/mode")
  async def set_mode(req: ModeReq):
    engine.enqueue("mode", req.mode)
    return {"ok": True, "mode": req.mode}

  @app.post("/api/brain")
  async def set_brain(req: BrainReq):
    engine.enqueue("brain", req.brain)
    return {"ok": True, "brain": req.brain}

  @app.post("/api/command")
  async def run_command(req: CmdReq):
    engine.enqueue("cmd", req.text)
    return {"ok": True, "text": req.text}

  @app.post("/api/control")
  async def control_action(req: ControlReq):
    act = req.action
    if act in ("reset", "stop"):
      engine.enqueue(act, None)
    elif act == "seed":
      engine.enqueue("seed", int(req.value))
    elif act == "mask_mode":
      engine.enqueue("mask_mode", str(req.value))
    elif act == "auto_board_switch":
      engine.enqueue("auto_board_switch", bool(req.value))
    elif act == "camera_preset":
      engine.update_camera("preset", preset=str(req.value))
    elif act == "board_start":
      snap = engine.get_state_snapshot()
      threading.Thread(
          target=board_mgr.ensure_services_for_mode,
          args=(snap["mode"], snap["brain"]),
          daemon=True,
      ).start()
    elif act == "board_stop_all":
      threading.Thread(target=board_mgr.stop_all_services, daemon=True).start()
    else:
      return JSONResponse({"ok": False, "error": f"Unknown action: {act}"}, status_code=400)
    return {"ok": True, "action": act}

  @app.websocket("/ws/video")
  async def ws_video(ws: WebSocket):
    await ws.accept()
    last_seq = -1

    async def _recv_camera_cmds():
      try:
        while True:
          raw = await ws.receive_text()
          msg = json.loads(raw)
          if msg.get("type") == "cam":
            engine.update_camera(
                str(msg.get("action", "orbit")),
                dx=float(msg.get("dx", 0.0)),
                dy=float(msg.get("dy", 0.0)),
                preset=msg.get("preset"),
            )
      except WebSocketDisconnect:
        pass
      except Exception:
        pass

    recv_task = asyncio.create_task(_recv_camera_cmds())
    try:
      while True:
        fr = engine.get_latest_frames()
        if fr["seq"] != last_seq and fr["main_3d"]:
          last_seq = fr["seq"]
          await ws.send_json(fr)
        await asyncio.sleep(0.035)  # ~28 FPS max stream pacing
    except WebSocketDisconnect:
      pass
    except Exception:
      pass
    finally:
      recv_task.cancel()

  @app.websocket("/ws/telemetry")
  async def ws_telemetry(ws: WebSocket):
    await ws.accept()
    try:
      while True:
        await ws.send_json({
            "sim": engine.get_state_snapshot(),
            "board": board_mgr.get_telemetry(),
        })
        await asyncio.sleep(0.5)  # 2 Hz UI telemetry & log sync
    except WebSocketDisconnect:
      pass
    except Exception:
      pass

  return app


def main() -> None:
  ap = argparse.ArgumentParser(description="SO-ARM101 RK3588 3-Mode HIL Web Cockpit")
  ap.add_argument("--host", type=str, default="127.0.0.1")
  ap.add_argument("--port", type=int, default=8000)
  ap.add_argument("--board_host", type=str, default=BOARD_IP)
  ap.add_argument("--act_core", type=int, default=2, choices=[1, 2])
  ap.add_argument("--mode", type=str, default="dual_ik", choices=["smolvla", "dual_act", "dual_ik"])
  ap.add_argument("--no_auto_board_switch", action="store_true")
  args = ap.parse_args()

  app = create_app(
      board_host=args.board_host,
      act_core=args.act_core,
      initial_mode=args.mode,
      auto_board_switch=not args.no_auto_board_switch,
  )
  print(f"\n==================================================================")
  print(f"  SO-ARM101 RK3588 3-Mode HIL Web Cockpit")
  print(f"  Open in browser: http://{args.host}:{args.port}")
  print(f"  Target RK3588  : {args.board_host} (ACT Core={args.act_core})")
  print(f"==================================================================\n", flush=True)
  uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
  main()
