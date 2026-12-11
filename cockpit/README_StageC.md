# SO-ARM101 · RK3588 三模式具身 HIL 整合中控台（阶段 C）

本目录（`cockpit/`）为完全隔离的阶段 C 整合 Web 中控台代码，**无需修改现有 `dual_vla/` 或 `smolvla_v4_rknn/` 中的任何文件**，直接解压放到 `so101_vla_hil/` 根目录下即可运行。

## 1. 目录结构

```text
so101_vla_hil/
└── cockpit/
    ├── __init__.py
    ├── board_manager.py     # RK3588 防 OOM 互斥启停调度 + 1.5s 硬件遥测（零 paramiko 依赖）
    ├── sim_engine.py        # 三模式统一仿真 + 单线程 OpenGL 3D 自由视角 + 双摄 + RK3588 TCP 闭环
    ├── server.py            # FastAPI + WebSocket (/ws/video, /ws/telemetry) 后端服务
    ├── run_cockpit.bat      # Windows 一键启动脚本
    ├── README_StageC.md
    └── static/
        └── index.html       # 深色航天/机器人风格前端 + ECharts 5 实时硬件仪表盘
```

## 2. 极简依赖安装（仅需补装 2 个包）

本中控台刻意避开了 `opencv-python`（改用已装的 `Pillow` 编码 JPEG）和 `paramiko`（直接复用你已验证的 WSL SSH `SSH_ASKPASS` 通道），因此只需在项目根目录补装 `fastapi` 和 `uvicorn`：

```powershell
cd C:\Users\kenny\Desktop\work\gemini_202612\so101_vla_hil
.venv\Scripts\pip.exe install fastapi uvicorn
```

## 3. 启动方式

方式一（命令行，推荐）：
```powershell
.venv\Scripts\python.exe -m cockpit.server --host 127.0.0.1 --port 8000 --board_host 192.168.66.2 --act_core 2
```

方式二：直接双击 `cockpit\run_cockpit.bat`。

启动后用 Chrome / Edge 打开：`http://127.0.0.1:8000`

> 提示：如果只想先离线预览 3D 界面而不触发板端自动切换，可追加 `--no_auto_board_switch`，之后随时点击右上角「拉起板端」手动切换。

## 4. 核心功能说明

1. **三模式顶栏一键切换（自动联动 XML + 防 OOM 板端互斥）**：
   - **`E2E-VLA · SmolVLA`**（端到端单体 VLA）：自动切换原版纯色 XML；板端先停 `policy_server_dual_vla` 与 `llama-server`，再拉起 `policy_server_smolvla_v4 (:5561)`。
   - **`DualSys · VP-ACT`**（双系统 · 视觉提示 ACT 小脑）：自动切换 v2 写实纹理 XML；板端先停 `policy_server_smolvla_v4`，拉起 `policy_server_dual_vla (:5560)`。
   - **`DualSys · Geo-IK`**（双系统 · 几何反投影 IK 小脑）：同上，PC 端执行 2D→3D 反投影 + 5-DoF IK 轨迹规划。
2. **System 2A 大脑切换**：
   - **`Rule (<0.2ms)`**：本地零开销正则解析器，不占用 RK3588 CPU 内存。
   - **`Qwen3-0.6B (A76)`**：自动在 RK3588 `cpu4-7` 拉起 `llama-server (:8081)`；执行指令前先用 Core 0 YOLOE 扫描全桌 6 物体坐标 `[id, label, cx, cy]` 送入 Qwen3，支持口语、多步串联和空间关系推理（如“把离纸箱最近的方块放进蓝碗”）。
3. **交互式 3D MuJoCo 画布 + 双摄监控**：
   - 主 3D 视窗支持鼠标左键旋转、右键（或 Shift+左键）平移、滚轮缩放、双击复位，以及 5 组预设机位。
   - 下方双摄并排展示 `top_cam`（实时叠加 YOLOE 蓝色半透明 Mask + 黄色轮廓框 + 物体检测点）与 `wrist_cam`（实时 6 关节角读数）。
4. **RK3588 实机硬件监控仪表盘（ECharts 5）**：
   - 实时读取 `/proc/stat`（分离统计 4×A76 大核与 4×A55 小核）、`/proc/meminfo`（含 `Swap=0` 监控）、`thermal_zone0..6`（SoC/BigCore/NPU/GPU）、`devfreq/fdab0000.npu`（频率与负载）以及板端三服务 `VmRSS / VmHWM`；功耗栏按板端实测无硬件功率计显示 `N/A`。
