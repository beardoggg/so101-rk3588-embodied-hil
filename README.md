<div align="center">

# SO-ARM101 × RK3588 Embodied HIL Platform

### 低算力边缘端具身控制架构设计与 RK3588 实机硬件在环验证
*Edge-Native Embodied Control Architecture Design & RK3588 Hardware-in-the-Loop Validation*

<p>
  <img src="https://img.shields.io/badge/Hardware-RK3588%20(6%20TOPS%20%7C%204GB%20RAM)-0ea5e9?style=flat-square" alt="RK3588" />
  <img src="https://img.shields.io/badge/Inference-C%2B%2B17%20%7C%20RKNPU2%202.5-10b981?style=flat-square" alt="C++17 RKNPU2" />
  <img src="https://img.shields.io/badge/Edge%20LLM-llama.cpp%20%7C%20Qwen3--0.6B-8b5cf6?style=flat-square" alt="llama.cpp" />
  <img src="https://img.shields.io/badge/Physics-MuJoCo%2020Hz%20HIL-f59e0b?style=flat-square" alt="MuJoCo" />
  <img src="https://img.shields.io/badge/Cockpit-FastAPI%20%7C%20WebSocket%20%7C%20ECharts-38bdf8?style=flat-square" alt="FastAPI" />
</p>

</div>

---

### 硬件在环实验平台（Hardware-in-the-Loop Setup）

<div align="center">
  <img src="docs/assets/hardware_setup.jpg" alt="SO-ARM101 RK3588 HIL Hardware Setup" width="88%" />
  <p><sub><b>PC 端 MuJoCo 20 Hz 物理仿真（双 512×512 RGB 相机） ↔ 千兆以太网直连（192.168.66.1 ↔ 192.168.66.2） ↔ RK3588 QuarkPi-CA2（4 GB RAM / Swap = 0）全端侧真机推理闭环</b></sub></p>
</div>

---

### 实机闭环演示视频（Demo Video）

https://github.com/user-attachments/assets/d94d9753-3b03-47aa-a1d9-b850246623df

---

## 一、项目背景与系统架构（三范式统一对照）

在 **4 GB 内存、无 Swap、6 TOPS NPU** 的低算力嵌入式边缘平台上落地具身智能（Embodied AI），面临三大核心矛盾：**视觉泛化与小样本过拟合**、**大模型延迟与 20 Hz 控制实时性**、**多模型内存峰值与 4 GB 防 OOM 红线**。

本项目基于 6-DoF **SO-ARM101** 桌面抓取场景，在同一套 **20 Hz 以太网硬件在环（HIL）验证平台**上，完整设计、交叉编译、端侧部署并横向量化对比了 **3 种代表性具身控制范式**：

<div align="center">
  <img src="docs/assets/architecture.svg" alt="SO-ARM101 x RK3588 HIL Architecture" width="100%" />
</div>

### 三大控制范式与分层架构设计

参考 **System 2 / System 1 双系统（Dual-System）**范式，本项目在同一套 20 Hz HIL 平台上实现了从**端到端单体 VLA** 到**分层双系统架构**的三模式热切换对比，**三种模式均实现 100% RK3588 端侧闭环**（PC 仅负责 MuJoCo 物理仿真与中控台显示，零 AI / IK 算力依赖）：

| 控制模式 | 架构范式 | System 2（高层规划与目标感知） | System 1（底层动作生成与控制） | RK3588 异构算力映射 |
| :--- | :--- | :--- | :--- | :--- |
| **`E2E-VLA · SmolVLA`** | 端到端单体 VLA（基线） | 单体耦合：SigLIP + SmolVLM2 直接编码图像与指令（3 条固定配对任务） | 5 步 Flow-Matching 一次性输出 50 步 Action Chunk | **100% RK3588 3 核 NPU 独占（FP16）**<br>Core 0/1 双摄视觉 · Core 2 VLM & Expert |
| **`DualSys · VP-ACT`** | 双系统 · 视觉运动策略 | `Qwen3-0.6B` 语义/空间任务规划 + `YOLOE-11s-seg` 零训练分割目标 Mask | 4 通道 `ACT`（RGB + Mask）20 Hz 闭环输出关节动作 | **100% RK3588 端侧闭环**<br>4×A76 Qwen3 · Core 0 YOLOE · Core 1/2（单核独立绑定，默认 Core 2）ACT |
| **`DualSys · Geo-IK`** | 双系统 · 几何解析控制 | 与 `VP-ACT` 共享同一套 `Qwen3-0.6B` + `YOLOE-11s-seg` 感知规划层 | 板端 C++17 射线反投影 3D 定位 + 阻尼 LM 5-DoF 解析 IK 全轨迹规划 | **100% RK3588 端侧闭环**<br>4×A76 Qwen3 · Core 0 YOLOE · CPU C++ Geo-IK |

> **System 2 / System 1 协同机制**：在两个 `DualSys` 模式中，**System 2** 由运行在 RK3588 4×Cortex-A76 CPU 上的 `Qwen3-0.6B`（`llama.cpp` + GBNF 语法约束，零 NPU/CMA 争抢）与 Core 0 NPU 上的 `YOLOE-11s-seg` 共同构成，负责口语指令理解、基于物体坐标 `[id, label, cx, cy]` 的空间关系推理与原子技能队列拆解；**System 1**（`VP-ACT` 神经网络策略或 `Geo-IK` 解析控制器）接收目标 Mask 与原子技能指令，完成 20 Hz 闭环执行。

---

## 二、RK3588 真机实测跑分对比

以下全部指标均采集自真实 **RK3588 QuarkPi-CA2** 开发板（千兆网口直连，C++17 原生服务，**0 CPU Fallback**，`Swap = 0`）：

### 1. 三模式实机 20 Hz HIL 闭环对比

| 指标 | `E2E-VLA · SmolVLA`<br>*(3-Core FP16)* | `DualSys · VP-ACT`<br>*(Core 0 YOLOE INT8 + Core 1/2（单核独立绑定，默认 Core 2）ACT FP16)* | `DualSys · Geo-IK`<br>*(Core 0 YOLOE INT8 + 板端 C++17 5-DoF IK)* |
| :--- | :---: | :---: | :---: |
| **任务泛化能力** | 3 条训练配对指令（微扰布局） | **全桌面无序摆放 × 任意物体/容器自由组合 + 不回 Home 连续抓取 + 容器二次掏出** | **同左（全自由组合 + 连续抓取 + 二次掏出）** |
| **标准闭环成功率** | 30 集配对：**`83.3% (25/30)`**<br>*(与 PC FP32 基线 `83.3%` 零掉点)* | M3 自由组合：**`94.4% (17/18)`** | M3 自由组合：**`100.0% (18/18)`** |
| **72 任务极端连续压测** | — | **`81.9% (59/72)`** | **`100.0% (72/72)`**<br>*(Pick `72/72` · Place `72/72` · 0 滑脱)* |
| **端到端控制 RTT** | **`2,406.8 ms`** / 50 步 chunk | **`131.4 ms`** / 4 步重规划 | **`77.4~83.2 ms`** / 技能级全轨迹<br>*(含板端 YOLOE `41 ms` + C++ IK **`8.1~10.3 ms`**)* |
| **20 Hz 实时欠载数** | **`0 / 85`** *(预算 2,500 ms)* | **`0 / 4,454`** *(预算 200 ms)* | **`0 / 241`** *(技能预算 2.75~4.0 s)* |
| **板端进程峰值 `VmHWM`** | **`1,182.4 MB`** | **`111.5 MB`** | **`110.1 MB`** |
| **真机硅片数值精度** | **`0.065°`** *(`cos = 0.999999`, vs PyTorch FP32)* | **`0.027°`** *(`cos = 1.000000`, vs PyTorch FP32)* | FK `< 1e-12 mm` · 反投影 `< 0.8 mm`<br>板端 LM-IK **`< 0.57 mm`** |

> 注：`E2E-VLA · SmolVLA` 评测集为 3 条训练配对微扰任务，`DualSys` 为全桌面无序摆放下的自由组合与连续压测；两者任务分布与难度不同，表格并列旨在对照端侧算力开销与泛化边界，不作同集直接相减。

### 2. 阶段 B 同板并发共存压测（NPU DualSys ‖ CPU Qwen3-0.6B）

在 RK3588 上**同时运行** `policy_server_dual_vla`（Core 0 `YOLOE INT8` + Core 1/2（单核独立绑定，默认 Core 2）`ACT FP16`）与 `llama-server`（`taskset -c 4-7` 绑定 4× Cortex-A76 运行 `Qwen3-0.6B Q4_K_M`，`n_ctx=512` + GBNF）：

| 压测维度 | 实测结果 | 工程结论 |
| :--- | :---: | :--- |
| **20 条综合解析准确率**（口语 / 多步 / 空间推理 / 急停归位） | **`20/20 (100.0%)`**，合法 JSON **`100%`** | GBNF 语法约束 + 颜色优先规范化彻底消灭幻觉 |
| **端侧生成速度（4× Cortex-A76）** | **`29.2 tok/s`** | 单步指令 `1.0~1.5 s`，控制指令 `~0.5 s` |
| **双进程并发峰值内存** | `Qwen3` **`501.0 MB`** + `DualVLA` **`110.5 MB`** = **`611.5 MB`** | **整机已用仅 `678 MB`（`Swap = 0`）**，远低于 `1.0 GB` 目标 |
| **并发 40 次 NPU ‖ 6 次 CPU (System 2) 冲突验证** | NPU **`0 / 40`** 欠载，CPU 解析 **`6/6`** | CPU/NPU 严格隔离，零算力/DMA 争抢 |

---

## 三、RK3588 端侧部署关键问题与优化

1. **SmolVLA FP16 `RMSNorm` 溢出与 4D 张量布局对齐**
   `VLM-Prefix` 视觉特征幅值较大导致 FP16 平方和溢出，且 `librknnrt` 未对 4D `FLOAT32` 的 `kv_cache` 执行隐式转置。通过 `1/32` 预缩放 + `[120, 8]` 两阶段分组均值及 C++ 侧显式 `NCHW → NHWC` 转置，真机角度误差由 `13.13°` 降至 **`0.065°`**（`cos = 0.999999`），与 PC FP32 基线 `83.3%` 持平。
2. **YOLOE-11s-seg INT8 量化输出头拆分**
   末端 `Concat_4` 拼接了 `[0..512]` 框坐标与 `[0..1]` 置信度，动态范围差异过大导致 INT8 量化后置信度归零。在 ONNX 导入阶段拆分为 4 个独立输出头后，Recall 由 `0%` 恢复至 **`100.0%`**（`mIoU = 0.9786`，0 CPU Fallback）。
3. **RGA 预处理分离与单核 NPU 绑定**
   RGA 仅处理 3 通道 RGB 缩放（`512→256`），第 4 通道二值 Mask 改由 CPU 最近邻采样拼接以避免插值模糊；针对本板 `rknpu 0.9.6` 下 `ACT INT8` 触发内核态阻塞的问题，切换为无损 `ACT FP16`（误差 `0.027°`）并采用单核独立绑定，DualSys 累计 `4,695` 次实机请求零欠载。
4. **4 GB 无 Swap 内存控制与跨模式进程互斥**
   `llama-server` 启用 `--load-mode none --no-repack -ctk q8_0 -ctv q8_0` 消除权重双份常驻，峰值 `VmHWM` 由 `867 MB` 降至 **`501.0 MB`**；控制端强制执行模式间进程互斥启停，避免多模型同驻触发 OOM。
5. **GBNF 语法约束规范 0.6B 模型输出**
   针对 `Qwen3-0.6B` 输出夹带思考块或动作顺序错乱的问题，关闭思考模式（`--reasoning-budget 0`）并通过 [skill_queue.gbnf](dual_vla/llm/skill_queue.gbnf) 约束采样格式为合法的 `(pick, place)+` 配对或 `home / stop`，20 条综合解析准确率由 `45%` 提升至 **`100.0%`**。
6. **零依赖 C++17 板端原生 Geo-IK 求解与物理可达区解耦**
   从锁死 XML 自动导出运动学与相机标定常量（[so101_kinematics_const.hpp](dual_vla/rk3588/so101_kinematics_const.hpp)），以纯标准库 C++17 在 RK3588 上原生实现解析几何雅可比 + 5×5 Cholesky 阻尼 LM 求解器（[geo_ik_rk3588.hpp](dual_vla/rk3588/geo_ik_rk3588.hpp)），FK 误差 `< 1e-12 mm`、IK 误差 `< 0.57 mm`、单次全轨迹规划仅 **`8.1~10.3 ms`**；同时将桌面空位 Chamfer 物理避障与 5-DoF 可达区筛选解耦，72 任务极端连续压测达到 **`100.0% (72/72)`** 零失误。

---

## 四、阶段 C 三模式 Web 整合中控台预览

<div align="center">
  <img src="docs/assets/cockpit_ui.jpg" alt="SO-ARM101 RK3588 3-Mode Web Cockpit" width="96%" />
  <p><sub><b>FastAPI + WebSocket + ECharts 5 深色航天风格三模式整合中控台（支持全屏实时交互）</b></sub></p>
</div>

- **左栏（指令与技能控制台）**：支持中英文自然语言自由输入、8 组一键演示（自由组合 / 不回 Home 连续抓 3 块 / 容器二次掏出 / `Qwen3` 空间推理）、`YOLOE / GT` 视觉提示切换、随机无序布局种子控制、System 2 技能队列流水线 HUD 与实时彩色日志。
- **中栏（自由 3D 视窗 + 双摄画中画）**：单线程 OpenGL 离屏渲染 MuJoCo 3D 场景（鼠标左键旋转、右键平移、滚轮缩放、5 组机位预设），切模式自动联动原版纯色 XML / v2 写实纹理 XML；下方并排展示 `top_cam`（实时叠加 RK3588 YOLOE 掩码与检测点）与 `wrist_cam`（附 6 关节实时读数）。
- **右栏（RK3588 实机硬件与推理监控）**：基于真实可读板端节点（`/proc/stat`、`/proc/meminfo`、`/proc/net/tcp`、`thermal_zone0..6`、`devfreq/fdab0000.npu`）实时驱动 ECharts 5 滚动曲线，展示 4×A76 / 4×A55 分簇负载、基于真实 NPU 推理耗时的 2s 窗口 NPU 占空比、7 路温区曲线、4 GB 内存及三服务 `VmRSS / VmHWM`、端到端 RTT 与 20 Hz 欠载统计（板端无硬件功率计，功耗栏诚实显示 `N/A`）。

---

## 五、项目目录与快速开始

### 目录结构（2 层视图）

```text
so101_vla_hil/
├── cockpit/                  # 阶段 C：三模式 FastAPI + WebSocket + ECharts Web 整合中控台（完全独立）
│   ├── server.py             # FastAPI / WebSocket 后端入口
│   ├── sim_engine.py         # 三模式统一 MuJoCo 仿真、3D 自由视窗与 RK3588 TCP 闭环
│   ├── board_manager.py      # RK3588 防 OOM 互斥启停调度 + /proc & sysfs 实时遥测
│   └── static/index.html     # 深色三栏前端与 ECharts 5 硬件仪表盘
├── dual_vla/                 # 双系统核心（VP-ACT & Geo-IK + YOLOE SAVPE + Qwen3-0.6B）
│   ├── assets/               # 锁死 v2 写实纹理场景 XML、圆角积木/碗盘/纸箱网格与纹理
│   ├── policy/               # 4 通道 ACT 模型定义、训练与导出脚本
│   ├── system2/              # System 2 规则状态机与技能队列定义（intent_parser.py / yoloe_wrapper.py）
│   ├── rk3588/               # C++17 双核 NPU + 原生板端 Geo-IK 服务（policy_server_dual_vla.cpp / geo_ik_rk3588.hpp / so101_kinematics_const.hpp）
│   ├── llm/                  # llama.cpp 交叉编译、Qwen3-0.6B GBNF 客户端与共存压测脚本
│   └── scripts/              # ModelScope / 本地微调与评测自动化脚本
├── smolvla_v4_rknn/          # 阶段 A：SmolVLA v4 3-Core FP16 导出、rknn25 转换与板端闭环
│   ├── export_v4_onnx.py     # 防溢出两阶段 RMSNorm 纯 NPU 4D 静态 ONNX 导出
│   ├── convert_v4_rknn25.py  # RK3588 All-FP16 0-Fallback RKNN 转换脚本
│   ├── eval_smolvla_v4_rk3588.py # RK3588 30 集 20 Hz 实机 HIL 评测脚本
│   └── rk3588/               # C++17 三核 NPU 服务 policy_server_smolvla_v4.cpp 与启停脚本
├── smolvla_rknn/             # 原始 SmolVLA 纯 NPU 子图拆分参考导出模块
├── assets/                   # SO-ARM101 机械臂原始 XML/STL 与纯色场景道具资产
├── docs/assets/              # README 展示图片与架构图（hardware_setup.jpg / cockpit_ui.jpg / architecture.svg）
├── hil_protocol.py           # 共享 POSIX TCP VLA1/VLA2 二进制帧协议（JPEG + JSON + Action Chunk）
└── scene_builder.py          # SmolVLA 原版纯色场景组装与任务定义
```

### 快速开始（PC 端启动三模式整合中控台）

1. **克隆仓库并准备板端模型**：
   - 在 PC 端克隆本仓库：
     ```bash
     git clone https://github.com/beardoggg/so101-rk3588-embodied-hil.git && cd so101-rk3588-embodied-hil
     ```
   - 从 **[Releases v1.0.0](https://github.com/beardoggg/so101-rk3588-embodied-hil/releases/tag/v1.0.0)** 下载 `rk3588_prebuilt_models_v1.0.0.zip`，解压并按压缩包内目录结构部署至 RK3588 板端对应运行目录（`~/learn202609/vla/`）。
2. **前置网络**：PC（`192.168.66.1/24`）通过网线直连 RK3588（`quark@192.168.66.2`），确认 `ping 192.168.66.2` 与 `ssh quark@192.168.66.2` 畅通。
3. **安装极简 Web 依赖并启动中控台**（PowerShell，位于项目根目录 `so101_vla_hil`）：

```powershell
# 在项目根目录 so101_vla_hil 下执行
.venv\Scripts\pip.exe install fastapi uvicorn
.venv\Scripts\python.exe -m cockpit.server --host 127.0.0.1 --port 8000 --board_host 192.168.66.2 --act_core 2
```

4. 启动后使用 Chrome / Edge 打开 **http://127.0.0.1:8000**（亦可直接双击 `cockpit\run_cockpit.bat`）。点击顶栏即可无缝切换三大模式，板端进程会自动完成防 OOM 互斥启停；使用完毕点击右上角 **「停机释放」** 一键释放板端内存。

### 权重与板端运行时说明

- 预编译 RK3588 生产权重（含 DualSys YOLOE/ACT、SmolVLA v4 3-Core FP16 及 Qwen3-0.6B GGUF）已打包发布至 **[Releases v1.0.0](https://github.com/beardoggg/so101-rk3588-embodied-hil/releases/tag/v1.0.0)**，亦可按各子目录脚本自行导出转换。
- 板端部署时建议通过 `LD_LIBRARY_PATH=<运行时目录>` 隔离加载 `rknn-toolkit2 2.5.0` 的 `librknnrt.so`，避免覆盖系统默认的 `/usr/lib/librknnrt.so`。
