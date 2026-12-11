# DualVLA-Edge 架构与工程设计文档 (`dual_vla/DESIGN.md`)

> 本文档对应 Milestone 0 仓库审计产出，严格遵循**非破坏性隔离红线**与 **RK3588（4 GB RAM / 3 核 NPU）实测硬件约束**。

---

## 1. 现有仓库审计与复用清单（严禁破坏既有 SmolVLA 资产）

### 1.1 只读复用清单（通过 `import` 或工具链复用，不修改原文件）

| 现有路径 | 作用 | DualVLA-Edge 复用方式 |
| --- | --- | --- |
| `scene_builder.py` | 仿真步长 (`dt=0.002s`, `20 Hz`, `25 substeps`)、关节名、`HOME_QPOS`、`solve_so101_ik`、道具几何常量 | 仅只读导入常量与底层参数；新纹理场景及全桌面无序采样逻辑独立实现于 `dual_vla/scene_textured.py` |
| `planner_so101.py` | 5-DoF 顶视/微倾 IK (`_solve_arm_pose`, `_choose_topdown_jaw_yaw`, `_interpolate_cartesian_5dof`) + `motion_planner.RobotArmPlanner` | 复用其底层 IK 与无碰撞规划接口，在 `dual_vla/planner_atomic.py` 扩展为支持任意容器位姿、任意安全悬停起点与原子技能（`pick`/`place`/`home`）轨迹规划 |
| `assets/robotstudio_so101/` | 官方 SO-ARM101 STL 网格与 `so101.xml` 物理参数 | 只读引用 STL 网格与机械臂刚体/关节/碰撞定义，**不修改原目录任何文件** |
| `hil_protocol.py` | `VLA1`/`VLA2` 二进制长度前缀 TCP 帧收发、JPEG 编解码、`TCP_NODELAY` | 直接 `import hil_protocol` 复用帧格式；扩展元数据字段（向后兼容 JSON）支持原子技能队列、状态机进度与可选调试 Mask |
| `hil_client.py` | `AsyncActionQueue`（`obs_step_id` 过期裁剪 + 余弦重叠融合）与 `TcpPolicyWorker` | 复用队列与异步 TCP 线程框架，在 `dual_vla/hil_client_dual_vla.py` 扩展交互式指令下发、连续多步任务与 `go home`/`stop` |
| `rk3588/policy_server.cpp` & `rk3588/bench_smolvla_rknn.cpp` | 3 线程异步接收/推理/发送骨架、`libjpeg-turbo`、`RGA`、RKNN C API 独立单核绑定与 `/proc/self/status` 内存统计 | 作为 `dual_vla/rk3588/policy_server_dual_vla.cpp` 的架构蓝本，不改动原有 `rk3588/` 目录 |
| `smolvla_rknn/02_convert_rknn.py` | WSL `rknn25` 环境 RKNN-Toolkit2 2.5.0 静态转换与诊断流程 | 复用 RKNN 转换最佳实践（`target_platform="rk3588"`, `optimization_level=3`, 0 CPU Fallback 检查） |

### 1.2 实测主机 / WSL / 板端运行环境确认

- **Windows PC (`.venv`)**: Python `3.11.5`, `mujoco 4.1.0`, `numpy 2.4.6`, `pyarrow 26.0.1`, `PIL 13.0.0`, `tkinter`, GPU `NVIDIA GeForce RTX 4070 Laptop GPU (8 GB)`
- **WSL2 Ubuntu 22.04**:
  - `conda:train`: Python `3.10.22`, `torch 2.5.1+cu124 (CUDA=True)`, `ultralytics 8.4.216`, `cv2 5.1.0`, `onnx 1.23.2`, `onnxruntime 1.23.2`（用于 YOLOE-seg 零样本摸底、如需的自动真值微调、本地 ACT 冒烟）
  - `conda:lerobot_export`: Python `3.10.22`, `lerobot 0.4.4`, `transformers 4.57.6`, `torch 2.6.0+cpu`（用于 LeRobot v3.0 转换与校验）
  - `conda:rknn25`: Python `3.10.22`, `rknn-toolkit2 2.5.0 (rknn.api)`, `torch 2.4.0+cu121`, `onnx 1.18.0`（用于 Milestone 4 INT8/混合精度 RKNN 转换）
  - **交叉编译工具链**: `~/work/projects/edge-vision/configs/paths.env` → `gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu-g++` + `~/work/third_party/rk_board_sysroot` (`libjpeg.so`, `librga.so`, `libopencv_*.so`) + `~/work/third_party/rknn25_rt/librknnrt.so` (7.9 MB)
- **RK3588 板端 (`quark@192.168.66.2`)**: Alientek QuarkPI-CA2，4 GB RAM（~3,677 MB 可用，`swap=0`），`rknpu 0.9.6`，独立部署目录 `~/learn202609/vla/dual_vla/`，运行时必须通过 `LD_LIBRARY_PATH=~/learn202609/vla/lib` 加载 `rknn25` 版 `librknnrt.so`，严禁覆盖 `/usr/lib/librknnrt.so`。

---

## 2. `dual_vla/` 独立目录树规划

```text
so101_vla_hil/dual_vla/
├── DESIGN.md                           # 本架构设计文档 (Milestone 0)
├── assets/
│   ├── so101_dual_vla_textured.xml     # 独立锁死纹理 MuJoCo 场景 XML (Milestone 0)
│   └── textures/                       # 程序化生成 PNG 贴图（桌面/方块/托盘/箱子/地砖）
├── audit_out/                          # Milestone 0~5 预览图、YOLOE 摸底报告、审计视频、评测 JSON
│   ├── previews/                       # 4 张纹理预览图 (top_cam x2, wrist_cam x2)
│   └── yoloe_probe_20f/                # 20 帧零样本摸底原图、真值 Mask、预测叠图与统计 JSON
├── build_textured_scene.py             # 程序化贴图 + 纹理 XML 生成与渲染耗时校验脚本 (Milestone 0)
├── scene_textured.py                   # 纹理场景加载、全桌面无序布局采样、MuJoCo seg 真值 Mask 提取
├── probe_yoloe_20f.py                  # 20 帧样本导出 + WSL YOLOE-seg 零样本评测脚本 (Milestone 0)
├── planner_atomic.py                   # 原子技能 pick / place / home 无碰撞轨迹规划 (Milestone 1)
├── collect_atomic_dataset.py           # 原子技能 + 独立 top_mask 采集与 LeRobot v3.0 打包 (Milestone 1)
├── policy/
│   ├── act_vprompt.py                  # 4 通道视觉提示 ACT (conv1 零初始化扩展 + skill_id + Mask 扰动) (Milestone 2)
│   ├── dataset_vprompt.py              # LeRobot v3.0 + 独立无损 Mask 动态拼接 Dataset (Milestone 2)
│   └── train_act_vprompt.py            # 统一训练入口（本地 100-step 冒烟 / 魔搭 MI300X / A10）(Milestone 2)
├── scripts/
│   ├── smoke_local_100steps.sh         # 本地 RTX 4070 100-step 冒烟脚本 (Milestone 2)
│   └── train_modelscope_dual_vla.sh    # 魔搭 MI300X (ROCm) / A10 (CUDA) 一键训练与 Hub 回传 (Milestone 2)
├── system2/
│   ├── intent_parser.py                # Phase A 规则/正则槽位解析器 + 状态机调度 (Milestone 3)
│   └── yoloe_wrapper.py                # YOLOE-seg 推理、词表映射与 Mask 后处理 (Milestone 3)
├── eval_pc_closed_loop.py              # PC 闭环评测（真值 Mask 基线 -> 真实 YOLOE-seg）(Milestone 3)
├── export/
│   ├── export_yoloe_rknn.py            # RepRTA 折叠静态 ONNX + INT8 RKNN 转换 (Milestone 4)
│   └── export_act_rknn.py              # 4 通道 ACT 静态 ONNX + 真实校准集混合精度 RKNN 转换 (Milestone 4)
└── rk3588/
    ├── policy_server_dual_vla.cpp      # C++17 独立单核双上下文 (Core0 YOLOE + Core1 ACT) 异步服务端 (Milestone 5)
    ├── build_dual_vla.sh               # WSL 交叉编译脚本 (Milestone 5)
    └── deploy_dual_vla.sh              # 串行上传至 ~/learn202609/vla/dual_vla/ + 双端 MD5 校验 (Milestone 5)
```

---

## 3. 4 通道视觉提示 ACT 的 LeRobot v3.0 存储与加载规范

### 3.1 避坑原则
- H.264 / `yuv420p` 仅支持 3 通道且是有损色度子采样编码，**严禁将 4 通道 RGBA 或二值 Mask 塞入 H.264 视频流**（否则边缘模糊、压缩振铃且破坏标准 LeRobot v3.0 兼容）。

### 3.2 磁盘存储格式（LeRobot v3.0 标准 + 无损独立 Mask 伴生目录）
```text
datasets/dual_vla_atomic_v30/
├── meta/
│   ├── info.json                       # 标准 LeRobot v3.0 元数据
│   ├── episodes/...                    # episode 索引与 skill 元信息 (skill_op, target_obj, container_nonempty)
│   ├── tasks.parquet
│   └── stats.json                      # 8D state (6D qpos + 2D skill_onehot), 6D action, 双路 RGB 统计
├── data/chunk-000/file-000.parquet     # observation.state[8], action[6], timestamp, frame_index, episode_index, task_index, mask_relpath
├── videos/
│   ├── observation.images.top_cam/...  # 标准 3 通道 512x512 H.264 MP4 (PyAV 解码)
│   └── observation.images.wrist_cam/...# 标准 3 通道 512x512 H.264 MP4 (PyAV 解码)
└── masks/                              # 独立无损二值 Mask 伴生存储（与 episode_index / frame_index 一一对应）
    └── chunk-000/
        └── episode_000000.npz          # 单 episode 打包 `np.packbits` 压缩布尔数组 [T, 256, 256] (zlib/npz)
```
- **存储效率估算**：每帧 `256×256` 二值 Mask 经 `packbits` 为 `8 KB`，经 `np.savez_compressed`（zlib）对大面积全 0 背景压缩比 > 20×，单帧仅 **~0.35 KB**；3,000 条 episode × 90 帧 = 270,000 帧，全量无损 Mask 仅占 **~95 MB**，且避免 27 万个零散 PNG 造成的 Windows/WSL 文件系统 I/O 灾难！
- **动态拼装 (`dataset_vprompt.py`)**：
  1. PyAV 解码 `top_cam` RGB（resize 至 `256×256` 或 `320×320`，双线性插值），解码 `wrist_cam` RGB；
  2. 从 `masks/chunk-xxx/episode_xxxxxx.npz` 读取对应 `frame_index` 的无损二值 Mask（若训练分辨率与存储一致则零缩放，否则严格 **最近邻插值 `INTER_NEAREST`**）；
  3. 训练期施加**在线 Mask 扰动增强**（弥合 MuJoCo 真值 Mask 与 YOLOE 预测 Mask 的分布差）：
     - 随机形态学膨胀/腐蚀（kernel `3×3`~`7×7`，1~4 px，`p=0.5`）
     - 随机 XY 平移抖动（±4~8 px，`p=0.5`）
     - 轮廓锯齿化 / 局部缺口模拟夹爪遮挡（`p=0.35`）
     - 外接椭圆/凸包退化（`p=0.20`）
     - 极小概率空 Mask / 低 IoU 抖动鲁棒化（`p=0.05`）
  4. 按通道拼接 `[R, G, B, Mask]` → `[4, H, W]`，前 3 通道用 ImageNet mean/std 归一化，第 4 通道保持 `[0.0, 1.0]`（不减均值不除方差）；
  5. `observation.state` = `[q_0..q_5, is_pick, is_place]`（8 维，前 6 维用 `MEAN_STD` 归一化，后 2 维保持 `{0, 1}` 独热）。

---

## 4. RK3588 双模型独立单核资源与内存预算

> 硬件红线：QuarkPI-CA2 **4 GB RAM（~3,677 MB 可用，`swap=0`）**，DualVLA-Edge 进程峰值内存预算 **`<= 1.5 GB`（1,536 MB）**，单上下文严禁绑定多核掩码（`CORE_1_2`/`CORE_0_1_2`）。

| 模块 | 计算单元与绑定策略 | 精度与输入规格 | 权重+DMA 内存估算 | 进程 RSS 增量估算 | 单次推理延迟目标 | 运行频率 |
| --- | --- | --- | --- | --- | --- | --- |
| **System 2A (Phase A)** 正则槽位解析器 | CPU (A55/A76) | 纯 C++17 正则 + 词表映射 | 0 MB | < 2 MB | < 0.2 ms | 事件触发（新指令） |
| **System 2B** `YOLOE-26s-seg` (回退 `YOLOE-11s-seg`) | 独立上下文 **`RKNN_NPU_CORE_0`** | INT8 RKNN（RepRTA 折叠 50 词表），输入 `512×512` 或 `640×640` RGB888 | ~55~95 MB | ~130~160 MB | **25 ~ 45 ms** | 子任务切换必跑 + 2~5 Hz 异步刷新 |
| **System 1** 4 通道视觉提示 `ACT` (~25M) | 独立上下文 **`RKNN_NPU_CORE_1`** | INT8/FP16 混合 RKNN，输入 `top [4,256,256]` + `wrist [3,256,256]` + `state [8]`，输出 `chunk [40, 6]` | ~90~130 MB | ~180~220 MB | **40 ~ 75 ms** | 每次续块（约 1~2 Hz） |
| **System 1** 确定性 `go_home` / `stop` | CPU | 5-DoF 关节余弦安全插值（先抬肩/肘过安全高度再归位） | 0 MB | 0 MB | < 0.1 ms | 指令触发 |
| **预处理与通信管线** (`libjpeg-turbo` + `RGA` + TCP) | CPU NEON + 硬件 RGA | RGA 仅做 3 通道 `RK_FORMAT_RGB_888` 缩放；CPU 最近邻缩放第 4 通道 Mask 并独立拼接 | ~15 MB | ~40 MB | 2 ~ 4 ms | 每帧请求 |
| **Phase A 合计** | `Core 0` + `Core 1` (`Core 2` 预留) | 0 CPU Fallback | **~160~240 MB** | **~360~430 MB** | **ACT < 75 ms**（20 Hz 裕度 > 10×） | — |
| **可选 Phase B** `Qwen3-0.6B` (`Q4_K_M` GGUF, `n_ctx=512`, GBNF) | CPU 4 核 **Cortex-A76** (`llama.cpp`, 不走 RKLLM) | 4-bit GGUF，禁用 `<think>` | ~420 MB (CPU) | ~480~520 MB | ~350~700 ms (仅新指令) | 事件触发 |
| **Phase A + B 总计** | NPU `Core 0/1` + CPU A76 | 整机余量 > 2.5 GB | — | **~850~950 MB** (`<= 1,536 MB` 红线) | — | — |

### 4.1 RGA 与 4 通道拼接硬性避坑规范
1. `libjpeg-turbo` 解码为 `JCS_RGB` (`RGB24`)；
2. RGA 缩放 `top_cam` 和 `wrist_cam` 时，`src` 与 `dst` 必须同时显式指定 `RK_FORMAT_RGB_888`（禁止混用 BGR/RGB，禁止使用 `RK_FORMAT_RGBA_8888` 携带 Mask）；
3. `YOLOE-seg` 在 `Core 0` 输出原图/特征尺度二值 Mask 后，由 **CPU 最近邻插值 (`nearest`)** 缩放至 `ACT` 分辨率（`256×256`），再在 CPU 上与 RGA 输出的 3 通道 RGB 独立拼接为 `4 通道`张量送入 `Core 1` 的 `ACT` 上下文。

---

## 5. 原子技能状态机与切换阈值参数表

### 5.1 技能队列 JSON 协议（System 2A → System 1）
```json
// 示例 1: 任意物体 x 任意容器自由组合
{"cmd_id": 12, "queue": [
  {"op": "pick",  "target": "red cube"},
  {"op": "place", "target": "gray tray"}
]}

// 示例 2: 确定性安全归位 / 急停
{"cmd_id": 13, "queue": [{"op": "home"}]}
{"cmd_id": 14, "queue": [{"op": "stop"}]}
```

### 5.2 安全过渡区与状态切换阈值表

| 参数 / 状态 | 符号 / 定义 | 推荐初始值 | 物理与安全依据 |
| --- | --- | --- | --- |
| 安全过渡高度 (`SAFE_TRANSIT_REGION`) | `z_safe` (`gripperframe` 世界系 Z) | `>= 0.075 m`（箱子上方撤离时 `>= 0.112 m`） | 高于 `3.8 cm` 方块顶部 (`0.038 m`) 与托盘墙顶 (`0.022 m`) 至少 `3.7 cm`；箱子高 `5.4 cm` + 持物需 `>= 0.112 m` |
| 夹爪闭合持物判定 | `q_grip_hold_range` | `0.10 <= q_grip <= 0.42 rad` | 实测 `GRIP_CLOSE = 0.16 rad` 夹持 `3.8 cm` 方块时关节稳定在 `~0.18~0.32 rad`；完全空夹时会合拢至 `< 0.10 rad`，张开为 `> 0.55 rad` |
| 夹爪张开释放判定 | `q_grip_open_min` | `>= 0.58 rad` | `GRIP_OPEN = 0.78 rad`，`>= 0.58 rad` 确认方块已脱离夹爪垫片 |
| `pick` → `place` 切换条件 | `PICK_DONE` | 满足：`step_in_skill >= 35`（`1.75 s`）且连续 `N_hold = 6` 帧（`0.30 s`）同时满足 `z_ee >= 0.072 m` 与 `q_grip in [0.10, 0.42]` | 防止抓取刚开始尚未闭合或刚抓起未抬高即误切换；若 `step_in_skill >= 140` 且未持物则报 `PICK_RETRY/FAIL` |
| `place` → `IDLE/NEXT_SKILL` 切换条件 | `PLACE_DONE` | 满足：`step_in_skill >= 35` 且连续 `N_rel = 6` 帧（`0.30 s`）同时满足 `q_grip >= 0.58 rad` 与 `z_ee >= 0.072 m`（箱子模式 `>= 0.108 m`） | 确认已完全松爪并抬升撤离至安全过渡区，可直接衔接下一个 `pick` 无需回 Home |
| 确定性 `home` 分段规划 | `HOME_SAFE_LIFT` | 若当前 `z_ee < 0.095 m`，先在当前 XY/关节空间抬升 `shoulder_lift`/`elbow_flex` 至 `z_ee >= 0.10 m`，再余弦插值回 `HOME_QPOS`（`max_vel = 1.2 rad/s`） | 防止低位横扫撞倒桌面方块或容器，零神经网络参与，零抖动 |
| `stop` 急停策略 | `STOP_HOLD` | 立即清空 `AsyncActionQueue` 与技能队列，保持当前实测 `qpos` | 零跳变悬停 |
| Mask 丢失/遮挡防抖保护 | `MASK_HOLD_TTL` | 当 YOLOE 在夹爪遮挡帧未检出目标或置信度 `< 0.25` 时，短时保持最近一次有效 Mask（`pick` 阶段最长 `1.0 s`，接近桌面最后阶段允许锁定目标静态位置 Mask） | 彻底消除机械臂靠近抓取瞬间遮挡目标导致的 Mask 闪烁 |

---

## 6. TCP 协议向后兼容扩展说明 (`VLA1` / `VLA2`)

- **帧头不变**：继续沿用 `MAGIC_REQ = 0x564C4131 ('VLA1')` 与 `MAGIC_RESP = 0x564C4132 ('VLA2')`，原有 `hil_protocol.py` 无需破坏性改动。
- **扩展 JSON 元数据字段**：
  - `VLA1` 请求 JSON 可选新增：`"command_id"`（新指令递增触发 System 2A）、`"skill_op"`（`"pick"|"place"|"home"|"stop"`，由 PC 端或板端状态机同步）、`"target_label"`（如 `"red cube"`）、`"reset_state"`（bool）。
  - `VLA2` 响应 JSON 可选新增：`"active_op"`, `"active_target"`, `"yoloe_ms"`, `"yoloe_conf"`, `"yoloe_bbox"`, `"act_ms"`, `"skill_done"`，供 PC 交互界面实时显示慢脑解析结果与像素定位框。
