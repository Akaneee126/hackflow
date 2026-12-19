# Hackflow

桌面物品递送与整理机械臂。用一句话下达任务，系统看懂桌面，再由受安全层约束的手写技能完成抓取、递送、丢弃。

> 大模型只负责"理解与选择"，不输出坐标。所有运动都经过工作空间、速度和急停检查。

## 两个整活场景

### 酒桌文化（碰杯）

说出"酒桌文化"、"碰杯"或"干杯"，系统会：

1. 观察桌面，找到一个没被人碰着的酒杯；
2. 找到被人手握住的瓶子（瓶子框与人框重叠即视为握持）；
3. 抓起酒杯，移到瓶子前约 60 mm 处碰杯；
4. **杯口始终比对方低至少 25 mm**：对方降低，机械臂立刻跟着降；对方抬高，机械臂逐步抬高，每步最多 15 mm，且永远不超过"对方杯口减去余量"。

如果对方杯口低到机械臂无论如何都压不到更低，或连续丢失对方杯子超过 3 个周期，系统直接放弃并说明原因，不会硬碰。

核心函数是 `scenarios.toast_height`：

```
目标高度 = min(请求高度, 对方杯口 - 余量, 工作空间上限)
再限制在工作空间下限以上
上升时每步不超过 max_step，且最终结果不高于对方杯口 - 余量
```

### 鱼头对准

说出"鱼头对准"，系统会：

1. 找到桌面上的物体和目标人物；
2. 取物体最小外接矩形的长边作为身体轴，默认长边正向一端为"头"（可用 `head_sign=-1` 翻转）；
3. 在桌面坐标系里算出"头的朝向"和"物体指向人的方位"，取最小有符号夹角；
4. 抓起物体，用 J4 腕部旋转该角度，放回原位，再把腕部转回 0 并回零位。

所需旋转超过 `max_tool_rad`（默认 1.57 rad，约 90°）时拒绝执行，不会假装已对准。

### 如何触发

在网页端的指令框输入"酒桌文化"或"鱼头对准"。带否定词的话（"不要碰杯"）不会触发。

触发后返回的是**预览计划**：用 `FakeArm` 在 `SafeArm` 后面试运行一遍，给出每一步动作和高度曲线，**不会驱动真实电机**。网页服务本身不打开电机总线。

### 诚实说明

- **对方杯口高度**：俯视相机看不到杯子的真实高度。目前用演示曲线 `DEMO_OTHER_CUP_MM` 模拟，接口 `other_z()` 已留好，接入侧面相机或深度即可替换。预览结果里会标注 `other_cup_source: demo_profile`。
- **"人手握住的瓶子"**：COCO 没有手这个类别，所以用"瓶子框与略放大的人框相交"近似判断。
- **"鱼头"在哪一端**：纯视觉无法确定，默认长边正向一端，需要用户或 VLM 指定时用 `head_sign`。
- **真实机械臂尚未跑过这两个场景**，目前验证的是单元测试和 FakeArm 预览。

## 方案与技术路线

```
语音 / 文字指令
      │
      ▼
 LA  语言与规划   GPT 视觉模型，只选择"技能 + 目标编号"，不输出坐标
      │
      ▼
 VA  视觉感知     YOLOX 识别 + 背景差分 + 单应性标定（像素 → 机械臂基座 XY，含高度修正）
      │
      ▼
 RA  技能与执行   手写技能 pick / place / handover / point / toast / face_target
      │
      ▼
 SafeArm 安全层   急停文件 · 工作空间 · 速度上限
      │
      ▼
 CartesianArm（4 自由度 IK）→ MotionController（梯形速度轨迹）→ 关节驱动
```

几个设计取舍：

- **模型不碰坐标**：模型只在候选物体编号里选，坐标来自标定后的视觉，误差可控、可复现。
- **纯上位机控制**：不使用达妙开发板，上位机通过 Linux SocketCAN 直接驱动 RS05，通过 RS485 驱动 IM6014，少一层固件。
- **网页与电机隔离**：网页服务只用 `FakeArm`，真机控制是独立进程，网页出问题不会动电机。
- **本地先拦截**："停止"、"取消"、急停等指令在本地用规则处理，不等模型响应。
- **一切可离线测试**：协议编解码、运动学、安全层、场景逻辑都有无硬件单元测试。

关节配置：J1 底座偏航为宇树 IM6014（RS485）；J2、J3、J4 和夹爪为 4 台灵足 RS05（CAN 1 Mbps，CSP 位置模式）。

## 目录说明

| 路径 | 作用 |
|---|---|
| `hackflow/app.py` | FastAPI 网页服务：实时画面、编号标注、指令 → 规划 → 预览 |
| `hackflow/plan.py` | LA：构造提示词，请求 VLM 返回 JSON 计划，校验，错误时重试一次 |
| `hackflow/vlm.py` | OpenAI 兼容的视觉对话调用 |
| `hackflow/dialogue.py` | 短时对话记忆、本地停止/取消识别、意图分类、场景关键词路由 |
| `hackflow/assisted.py` | 对 GPT 单个无编号提议做本地视觉复核 |
| `hackflow/perception.py` | VA：背景差分与物体编号标注 |
| `hackflow/local_detect.py` | 本地 YOLOX（COCO，中文类别名） |
| `hackflow/calibration.py` | 单应性标定，像素到机械臂 XY，含物体高度修正 |
| `hackflow/camera.py`, `mvs_camera.py`, `mvs_sdk/` | 相机来源统一接口与海康 MVS 适配 |
| `hackflow/skills.py` | RA：手写技能，含碰杯与鱼头对准 |
| `hackflow/scenarios.py` | 两个整活场景的纯函数与预览规划 |
| `hackflow/safety.py` | 工作空间、速度上限、急停文件 |
| `hackflow/arm.py` | 臂接口：`Arm`、`CartesianArm`、`HybridJointArm`、`FakeArm`、`SafeArm` |
| `hackflow/kinematics.py` | A6 四自由度正逆运动学 |
| `hackflow/motion.py` | 梯形速度关节轨迹控制器 |
| `hackflow/socketcan_arm.py` | 4 路 RS05 的 SocketCAN 驱动 |
| `hackflow/rs05_protocol.py` | RS05 私有协议编解码 |
| `hackflow/im6014_protocol.py` | IM6014 RS485 协议编解码 |
| `hackflow/simulation.py`, `sim/` | MuJoCo 仿真与监视端 |
| `scripts/` | CAN 启动、RS05 探测与单电机微动、服务启动脚本、systemd 单元 |
| `tests/` | 单元测试，全部无需硬件 |
| `docs/ALGORITHMS.md`, `docs/HARDWARE.md` | 算法说明与硬件说明 |
| `docs/REPORT.md` | 阶段报告 |

## 快速开始

```bash
python3 -m venv .venv-linux
.venv-linux/bin/pip install -r requirements.txt
echo 'OPENAI_API_KEY=你的密钥' > .env   # .env 已被 git 忽略
scripts/run.sh         # 网页服务，默认 http://localhost:8000
```

运行测试：

```bash
.venv-linux/bin/python -m unittest discover -s tests
```

接真实电机前先拉起 CAN：

```bash
sudo scripts/can_up.sh
.venv-linux/bin/python scripts/probe_rs05.py   # 探测
.venv-linux/bin/python scripts/rs05_nudge.py   # 单电机小幅微动
```

急停：在仓库根目录创建 `STOP` 文件，所有运动命令会立即拒绝。

可选配置（`config/default.json`，不写则用默认值）：

```json
"scenarios": {
  "toast": {"margin_mm": 25, "max_step_mm": 15, "ticks": 12, "max_missing": 3,
            "approach_mm": 60, "demo_other_cup_mm": [140, 120, 90, 60]},
  "face_target": {"max_tool_rad": 1.57}
}
```

## 进度

### 已完成

- 视觉：YOLOX 本地识别、背景差分、单应性标定、编号标注
- 规划：VLM 规划与校验、本地停止/取消、意图分类、多物品顺序递送
- 技能：pick / place / handover / point，以及碰杯和鱼头对准
- 安全：工作空间、速度上限、急停文件，所有运动统一经过 `SafeArm`
- 驱动：RS05 与 IM6014 协议编解码、SocketCAN 驱动、4 自由度 IK、梯形轨迹
- Linux 适配：CAN 启动脚本、海康相机、网页服务脚本与 systemd 单元
- 网页端与 MuJoCo 监视端
- 单机验证：1 台 RS05（can3，id 1）两次 ±0.1 rad 微动，往返误差约 0.001 rad，无故障位，母线电压 24.07 V
- 单元测试 145 项通过（1 项跳过），无需硬件

### 尚未完成

- 4 台 RS05 联动：can0 到 can2 上的电机目前无应答，原因待查（接线、共地、终端电阻、电机 id 或通道映射）
- 配置里的电机通道映射与实测不一致，需要统一
- RS05 协议里的速度与力矩量程（±50 rad/s、±5.5 Nm）与厂商头文件（33 rad/s、17 Nm）不一致，需对照手册确认
- IM6014 底座偏航电机尚未接入，整臂联调未做
- 两个整活场景尚未在真机上运行，当前只有预览与单元测试
- 对方杯口高度需要侧面相机或深度相机，现用演示曲线代替
- 手部检测需要专用模型，现用"瓶子与人重叠"近似
- 真机抓取成功率与标定精度尚未做系统测试

## 许可

课程与比赛演示项目，暂未指定许可证。
