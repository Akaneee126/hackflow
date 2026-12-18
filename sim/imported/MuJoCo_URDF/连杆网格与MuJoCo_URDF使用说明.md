# A6_4Axis_PLA_Basic 按连杆分组网格与 MuJoCo / URDF 导出说明

> 适用模型：`A6_4Axis_PLA_Basic`（4 轴桌面机械臂 + 同轴电动平行夹爪，J1 宇树 IM6014 + J2/J3/J4/夹爪 4×灵足 RS05）  
> 几何来源：与 `A6_4Axis_PLA_Basic.SLDASM` / `A6_4Axis_PLA_Basic.step`（41 个装配组件 / 42 个 B-Rep 实体）完全一致

---

## 1. 目录结构

```text
MuJoCo_URDF/
├── meshes/
│   ├── base_link.stl                # G0：底座与 J1 电机外壳（16 组件 / 17 实体）
│   ├── shoulder_link.stl            # G1：肩部与 J2 电机（4 组件 / 4 实体）
│   ├── upper_arm_link.stl           # G2：上臂与 J3 电机（6 组件 / 6 实体）
│   ├── forearm_link.stl             # G3：前臂与 J4 电机（5 组件 / 5 实体）
│   ├── wrist_gripper.stl            # G4：腕部与夹爪壳体及驱动电机（5 组件 / 5 实体）
│   ├── pinion.stl                   # G5：22T M1.75 主动驱动齿轮（1 组件 / 1 实体）
│   ├── jaw0.stl                     # G6：下/左活动夹爪手指 + 锯齿垫（2 组件 / 2 实体）
│   └── jaw1.stl                     # G7：上/右活动夹爪手指 + 锯齿垫（2 组件 / 2 实体）
├── A6_4Axis_PLA_Basic.xml           # MuJoCo MJCF 机械臂装配模型
├── scene.xml                        # 带桌面、光照与默认视角的 MuJoCo 完整场景
├── A6_4Axis_PLA_Basic.urdf          # 标准按连杆分组 URDF（含 mimic 夹爪耦合）
├── mesh_manifest.json               # 机读清单（组件归属、包围盒、关节枢轴、变换矩阵与惯量）
├── export_verify_preview.png        # 三姿态分色对齐校验渲染图
└── 连杆网格与MuJoCo_URDF使用说明.md  # 本文档
```

---

## 2. 42 个实体到 8 组活动连杆的精确映射

原总装 STEP 含 **41 个装配组件、42 个实体**（其中 `TM02_IM6014` 内部包含 2 个实体，其余 40 个组件各为 1 个实体）。导出时已严格划分为 8 个互不重叠的刚体组（总计 `17 + 4 + 6 + 5 + 5 + 1 + 2 + 2 = 42` 个实体，无漏件、无重复）：

| 组号 | STL 文件 | URDF / MJCF 连杆名 | 组件 / 实体数 | 三角面数 | 文件大小 | 包含组件明细 |
|---|---|---|---:|---:|---:|---|
| G0 | `meshes/base_link.stl` | `base_link` | 16 / 17 | 153,432 | 7.67 MB | `Base (B00_Hub2)`、`BaseCap (B04_BaseCap)`、`J1 (TM02_IM6014, 2 实体)`、`Leg0~5 (6×B01_Leg2)`、`Foot0~5 (6×B02_Foot)`、`Guard1 (C02_IMguard)` |
| G1 | `meshes/shoulder_link.stl` | `shoulder_link` | 4 / 4 | 72,758 | 3.64 MB | `Shoulder (A01_Shoulder)`、`Clamp-S (A03_Cap)`、`J2 (TM01_RS05)`、`Guard2 (C01_RSguard)` |
| G2 | `meshes/upper_arm_link.stl` | `upper_arm_link` | 6 / 6 | 88,502 | 4.42 MB | `Upper (A02_Upper)`、`Clamp-E (A03_Cap)`、`J3 (TM01_RS05)`、`Guard3 (C01_RSguard)`、`Clip0~1 (2×C03_Clip)` |
| G3 | `meshes/forearm_link.stl` | `forearm_link` | 5 / 5 | 85,376 | 4.27 MB | `Forearm (A04_Forearm)`、`J4 (TM01_RS05)`、`Guard4 (C01_RSguard)`、`Clip2~3 (2×C03_Clip)` |
| G4 | `meshes/wrist_gripper.stl` | `wrist_gripper` | 5 / 5 | 84,694 | 4.23 MB | `Wrist (A06_Wrist)`、`GripDrive (TM01_RS05)`、`Guide (G01_Guide)`、`Shield (G05_Shield)`、`GuardG (C01_RSguard)` |
| G5 | `meshes/pinion.stl` | `pinion_link` | 1 / 1 | 6,544 | 0.33 MB | `Pinion (G02_Pinion)` |
| G6 | `meshes/jaw0.stl` | `jaw0_link` | 2 / 2 | 3,440 | 0.17 MB | `Rack0 (G03_JawRack)`、`Pad0 (G04_Pad)` |
| G7 | `meshes/jaw1.stl` | `jaw1_link` | 2 / 2 | 3,440 | 0.17 MB | `Rack1 (G03_JawRack)`、`Pad1 (G04_Pad)` |

> **说明**：为避免活动部件重叠，`wrist_gripper.stl` 仅包含随 J4 整体滚转的腕部与夹爪壳体/电机（G4），主动齿轮（`pinion.stl`，G5）与两根平行手指（`jaw0.stl` / `jaw1.stl`，G6 / G7）分别独立导出。如外部仿真不需要展示齿轮自转，可将 `pinion.stl` 刚性附着于 `wrist_gripper`。

---

## 3. STL 网格坐标系与坐标变换

### 3.1 STL 统一坐标系（所有 8 个文件完全一致）

全部 8 个 STL 网格均保留**同一 CAD 装配世界坐标系**与**当前 CAD 装配位置**，可直接原地叠加重合为完整总装：

- **格式与单位**：二进制 STL，单位 **毫米（`mm`）**
- **坐标轴约定**（SolidWorks / STEP 右手系，**Y-Up**）：
  - **原点 `(0, 0, 0)`**：底座中心轴线与主毂底面参考面交点
  - **桌面支撑平面**：`Y = -12.0 mm`（6 只脚垫底面齐平位于该平面）
  - **`+X`**：前向（前臂与夹爪总体朝向）
  - **`+Y`**：竖直向上（J1 底座回转轴方向）
  - **`+Z`**：侧向（J2 肩部俯仰、J3 肘部俯仰旋转轴方向）
- **当前 CAD 装配姿态**：
  - 上臂角 $\alpha = 112^\circ$（相对 `+Y` 向 `-X` 后倾 $22^\circ$）
  - 前臂角 $\beta = 10^\circ$（相对 `+X` 上仰 $10^\circ$）
  - 腕部滚转 $\gamma = 0^\circ$
  - 夹爪标称净开口 `56.0 mm`

### 3.2 各 STL 在 CAD 装配系中的包围盒（mm）

| 网格 | X 范围 (mm) | Y 范围 (mm) | Z 范围 (mm) |
|---|---|---|---|
| `base_link.stl` | `[-256.500, 256.500]` | `[-12.000, 65.800]` | `[-224.344, 224.344]` |
| `shoulder_link.stl` | `[-39.500, 39.500]` | `[62.800, 147.000]` | `[-41.000, 29.000]` |
| `upper_arm_link.stl` | `[-91.806, 25.493]` | `[92.507, 272.163]` | `[-21.000, 26.000]` |
| `forearm_link.stl` | `[-76.069, 97.893]` | `[217.689, 291.133]` | `[3.156, 53.844]` |
| `wrist_gripper.stl` | `[88.265, 178.539]` | `[224.459, 334.951]` | `[-5.500, 62.500]` |
| `pinion.stl` | `[146.885, 168.748]` | `[258.695, 301.880]` | `[7.642, 49.358]` |
| `jaw0.stl` | `[151.757, 227.844]` | `[234.126, 299.928]` | `[18.000, 54.700]` |
| `jaw1.stl` | `[147.068, 215.527]` | `[260.716, 329.688]` | `[2.300, 39.000]` |
| **整机合并包围盒** | **`[-256.500, 256.500]`** | **`[-12.000, 334.951]`** | **`[-224.344, 224.344]`** |

### 3.3 CAD 装配系（mm, Y-Up）→ MuJoCo / URDF 世界系（m, Z-Up）

$$X_{\text{mj}} = 0.001\,X_{\text{cad}},\qquad Y_{\text{mj}} = -0.001\,Z_{\text{cad}},\qquad Z_{\text{mj}} = 0.001\,(Y_{\text{cad}} + 12.0)$$

- 缩放：`scale = [0.001, 0.001, 0.001]`
- 旋转矩阵：绕 X 轴旋转 $+90^\circ$（`R_x(+pi/2)`）
  - MuJoCo 四元数（`w x y z`）：`0.7071068 0.7071068 0 0`
  - URDF 固定轴欧拉角（`r p y`, rad）：`1.5707963 0 0`
- 平移（m）：`[0, 0, 0.012]`（变换后 6 只脚垫底面准确落在桌面 `Z = 0.000 m`）

---

## 4. 关节树、枢轴坐标与动力学参数

### 4.1 关节定义（零位 `q = 0` vs 当前 CAD 装配姿态）

`A6_4Axis_PLA_Basic.xml` 与 `A6_4Axis_PLA_Basic.urdf` 以**标准零位**（上臂竖直 `+Z`、前臂与夹爪水平 `+X`、开口 `56 mm`）作为 `q = 0`，并通过各连杆视觉/碰撞几何的精确局部变换直接引用上述 CAD 装配系 STL：

| 关节名 | 类型 | 父连杆 → 子连杆 | 零位相对偏置 `pos` (m) | 零位关节轴 `axis` | 行程范围 | 当前 CAD 姿态枢轴坐标 (CAD mm) |
|---|---|---|---|---|---|---|
| `j1_yaw` | `hinge` / `revolute` | `base_link` → `shoulder_link` | `[0, 0, 0.0748]` | `[0, 0, 1]` | `[-2.97, 2.97]` rad | `[0.0, 62.8, 0.0]` |
| `j2_shoulder` | `hinge` / `revolute` | `shoulder_link` → `upper_arm_link` | `[0, -0.0030, 0.0552]` | `[0, -1, 0]` | `[-1.57, 1.57]` rad | `[0.0, 118.0, 3.0]` |
| `j3_elbow` | `hinge` / `revolute` | `upper_arm_link` → `forearm_link` | `[0, -0.0200, 0.1350]` | `[0, -1, 0]` | `[-2.09, 2.09]` rad | `[-50.5719, 243.1698, 23.0]` |
| `j4_roll` | `hinge` / `revolute` | `forearm_link` → `wrist_gripper` | `[0.1460, -0.0055, 0]` | `[1, 0, 0]` | `[-2.97, 2.97]` rad | `[93.2100, 268.5225, 28.5]` |
| `grip_pinion` | `hinge` / `revolute` | `wrist_gripper` → `pinion_link` | `[0.0620, 0, 0]` | `[1, 0, 0]` | `[-0.6753, 0.6234]` rad | `[154.2681, 279.2886, 28.5]` |
| `jaw0_slide` | `slide` / `prismatic` | `wrist_gripper` → `jaw0_link` | `[0.0620, 0, -0.0370]` | `[0, 0, -1]` | `[-0.0130, 0.0120]` m | `[160.6931, 242.8508, 28.5]` |
| `jaw1_slide` | `slide` / `prismatic` | `wrist_gripper` → `jaw1_link` | `[0.0620, 0, +0.0370]` | `[0, 0, +1]` | `[-0.0130, 0.0120]` m | `[147.8431, 315.7265, 28.5]` |

- **夹爪齿轮-齿条耦合**：`jaw0_link` 与 `jaw1_link` 均直接挂接在 `wrist_gripper` 下做平行滑动（不随 `pinion_link` 旋转），并通过齿轮节圆半径 $R_p = 0.01925\text{ m}$ 耦合至 `grip_pinion`：
  $$\Delta z_{\text{jaw0}} = \Delta z_{\text{jaw1}} = 0.01925 \cdot q_{\text{pinion}},\qquad W(q_{\text{pinion}}) = 0.056 + 0.0385\,q_{\text{pinion}}\text{ (m)}$$
  对应行程 `30.0 mm`（全闭，`q = -0.6753 rad`）至 `80.0 mm`（全开，`q = +0.6234 rad`）。
- **末端夹持中心（TCP）**：位于 `wrist_gripper` 局部 `[0.1105, 0, 0] m`（相对 `grip_pinion` 沿 `+X` 偏移 `+0.0485 m`），在 MJCF 中定义为 `tcp_site`，在 URDF 中定义为 `tcp_link`。
- **内置关键帧（`A6_4Axis_PLA_Basic.xml`）**：
  - `zero`：`qpos = [0, 0, 0, 0, 0, 0, 0]`（标准零位）
  - `cad_nominal`：`qpos = [0, 0.38397244, -0.20943951, 0, 0, 0, 0]`（`j2 = +22°`, `j3 = -12°`，严格还原当前 CAD 装配姿态）

### 4.2 零位连杆局部系下的精确惯性参数（35% 填充 PLA，等效密度 0.70 g/cm³）

> 以下质量、质心 `ipos` 与惯性张量 `fullinertia`（MuJoCo 顺序：`Ixx Iyy Izz Ixy Ixz Iyz`，单位 `kg·m²`）均已在**零位连杆局部系**下通过 B-Rep 实体精确积分获得，并直接写入 `A6_4Axis_PLA_Basic.xml` 与 `A6_4Axis_PLA_Basic.urdf`（整机总重 `1.8897 kg`）。

| 连杆名 | 质量 (kg) | 局部质心 `ipos` (m) | `fullinertia` (`Ixx, Iyy, Izz, Ixy, Ixz, Iyz`, `kg·m²`) |
|---|---:|---|---|
| `base_link` | `0.855431` | `[0.000971, 0.000175, 0.034165]` | `3.159390e-03, 3.133480e-03, 5.625059e-03, 1.517352e-05, 1.302297e-05, 3.258620e-06` |
| `shoulder_link` | `0.237011` | `[0.000000, 0.017027, 0.050313]` | `1.206017e-04, 1.188762e-04, 8.203544e-05, 1.476498e-09, -5.731927e-09, -1.669647e-05` |
| `upper_arm_link` | `0.244660` | `[-0.000276, 0.000684, 0.122036]` | `3.753267e-04, 3.841500e-04, 7.667366e-05, -4.617825e-07, -4.225116e-06, -1.940847e-05` |
| `forearm_link` | `0.234193` | `[0.111199, -0.005494, 0.000278]` | `6.255537e-05, 3.121311e-04, 3.067426e-04, 1.725263e-07, 4.317404e-06, -5.863997e-09` |
| `wrist_gripper` | `0.282520` | `[0.039949, -0.000043, -0.000013]` | `1.659819e-04, 1.974199e-04, 1.596278e-04, 7.040507e-09, 5.548237e-08, 8.299693e-07` |
| `pinion_link` | `0.008089` | `[0.003390, 0.000000, 0.000000]` | `1.589090e-06, 9.535296e-07, 9.535296e-07, 0, 0, 0` |
| `jaw0_link` | `0.013898` | `[0.030456, -0.007893, 0.005794]` | `4.238205e-06, 7.203426e-06, 6.446805e-06, -1.978127e-06, 1.590843e-06, 1.018554e-06` |
| `jaw1_link` | `0.013898` | `[0.030456, 0.007893, -0.005794]` | `4.238205e-06, 7.203426e-06, 6.446805e-06, 1.978127e-06, -1.590843e-06, 1.018554e-06` |

### 4.3 若在自定义模型中直接复用 CAD 装配系 STL 的局部挂载变换

每个连杆在零位体坐标系下挂载 `meshes/*.stl`（配合 `scale="0.001 0.001 0.001"`）所需的局部变换如下（亦完整记录于 `mesh_manifest.json`）：

| 连杆名 | STL 文件 | `pos` (m) | MuJoCo `quat` (`w x y z`) | URDF `rpy` (`r p y`, rad) |
|---|---|---|---|---|
| `base_link` | `meshes/base_link.stl` | `[0.000000, 0.000000, 0.012000]` | `0.7071068 0.7071068 0 0` | `1.570796 0.000000 0.000000` |
| `shoulder_link` | `meshes/shoulder_link.stl` | `[0.000000, 0.000000, -0.062800]` | `0.7071068 0.7071068 0 0` | `1.570796 0.000000 0.000000` |
| `upper_arm_link` | `meshes/upper_arm_link.stl` | `[-0.044204, 0.003000, -0.109408]` | `0.6941152 0.6941152 0.1349223 -0.1349223` | `1.570796 0.383972 0.000000` |
| `forearm_link` | `meshes/forearm_link.stl` | `[0.007578, 0.023000, -0.248257]` | `0.7044160 0.7044160 0.0616284 -0.0616284` | `1.570796 0.174533 0.000000` |
| `wrist_gripper` | `meshes/wrist_gripper.stl` | `[-0.138422, 0.028500, -0.248257]` | `0.7044160 0.7044160 0.0616284 -0.0616284` | `1.570796 0.174533 0.000000` |
| `pinion_link` | `meshes/pinion.stl` | `[-0.200422, 0.028500, -0.248257]` | `0.7044160 0.7044160 0.0616284 -0.0616284` | `1.570796 0.174533 0.000000` |
| `jaw0_link` | `meshes/jaw0.stl` | `[-0.200422, 0.028500, -0.211257]` | `0.7044160 0.7044160 0.0616284 -0.0616284` | `1.570796 0.174533 0.000000` |
| `jaw1_link` | `meshes/jaw1.stl` | `[-0.200422, 0.028500, -0.285257]` | `0.7044160 0.7044160 0.0616284 -0.0616284` | `1.570796 0.174533 0.000000` |

---

## 5. 快速加载示例

### MuJoCo（Python / 交互式查看器）

```bash
# 直接在 MuJoCo Viewer 中打开完整场景
python -m mujoco.viewer --mjcf=scene.xml
```

```python
import mujoco

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)

# 切换到与原始 CAD 总装完全重合的标称姿态（或将 key_id 设为 0 使用标准零位）
key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "cad_nominal")
mujoco.mj_resetDataKeyframe(model, data, key_id)
mujoco.mj_forward(model, data)
```

> **提示**：`A6_4Axis_PLA_Basic.xml` 默认将 `base_link` 固定在桌面 `Z = 0`；如需开展桌面抗倾倒动力学测试，取消 `base_link` 下 `<freejoint name="base_free"/>` 注释即可（模型已内置 6 只脚垫圆柱碰撞体 `foot_pad_0..5`）。

---

## 6. 独立校验摘要

| 校验项 | 结果 |
|---|---|
| 实体覆盖完整性 | 41 组件 / 42 实体完全无遗漏、无重叠分区 |
| 整机包围盒对比 SolidWorks 总装 | `X=[-256.500, 256.500], Y=[-12.000, 334.951], Z=[-224.344, 224.344] mm`（误差 `< 0.01 mm`） |
| MJCF vs URDF 正运动学一致性（3 姿态） | 最大位置误差 `0.0000 μm`，最大旋转误差 `6.88e-07` |
| 底座桌面贴合精度 | `base_Z_min = 0.000 mm` |
| 夹爪开合行程校验 | 零位/标称 `56.00 mm`，全闭 `30.00 mm`，全开 `80.00 mm` |
| 惯性张量正定性与对称性 | 全部 8 个刚体惯性张量严格正定并满足三角不等式，`jaw0`/`jaw1` 严格镜像对称 |

![三姿态分色校验渲染图](export_verify_preview.png)
