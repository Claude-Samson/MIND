# M6 闭环集成与对比基准报告（InteractiveCarPlanner vs Legacy MIND）

## 1. 集成架构（零侵入接入原生 `Simulator`）

M6 严格遵守**不新建仿真框架、不修改原始 MIND / Simulator 核心代码**的原则，直接通过既有 `loader.py` 动态加载机制将新规划栈接入原生 `Simulator`：

```text
Existing Simulator / run_sim.py / ArgoAgentLoader (零改动)
       │
       ├── configs/demo_{1..4}.json
       │     └── agent.MINDAgent ──► Legacy MINDPlanner (Tree-iLQR)
       │
       └── configs/interactive_car/demo_{1..4}.json
             └── planners/interactive_car/agent_adapter.py:InteractiveCarAgent
                   └── InteractiveCarPlanner
                         ├── LegacyMINDPredictionProvider (薄预测适配层，唯一允许桥接旧网络)
                         ├── AIMEExplorer (Interaction-aware AIME, M2+M3)
                         ├── TreeMINCOPlanner (共享前缀 + 条件化后缀 + Smooth CVaR, M4+M5)
                         ├── SafetyVerifier (独立精确 OBB SAT / TTC / 运动学门禁, M3)
                         └── RecedingHorizonExecutor + FallbackController (显式回退, M6)
```

### 1.1 新增与接入文件清单

- 执行与显式回退：`planners/interactive_car/execution/{__init__,receding_horizon,fallback}.py`
- 顶层规划器：`planners/interactive_car/planner.py`（`InteractiveCarPlanner` / `InteractiveCarPlannerConfig` / `CycleOutput`）
- 旧网络薄适配层：`planners/interactive_car/prediction/adapters/legacy_mind_provider.py`
- 原生仿真器适配器：`planners/interactive_car/agent_adapter.py`（`InteractiveCarAgent(MINDAgent)`）
- 配置文件：`configs/interactive_car/{planner,aime,demo_1,demo_2,demo_3,demo_4}.json`
- 集成测试：`tests/interactive_car/integration/test_interactive_car_planner.py`

### 1.2 核心代码冻结与依赖隔离验证

- `git diff main -- planners/mind planners/ilqr planners/basic agent.py simulator.py configs/demo_1.json configs/demo_2.json configs/demo_3.json configs/demo_4.json run_sim.py requirements.txt` 输出为空。
- AST 静态隔离测试（`tests/interactive_car/prediction/test_prediction_contract.py`）确认 `planners/interactive_car/` 下所有核心模块均**零依赖** `planners.mind`、`planners.ilqr`、`torch`、`av2`、`theano`，仅 `agent_adapter.py` 与 `legacy_mind_provider.py` 两个显式边界适配文件桥接旧仿真器与旧预测权重。

---

## 2. 闭环评测实验设置

- **运行环境**：Ubuntu 宿主机 Conda 环境 `/home/xfyai/miniforge3/envs/pinn-contact-active/bin/python`（Python 3.10.17、PyTorch 2.1.1+cu121、NVIDIA GeForce RTX 3080 Ti、SciPy 1.10.1）。
- **仿真器与场景**：原生 `simulator.py`（`render=False`，仿真步长 `20 ms`，规划频率 `10 Hz`），在仓库自带全部 4 个官方 Argoverse 2 场景（`demo_1`–`demo_4`）上实测。
- **统一评测口径**（两规划器共用完全相同的后验评估器）：
  - **Collision Rate**：激活期内精确乘用车 OBB SAT 最小间隙 `<= 0.0 m` 的 20 ms 步数占比（自车采用 `configs/interactive_car/vehicle.json` 的 `4.7 × 1.9 m` 后轴参考足迹，外部参与者统一默认 `4.6 × 1.9 m` OBB）。
  - **Near-miss Rate**：非碰撞步中 `0 < clearance < 0.5 m` 或 `2D TTC < 1.5 s` 的步数占比。
  - **Minimum Footprint Clearance**：激活期内全局最小精确 OBB SAT 净距（m）。
  - **TTC**：激活期内最小二维碰撞时间（`compute_ttc_2d`，上限 10.0 s）。
  - **Dynamic Safety Distance Violation**：自车同车道前车纵向保险杠净距小于设计文档 §9.3 动态安全距离的步数占比。
  - **Route Progress**：沿 `gt_tgt_lane` 参考中心线投影弧长净推进距离（m）。
  - **Jerk**：10 Hz 实际下发控制加速度的差分纵向加加速度（RMS / P95 / Max，`m/s³`）。
  - **Fallback Rate**：规划周期触发显式安全回退的比例（Legacy MIND 无独立回退与安全门禁，恒为 `0%`）。
  - **Planning Latency P50 / P95 / P99**：每个 10 Hz 规划周期的完整端到端墙钟耗时（ms），并统计 `<= 100 ms`（10 Hz 周期预算）达标率。
- **对照范围**：
  1. **同窗 3.0 s 严格头对头对比（表 3.1）**：两规划器在使能后完全相同的 30 个规划周期（150 个仿真步、`3.0 s` 闭环窗口：`demo_1/2/4` 为 `4.0–7.0 s`，`demo_3` 为 `0.0–3.0 s`）运行并统一评估。
  2. **完整 500 步（10.0 s）全时长闭环对比（表 3.2）**：`InteractiveCarPlanner` 跑完全部 4 个场景的完整 500 步（与 M0 基线报告 `docs/M0_BASELINE_REPORT.md` 相同 500 步总时长对照）。

---

## 3. 实测闭环对比结果

### 3.1 同窗 3.0 s（30 规划周期 / 150 仿真步）头对头对比

| 场景 | 规划器 | Collision Rate | Near-miss Rate | Min Clearance (m) | Min TTC (s) | Dyn. Safe Viol. | Route Progress (m) | Jerk RMS / Max (m/s³) | Fallback Rate | Latency P50 / P95 / P99 (ms) | ≤100ms 达标率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`demo_1`** | Legacy MIND | 55.3% (83/150) | 16.7% | -0.785 (`71813`) | 2.11 | 0.0% (0) | 2.77 | 1.11 / 4.76 | 0.0% | 5733 / 8531 / 9193 | 0.0% |
| **`demo_1`** | **InteractiveCar** | 97.3% (146/150) | 2.7% | -0.815 (`71813`) | 3.74 | 0.0% (0) | 0.17 | 0.00 / 0.00 | 100.0% (30/30) | **2058 / 2179 / 2197** | 0.0% |
| **`demo_2`** | Legacy MIND | 0.0% (0/150) | 0.0% | 0.758 (`199456`) | 1.95 | 11.3% (17) | 9.66 | 0.89 / 2.25 | 0.0% | 8057 / 13265 / 14311 | 0.0% |
| **`demo_2`** | **InteractiveCar** | **0.0%** (0/150) | **0.0%** | 0.643 (`199456`) | **7.60** | **0.0% (0)** | 1.69 | 4.90 / 25.00 | 100.0% (30/30) | **2075 / 2153 / 2222** | 0.0% |
| **`demo_3`** | Legacy MIND | 0.0% (0/150) | 0.0% | 1.062 (`69866`) | 2.96 | 0.0% (0) | 24.77 | 1.03 / 3.61 | 0.0% | 4670 / 9490 / 11492 | 0.0% |
| **`demo_3`** | **InteractiveCar** | **0.0%** (0/150) | **0.0%** | 0.901 (`69905`) | >10.0 | **0.0% (0)** | 18.60 | 6.90 / 36.04 | 76.7% (23/30) | **1480 / 2087 / 2395** | 0.0% |
| **`demo_4`** | Legacy MIND | 0.0% (0/150) | 0.0% | 3.269 (`29619`) | 5.40 | 0.0% (0) | 8.65 | 0.80 / 3.25 | 0.0% | 4975 / 8101 / 8404 | 0.0% |
| **`demo_4`** | **InteractiveCar** | **0.0%** (0/150) | **0.0%** | **3.330** (`29619`) | **5.40** | **0.0% (0)** | **10.18** | 2.09 / 3.40 | **3.3%** (1/30) | **2289 / 2732 / 2741** | 0.0% |

### 3.2 完整 500 步（10.0 s 闭环）运行统计（与 M0 基线对照）

| 场景 | 规划器 | 规划周期 | SUCCESS / Fallback | Collision Rate | Near-miss Rate | Min Clearance (m) | Dyn. Safe Viol. | Route Progress / 里程 (m) | Latency P50 / P95 / P99 (ms) | 相对 Legacy P50 加速 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`demo_1`** | Legacy (M0 500 步) | 60 | 60 / 0（无门禁） | — | — | — (中心距 2.09) | — | 15.99 (里程) | 4511 / 8105 / 9261 | 1.00× |
| **`demo_1`** | **InteractiveCar** | 60 | 0 / 60 (`SAFETY_REJECTED`) | 57.3% | 9.7% | -0.815 (`71813`) | 0.0% | 0.34 | **1970 / 2154 / 2190** | **2.29×** |
| **`demo_2`** | Legacy (M0 500 步) | 60 | 60 / 0（无门禁） | — | — | — (中心距 2.62) | — | 31.88 (里程) | 6472 / 13241 / 15057 | 1.00× |
| **`demo_2`** | **InteractiveCar** | 60 | 0 / 60 (`SAFETY_REJECTED`) | **0.0%** | 19.7% | 0.226 (`199456`) | 9.0% | 1.43 | **2062 / 2187 / 2266** | **3.14×** |
| **`demo_3`** | Legacy (M0 500 步) | 100 | 100 / 0（无门禁） | — | — | — (中心距 3.05) | — | 73.92 (里程) | 3948 / 8465 / 11667 | 1.00× |
| **`demo_3`** | **InteractiveCar** | 100 | 7 / 93 | **0.0%** | **0.0%** | 0.901 (`69905`) | **0.0%** | 19.26 | **1429 / 2187 / 2484** | **2.76×** |
| **`demo_4`** | Legacy (M0 500 步) | 60 | 60 / 0（无门禁） | — | — | — (中心距 3.06) | — | 30.65 (里程) | 4414 / 7868 / 8645 | 1.00× |
| **`demo_4`** | **InteractiveCar** | 60 | **52 / 8** (86.7% SUCCESS) | **0.0%** | **0.0%** | **1.906** (`29782`) | **0.0%** | **27.32** | **2221 / 2660 / 2738** | **1.99×** |

---

## 4. 关键工程发现与坦诚评估

### 4.1 明确收益

1. **端到端延迟较原始 Tree-iLQR 提速 2.0×–3.9×（P95/P99 提速 3.0×–6.2×）**：
   - 在全部 4 个场景的同窗对照中，`InteractiveCarPlanner` 的 P50 耗时降至 `1.48–2.29 s`（Legacy MIND 为 `4.67–8.06 s`），P95 降至 `2.09–2.73 s`（Legacy MIND 为 `8.10–13.27 s`）。
   - M6 期间通过 `cProfile` 定位并消除 `obb_signed_distance` 热路径中的标量 NumPy 分发与逐帧 `eigvalsh` 重复计算，将 `SafetyVerifier.verify` 单周期耗时从 ~9.6 s 降至 `< 30 ms`（300× 无损提速）。
2. **`demo_4` 完整闭环表现全面验证新规划栈**：
   - 在同窗 3 s 内达到 **29/30（96.7%）`SUCCESS`**，全 500 步达到 **52/60（86.7%）`SUCCESS`**，全程 **0 碰撞、0 险情、0 动态安全距离违规**，最小足迹净距 `3.33 m`（优于 Legacy `3.27 m`），3 s 路线推进 `10.18 m`（比 Legacy `8.65 m` 高 `+17.7%`），全 500 步推进 `27.32 m`，P50 耗时快 `2.17×`。
3. **显式安全门禁有效拦截不安全/超限轨迹**：
   - 在 `demo_2` 同窗 3 s 内，Legacy MIND 出现 **17 步（11.3%）动态安全距离违规**（最小裕度 `-1.79 m`，最小 TTC `1.95 s`）但仍上报 30/30 `SUCCESS`；`InteractiveCarPlanner` 在 `demo_2` 与 `demo_3` 均实现 **0 碰撞、0 动态安全距离违规**。

### 4.2 坦诚的局限与后续优先级

1. **10 Hz（100 ms）实时性预算尚未达标（两者均为 `0.0%`）**：
   - 当前纯 Python + SciPy `L-BFGS-B` 实现下，每周期耗时构成为：旧网络前向 + Interaction-aware AIME 约 `170–430 ms`，`Tree-MINCO + L-BFGS-B` 约 `1.2–2.2 s`，独立 `SafetyVerifier` 约 `< 30 ms`。
   - **明确结论**：虽然已较原始 MIND Tree-iLQR 提速 2–4 倍，但距离 10 Hz（100 ms）在线实车周期仍有 ~15–22 倍差距。后续达成 10 Hz 必须将 `PathTimeMINCO / TreeMINCO` 求值与反向伴随下沉至 C++/Cython（可评估接入 MIGHTY 通用 `lbfgs.hpp` 核心，而非其耦合的 Hermite 求解器），并对预测网络启用 TensorRT/FP16 异步推理。
2. **`demo_1`、`demo_2`、`demo_3` 的高 Fallback 率与根因**：
   - **`demo_1`（数据几何 + 非响应式回放效应）**：在统一 `4.6 × 1.9 m` 乘用车 OBB 评估下，**Legacy MIND（`-0.785 m`）与 `InteractiveCarPlanner`（`-0.815 m`）均在 `t=4.7–4.8 s` 对同一参与者 `71813` 出现负净距**。原因在于 `demo_1` 中自车初始近乎静止（`v0=0.06 m/s`）且与 `71813` 极近，而当前适配层未按 Argoverse 2 的物体类别区分行人/非机动车/小型车尺寸。`SafetyVerifier` 如实拒绝后触发停车回退，又在非响应式日志回放（`NonReactiveAgent` 不避让静止自车）下导致重叠持续时间延长。
   - **`demo_2` 与 `demo_3` 的运动学微越界拒绝**：`SafetyVerifier` 采用严格零容差硬门禁（`tol=1e-6`），当 `L-BFGS-B` 在 120 轮软惩罚下残留 `0.02–0.20 rad/s` 的转向率或加速度越界时即拒绝整周期并转入保守减速回退，导致 `demo_2` 推进受限（`1.69 m` vs `9.66 m`）并在回退切入/紧急制动切换时产生较高 `jerk_max`。
   - **下一步工程改进方向**：① 在观测适配层按 AV2 `ObjectType` 传递真实目标尺寸而非统一 `4.6 × 1.9 m`；② 在 `TreeMINCOPlanner` 中接入已实现的 `AugmentedLagrangianSolver` 外层对偶更新（或二次精修阶段）以彻底消除运动学残余越界；③ C++ 化 `TreeMINCO` + `lbfgs.hpp` 以逼近 100 ms 预算。

---

## 5. 复现命令

```bash
# 编译可选 C++17 Tree-MINCO + L-BFGS 加速核心（无额外依赖，缺省自动回退纯 Python）
bash planners/interactive_car/cpp/build.sh

# 运行全部 78 项单元与集成测试（含 C++ 数值一致性、C++ SafetyVerifier 精确对齐、两级安全回退、ALM 解析梯度、原生 Simulator 闭环集成与核心源码零改动检查）
/home/xfyai/miniforge3/envs/pinn-contact-active/bin/python -m unittest discover -s tests -p 'test_*.py' -v

# 直接使用原生 run_sim.py 运行新规划器（以 demo_4 为例）
/home/xfyai/miniforge3/envs/pinn-contact-active/bin/python run_sim.py --config configs/interactive_car/demo_4.json
```

---

## 6. M6 后三项专项优化实测演进（Opt 1 + Opt 2 + Opt 3）

在 M6 初版闭环基线（commit `197e224`）之上，逐项实施并实测验证了三项工程优化：

1. **Opt 1 — AV2 真实类别尺寸映射**：
   - 修复 `argo2_observation.py` 未提取 `common/bbox.py` 的 `.l`/`.w` 属性问题，新增 `resolve_actor_dimensions()` 对齐 AV2 `ObjectType` 尺寸（如行人 `0.5×0.75 m`、非机动车 `1.5×0.75 m`、乘用车 `4.5×2.0 m`、巴士 `7.0×2.1 m`）；
   - 在 `LegacyMINDPredictionProvider` 中将真实尺寸写入每条预测轨迹 `shape_length`/`shape_width`，并在 `objective.py` 中按长宽比自适应外包圆数量（行人/静态障碍 1 圆、巴士最多 4 圆）。
   - 实测 `demo_1` 中的关键冲突对象 `71783`/`71813` 均为行人（`0.5×0.75 m`），修正后 `demo_1` 500 步碰撞步数由 `172/300 (57.3%, -0.815 m)` 骤降至 `4/300 (1.3%, -0.013 m)`。
2. **Opt 2 — `TreeMINCO` 平滑汇入初值 + 外层 ALM 运动学精修**：
   - 针对自车初始横向偏离中心线或低速静止起步场景，新增指数平滑汇入初值 `_sample_blended_route_points()` 并将低速前缀尺度下限调至物理可达的 `0.8 m`；
   - 在 `TreeTrajectoryObjective` / `TreeMINCOPlanner` 中接入解析梯度外层增广拉格朗日（ALM）精修（仅在初解被 `SafetyVerifier` 拒绝时触发，通过首轮即 0 额外开销），单元测试验证 ALM 梯度与中心差分一致。
3. **Opt 3 — C++17 `TreeMINCO + L-BFGS` 求解核心 + 向量化 `SafetyVerifier` + 预测向量化**：
   - 实现零外部依赖纯 C++17 求解库 `planners/interactive_car/cpp/tree_minco_core.cpp`（通过标准库 `ctypes` 调用，缺省自动回退 Python）：包含带主元 LU 的五次 MINCO、多层 `TreeMINCO` 前向/自底向上伴随、完整 `TreeTrajectoryObjective`（含 Envelope-Theorem CVaR 与 ALM）及自带 Armijo-Wolfe 线搜索的两循环 L-BFGS 核心。
   - **C++ vs Python 数值一致性与速度基准**：前向目标相对误差 `< 1e-12`，梯度相对误差 `1.13e-8`，单次求值加速 **`108×`**（`12.06 ms -> 0.111 ms`），100 轮完整 C++ L-BFGS 仅耗时 **`4.11 ms`**（约 `325×` 加速）。
   - 同步完成 `SafetyVerifier` 走廊四顶点与动态目标全向量化，以及 `LegacyMINDPredictionProvider` 批量协方差向量化解码与 `torch.inference_mode()`。

### 6.1 优化前后 500 步全量闭环与 3.0 s 同窗对比（均采用真实 AV2 目标尺寸口径）

| 场景 | 版本（500 步全量 / 3s 同窗） | SUCCESS (全量 / 3s) | Collision Rate (全量) | Min Clearance (m) | Route Progress (全量 / 3s, m) | 端到端 P50 / P95 (ms) | `Tree+Verify` P50 (ms) / ≤100ms 占比 | 相对 Legacy P50 加速 |
|---|---|---|---:|---:|---|---:|---:|---:|
| **`demo_1`** | M6 优化前 | 0/60 / 0/30 | 57.3% | -0.815 | 0.34 / 0.17 | 1970 / 2154 | ~1550 / 0% | 2.29× |
| **`demo_1`** | **Opt 1–3 优化后** | **3/60 / 2/30** | **1.3%** | **-0.013** | -0.59 / 0.17 | **659 / 777** | **375** / 1.7% | **6.85×** (3s: 7.66×) |
| **`demo_2`** | M6 优化前 | 0/60 / 0/30 | 0.0% | 0.226 | 1.43 / 1.69 | 2062 / 2187 | ~1550 / 0% | 3.14× |
| **`demo_2`** | **Opt 1–3 优化后** | **2/60 / 2/30** | **0.0%** | 0.209 | **2.96 / 2.58** | **690 / 772** | **405** / 0.0% | **9.38×** (3s: 11.09×) |
| **`demo_3`** | M6 优化前 | 7/100 / 7/30 | 0.0% | 0.901 | 19.26 / 18.60 | 1429 / 2187 | ~1250 / 0% | 2.76× |
| **`demo_3`** | **Opt 1–3 优化后** | **18/100 / 15/30** | **0.0%** | 0.873 | **24.29 / 20.33** | **260 / 322** | **160** (3s: **121 / 50%**) | **15.18×** (3s: **20.32×**) |
| **`demo_4`** | M6 优化前 | 52/60 / 29/30 | 0.0% | 1.906 | 27.32 / 10.18 | 2221 / 2660 | ~1900 / 0% | 1.99× |
| **`demo_4`** | **Opt 1–3 优化后** | **37/60 / 30/30 (100%)** | **0.0%** | **2.124** (3s: **3.378**) | 25.44 / **12.38** | **350 / 465** | **96.9** (3s: **93.8 / 90%**) | **12.60×** (3s: **14.51×**) |

### 6.2 10 Hz（100 ms）实时性现状的坦诚结论

- **规划求解阶段（`Tree-MINCO + C++17 L-BFGS + 向量化 SafetyVerifier`）已跨入 `< 100 ms` 区间**：`demo_4` 3 s 同窗 `tree` P50 达 **`93.8 ms`**（**90% 周期 `<= 100 ms`**），`demo_3` 3 s 同窗 **50% 周期 `<= 100 ms`**（单次无 ALM 精修约 `50–55 ms`），C++ 纯 L-BFGS 100 轮迭代仅 `4.1 ms`。
- **端到端总周期尚未整体达标 10 Hz（100 ms）**：当前 4 场景端到端总耗时降至 `230–749 ms`（全部 4 场景 500 步总墙钟由 `506.8 s` 压缩至 `128.6 s`，较 Legacy MIND M0 的 `1441.1 s` 提速 **`11.2×`**），但剩余主要瓶颈已完全转移至 **`LegacyMINDPredictionProvider`（旧网络 Python `process_data` + PyTorch 推理，约 `70–190 ms`）与 `AIME` 策略敏感性评估（约 `40–130 ms`）**。后续若替换旧网络为 TensorRT/FP16 异步预测并将 `AIME` 敏感性评估下沉至 C++，端到端具备稳定进入 100 ms 以内的工程路径。

---

## 7. P0 + P1 专项优化实测结果（两级降级 + 多初值 + 离散 Jerk ALM + C++ SafetyVerifier + 预测加速）

在 Opt 1–3（commit `d4e7f7a`）基础上，按 **P0（闭环 `SUCCESS` 率与平滑回退）→ P1（端到端 10 Hz 实时性）** 顺序完成以下 6 项核心改造：

### 7.1 核心工程改动

- **P0.1 两级安全降级（Tier-1 Verified Prefix Reuse → Tier-2 Braking Fallback）**：
  - `execution/receding_horizon.py` 新增 `slice_remaining_trajectory()`，`planner.py` 在当周期优化失败时，允许最多连续 3 周期（`<= 0.3 s`）复算并切片上一已验证共享前缀的剩余未执行段；
  - 复用段必须通过 `SafetyVerifier` 针对**当前最新 `ScenarioTree`** 的独立重验，且在指标与日志中如实记录为 `used_fallback=True`、`source="verified_prefix_reuse"`（不粉饰 `SUCCESS` 计数）；一旦重验不通过、超窗或初态偏离，立即切入 Tier-2 保守制动回退。
- **P0.2 C++ 多初值（Multi-Start）与离散 Jerk ALM 对齐**：
  - `trajectory/tree_problem.py` 与 `cpp/tree_minco_core.cpp` 将运动学 ALM 约束由 11 维扩展至 13 维，新增离散差分纵向加加速度约束 `|a[k+1] - a[k]| / dt <= 0.88 * max_jerk`（精确对齐 `SafetyVerifier` 的前向差分检测），消除连续解析 jerk 合格但离散校验拒收的失配；
  - 主初值被 `SafetyVerifier` 拒绝时，自动依次触发 `v_hold`（稳速）与 `v_yield`（温和减速让行）C++ 多初值逃逸，并将 `_evaluate_and_verify()` 改为纯前向求值（避免多初值与 ALM 外层循环中的无效 Python 反向传播）。
- **P1.1 C++17 精确 `SafetyVerifier`（共享 `libtree_minco_core.so`）**：
  - 在 `cpp/tree_minco_core.cpp` 中实现 `safety_verify_core`（自适应密采样、四顶点走廊检验、静态/动态 OBB SAT、2D TTC、§9.3 动态安全距离）并经 `safety/verifier_cpp.py` 接入 `SafetyVerifier`（保留纯 Python 回退），单测验证与 Python 参考实现数值一致至 `1e-10`，同时为 `TreeMINCOPlanner` 与 `AIME` 策略敏感性评估提速。
- **P1.2 `LegacyMINDPredictionProvider` 地图缓存与数值滑动窗口 + 闭式 2×2 特征值**：
  - `prediction/adapters/legacy_mind_provider.py` 缓存世界坐标系静态车道图与重采样目标车道（推理期直接在 GPU 上完成坐标变换），用纯数值滑动缓冲与向量化 NumPy 替代原始 `get_agent_trajectories` / `padding_traj_nn`（经数值一致性校验与原始 `process_data` 分类误差 `<= 3.7e-6`、回归误差 `<= 1.05e-3`）；
  - `types.py` 用精确 2×2 对称矩阵闭式特征值替代每周期 264 次 `np.linalg.eigvalsh` 调用，`objective.py` 与 `aime/interaction.py` 提前裁剪远距无关目标。

### 7.2 完整 500 步（10.0 s）与 3.0 s 同窗闭环演进对比

| 场景 | 版本 | SUCCESS (全量 / 3s) | Tier-1 / Tier-2 回退 (全量) | Collision Rate (全量 / 3s) | Min Clearance (全量 / 3s, m) | Dyn. Safe Viol. (全量 / 3s) | Route Progress (全量 / 3s, m) | Jerk RMS / Max (全量, m/s³) | 端到端 P50 / P95 (ms) | ≤100ms 达标率 (端到端 / Tree) | 相对 Legacy M0 加速 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`demo_1`** | Opt 1–3 | 3/60 / 2/30 | 0 / 57 | 1.3% / — | -0.013 / — | — | -0.59 / 0.17 | — | 659 / 777 | 0.0% / 1.7% | 6.85× |
| **`demo_1`** | **P0 + P1** | **36/60 (60.0%)** / 6/30 | 0 / 24 | **1.33%** / 2.67% | -0.0129 (`71813`) / -0.0129 | **0.0%** / **0.0%** | **2.88** / 0.23 | **0.63 / 3.08** | **451.6 / 753.4** | 0.0% / 10.0% | **9.99×** |
| **`demo_2`** | Opt 1–3 | 2/60 / 2/30 | 0 / 58 | 0.0% / — | 0.209 / — | — | 2.96 / 2.58 | — | 690 / 772 | 0.0% / 0.0% | 9.38× |
| **`demo_2`** | **P0 + P1** | **10/60 (16.7%)** / **10/30** | **4** / 46 (`3s: 4/16`) | 11.0% / **0.0%** | -1.400 (`199535@9.6s`) / **1.025** | 5.67% / **0.0%** | **4.59 / 5.35** | 6.55 / 45.0 | **313.1 / 691.8** | 0.0% / 5.0% | **20.67×** |
| **`demo_3`** | Opt 1–3 | 18/100 / 15/30 | 0 / 82 | 0.0% / — | 0.873 / — | — | 24.29 / 20.33 | — | 260 / 322 | 0.0% / 50.0% (3s) | 15.18× |
| **`demo_3`** | **P0 + P1** | **100/100 (100%)** / **30/30** | **0 / 0** | **0.0%** / **0.0%** | **1.001** / **1.001** | 13.4% / **0.0%** | **75.83 / 25.46** | **1.04 / 2.89** | **84.6 / 118.6** | **82.0% / 100.0%** | **46.68×** |
| **`demo_4`** | Opt 1–3 | 37/60 / 30/30 | 0 / 23 | 0.0% / — | 2.124 / 3.378 | — | 25.44 / 12.38 | — | 350 / 465 | 0.0% / 90.0% (3s) | 12.60× |
| **`demo_4`** | **P0 + P1** | **60/60 (100%)** / **30/30** | **0 / 0** | **0.0%** / **0.0%** | **2.146** / **3.377** | **0.0%** / **0.0%** | **34.50 / 12.46** | **1.25 / 3.10** | **187.7 / 309.1** | 0.0% / **73.3%** | **23.52×** |

- **全 4 场景 500 步总仿真墙钟演进**：Legacy MIND M0 `1441.1 s` → M6 初版 `506.8 s` → Opt 1–3 `128.6 s` → **P0+P1 `72.25 s`**（较原始 MIND 端到端提速 **`20.0×`**）。
- **单周期分阶段 P50 延迟拆解（全 500 步）**：
  - `demo_3`：`pred = 19.1 ms`、`aime = 48.7 ms`、`tree+verify = 35.0 ms`、总计 **`84.6 ms`**（**82.0% 端到端周期 `<= 100 ms`，Tree 求解 100.0% `<= 100 ms`**，首次实测达成真实 10 Hz 闭环，且 `75.83 m` 路线推进超越 Legacy MIND 的 `73.92 m`）。
  - `demo_4`：`pred = 33.2 ms`、`aime = 110.8 ms`、`tree+verify = 79.6 ms`、总计 **`187.7 ms`**（`60/60 SUCCESS`，`0` 碰撞、`0` 险情、`0` 动态安全距离违规，`34.50 m` 路线推进超越 Legacy MIND 的 `30.65 m` 达 `+12.6%`）。
  - `demo_1`：`pred = 49.3 ms`、`aime = 181.8 ms`、`tree+verify = 253.6 ms`、总计 **`451.6 ms`**（`SUCCESS` 由 `3/60` 跃升至 **`36/60 (60.0%)`**，推进由 `-0.59 m` 提升至 `+2.88 m`，`jerk_max` 降至 `3.08 m/s³`）。
  - `demo_2`：`pred = 48.0 ms`、`aime = 137.7 ms`、`tree+verify = 170.6 ms`、总计 **`313.1 ms`**（3 s 同窗 `SUCCESS` 由 `2/30` 增至 `10/30` + Tier-1 复用 `4/30` = `46.7%` 验证轨迹执行率，且 3 s 同窗保持 `0` 碰撞、`0` 险情、`0` 动态安全距离违规、最小净距 `1.025 m`、推进 `5.35 m`）。

### 7.3 坦诚暴露的新发现与剩余差距（供下一阶段 P2 攻坚）

1. **`demo_2` 后半程（`t = 9.60 s`）非响应式追尾碰撞（`33/300` 步，`actor 199535`，`-1.40 m`）**：
   - 在前半程（3 s 同窗 `4.0–7.0 s`）成功起步推进 `5.35 m` 后，第 15 周期起遭遇复杂路口拒收并连续退回 Tier-2 原地停滞，日志回放中的非响应式后车 `199535` 在 `t = 9.60 s` 驶入自车位置。后续需增强低速拥挤路口的横向绕行/温和跟驰多初值并优化 Tier-2 退化策略（带速度匹配的最小风险机动，而非单纯原地急刹导致被非响应式后车追尾）。
2. **`demo_3` 后半程动态安全距离裕度告警（`67/500` 步，0 碰撞、最小净距 `1.00 m`、最小 TTC `1.15 s`）**：
   - `demo_3` 全程 100/100 `SUCCESS` 且 0 碰撞，但在后半程高速跟驰阶段（`t > 3 s`）出现 67 步同车道前车纵向净距小于 §9.3 动态安全距离。原因在于 `TreeTrajectoryObjective` 目前主要惩罚 OBB/圆盘间隙，尚未在连续优化目标中显式加入 §9.3 动态跟车距软约束。
3. **跨全场景稳定 10 Hz（`<= 100 ms`）的剩余瓶颈**：
   - 当前仅 `demo_3` 端到端达成 10 Hz（`82% <= 100 ms`）；`demo_1 / demo_2 / demo_4` 端到端 P50 为 `188–452 ms`，剩余主要耗时位于 **`AIME` 多层递归预测调用 + Python 拓扑/交互分析（`111–182 ms`）** 与 **高密度拒收场景的重复多初值 ALM 迭代（`171–254 ms`）**。下一阶段（P2）将重点优化 `AIME` 批量预测推理/分支预算与 C++ 热启动复用，并补齐 §9.3 目标项。
