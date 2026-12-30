# M0 基线报告：Legacy MIND Baseline Freeze

## 1. 分支与源码基线核查

- 仓库：`MIND`
- 当前分支：`m0/legacy-baseline`
- 当前提交：`3f0524235d5156273f68f9df70abc16e12e2f206`（`docs: add passenger-car interactive planning design`）
- 对比基线：`main` = `9f2666c26549eb480c68e31cba2597f02bce1d52`
- 分支差异：相对 `main` 仅新增设计文档 `PASSENGER_CAR_INTERACTIVE_PLANNING_DESIGN.md`；M0 新增内容仅限 `baselines/legacy_mind/`、`tests/test_legacy_mind_baseline.py` 与本文档。

### 1.1 核心源码零改动核查

执行：

```bash
git diff main -- planners/mind planners/ilqr planners/basic agent.py simulator.py configs run_sim.py requirements.txt
```

输出为空。核心文件 Blob SHA 与设计文档 1.8 节锚点一致：

| 文件 | 期望 Blob SHA | 实际 Blob SHA | 结果 |
|---|---|---|---|
| `planners/mind/planner.py` | `7d55d9887b089ff1269c8677ca7da030731b698c` | `7d55d9887b089ff1269c8677ca7da030731b698c` | 一致 |
| `planners/mind/scenario_tree.py` | `23d8ac895f10cd85428e97a423287409c18f0865` | `23d8ac895f10cd85428e97a423287409c18f0865` | 一致 |
| `planners/mind/trajectory_tree.py` | `e754d4067373a85e0bb49b953f725fe3d96c16ee` | `e754d4067373a85e0bb49b953f725fe3d96c16ee` | 一致 |
| `planners/ilqr/solver.py` | `6637157109a554bf96c7cebda59e61d1c1a88490` | `6637157109a554bf96c7cebda59e61d1c1a88490` | 一致 |
| `planners/ilqr/dynamics.py` | `effc2fd0a3e9e74d7a28129eb38cd89080bae887` | `effc2fd0a3e9e74d7a28129eb38cd89080bae887` | 一致 |
| `planners/ilqr/cost.py` | `8063f564e0cf9c0861a8b92252ff4ca0c8356694` | `8063f564e0cf9c0861a8b92252ff4ca0c8356694` | 一致 |
| `planners/basic/tree.py` | `069cbc701ead410c2937a200d4425798fa56a96d` | `069cbc701ead410c2937a200d4425798fa56a96d` | 一致 |
| `agent.py` | `67d817eaaea3924ac7fda547c7ef74eaa92c5a43` | `67d817eaaea3924ac7fda547c7ef74eaa92c5a43` | 一致 |
| `simulator.py` | `86d6487b4d12bab86bf3946d8a068443824683c1` | `86d6487b4d12bab86bf3946d8a068443824683c1` | 一致 |
| `configs/demo_1.json` | `185d350dec18bd3ba515e87a6d1556a7e83ccbd5` | `185d350dec18bd3ba515e87a6d1556a7e83ccbd5` | 一致 |
| `requirements.txt` | `af1b58ef18f8805fd9dfb336c1b872f6a9cdeaa8` | `af1b58ef18f8805fd9dfb336c1b872f6a9cdeaa8` | 一致 |

## 2. 环境清单

| 项目 | 值 |
|---|---|
| Python | 3.10.17 |
| 虚拟环境 | `/home/xfyai/miniforge3/envs/pinn-contact-active/bin/python` |
| PyTorch | 2.1.1+cu121 |
| CUDA 可用 | True |
| GPU | NVIDIA GeForce RTX 3080 Ti |
| NumPy | 1.21.5 |
| av2 | 0.2.1 |
| shapely | 2.0.6 |
| Theano | 1.0.5 |
| ffmpeg | 6.1.1 |

### 2.1 Argoverse 2 场景数据与 Checkpoint 校验

仓库 `data/` 仅自带 4 个官方 Argoverse 2 demo 场景：

| Demo | 场景 ID | `configs/` 启用时刻 | 规划设备（按原配置） | 数据大小 |
|---|---|---|---|---|
| `demo_1` | `24520ce8-038f-4e5e-a455-8c06877504ab` | 4.0 s | CPU（`use_cuda=false`） | 360 KB |
| `demo_2` | `f4eaa49a-74a1-4829-81b2-052a650878c3` | 4.0 s | CUDA（`use_cuda=true`） | 356 KB |
| `demo_3` | `08a8b0c9-f93f-4ade-bcaa-e5348aeca381` | 0.0 s | CUDA（`use_cuda=true`） | 152 KB |
| `demo_4` | `624a047f-598b-4d2f-ba4b-27e6699896dc` | 4.0 s | CUDA（`use_cuda=true`） | 252 KB |

Checkpoint 文件校验：

| 文件 | 大小 | SHA-256 |
|---|---|---|
| `planners/mind/check_points/20240113-152802.tar` | 51 MB | `8092846a03e92b0a9b12a2c50d97875134f7555e548b7ac614396cb209fdd89d` |
| `planners/mind/check_points/20240121-172745.tar` | 51 MB | `686ad68632b364f8174c2384654ee06ff9c13b6bcb7a023046e4b5fcaa3c9ae8` |

4 个 demo 的 planner 配置均引用 `20240121-172745.tar`。

### 2.2 全量运行与固定单帧基线说明

仓库 `data/` 仅包含上述 4 个 Argoverse 2 场景，不包含更大规模数据集。因此 M0 对全部 4 个官方 demo 执行完整闭环（默认 `--max-steps 500`，即 10 s 仿真、20 ms 步长），并在每个 demo 中抽取 2 个代表性规划帧（共 8 个固定单帧快照），覆盖使能初期、交互密集期与中后期。冻结产物总大小受控在 5 MB 以内。

## 3. 非侵入式采集工具

- 脚本：`baselines/legacy_mind/capture_baseline.py`
- 实现方式：实例化原始 `Simulator`、`MINDAgent`、`MINDPlanner` 后，在运行时包装实例方法（`plan`、`branch_aime`、`predict_scenes`、`get_traj_tree`、`evaluate_traj_tree`、`update_state`），不修改任何原始源码。
- 关闭 3D 视频渲染：`simulator.render = False`，保留完整物理仿真、20 ms 仿真步长与 10 Hz 规划调用。
- 命令行参数：
  - `--demos`：默认 `demo_1 demo_2 demo_3 demo_4`
  - `--max-steps`：默认 `500`
  - `--output-dir`：默认 `outputs/m0_baseline`
  - `--freeze-fixtures-dir`：可选，将轻量汇总与精选单帧快照冻结到指定目录

小样先行验证命令：

```bash
/home/xfyai/miniforge3/envs/pinn-contact-active/bin/python baselines/legacy_mind/capture_baseline.py --demos demo_1 --max-steps 230 --output-dir outputs/m0_smoke
```

小样运行完成 `demo_1` 230 步仿真、6 次规划调用（4.0–4.6 s 使能后 10 Hz 规划），全部成功，验证了采集管线、树序列化与计时字段。

## 4. 4 个 Demo 闭环运行结果汇总

| Demo | 场景 ID | 设备 | 仿真步数 | 规划次数 | 成功/失败 | 提前终止原因 | 总运行时间 (s) | 里程 (m) | 有效外部参与者 | 最小中心距离 (m) | 近似碰撞 (<2 m / <1 m) |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `demo_1` | `24520ce8-038f-4e5e-a455-8c06877504ab` | CPU | 500 | 60 | 60 / 0 | `max_steps_reached` | 289.56 | 15.99 | 39 | 2.090 (`71783`, 4.42 s) | 0 / 0 |
| `demo_2` | `f4eaa49a-74a1-4829-81b2-052a650878c3` | CUDA `cuda:0` | 500 | 60 | 60 / 0 | `max_steps_reached` | 440.81 | 31.88 | 44 | 2.618 (`199448`, 9.98 s) | 0 / 0 |
| `demo_3` | `08a8b0c9-f93f-4ade-bcaa-e5348aeca381` | CUDA `cuda:0` | 500 | 100 | 100 / 0 | `max_steps_reached` | 434.80 | 73.92 | 15 | 3.045 (`69866`, 0.82 s) | 0 / 0 |
| `demo_4` | `624a047f-598b-4d2f-ba4b-27e6699896dc` | CUDA `cuda:0` | 500 | 60 | 60 / 0 | `max_steps_reached` | 275.90 | 30.65 | 28 | 3.058 (`29782`, 8.68 s) | 0 / 0 |

说明：
- 近似碰撞按 Ego 与有效外部参与者中心距离阈值统计：`< 2.0 m` 与 `< 1.0 m` 的 (帧, 参与者) 对步数均为 0。
- `demo_3` 的 `enable_timestep=0.0`，因此从 0 s 开始规划，共 100 次规划调用；其余 demo 在 4.0 s 使能，共 60 次规划调用。
- 设备按原 demo config 真实运行：`demo_1` 为 CPU，`demo_2/3/4` 为 CUDA。

### 4.1 规划耗时统计（秒）

| Demo | AIME P50 | AIME P95 | AIME P99 | AIME Max | iLQR P50 | iLQR P95 | iLQR P99 | iLQR Max | 单步总规划 P50 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `demo_1` | 0.513 | 0.720 | 0.734 | 0.737 | 4.016 | 7.363 | 8.564 | 8.856 | 4.511 | 8.105 | 9.261 | 9.605 |
| `demo_2` | 0.823 | 1.246 | 1.303 | 1.304 | 5.647 | 11.987 | 13.830 | 14.660 | 6.472 | 13.241 | 15.057 | 15.839 |
| `demo_3` | 0.537 | 0.825 | 0.993 | 1.080 | 3.387 | 7.636 | 10.689 | 11.474 | 3.948 | 8.465 | 11.667 | 12.483 |
| `demo_4` | 0.711 | 1.002 | 1.044 | 1.064 | 3.664 | 6.836 | 7.633 | 7.734 | 4.414 | 7.868 | 8.645 | 8.653 |

说明：单位为秒。单步总规划耗时为 `MINDPlanner.plan()` 的完整调用耗时（包含目标车道重采样、AIME、Tree-iLQR 与候选轨迹树评估），在 10 Hz（100 ms 周期）下均显著超预算，属于 legacy 基线现状。

### 4.2 场景树、预测与控制安全统计

| Demo | `predict_scenes` 调用 | 根预测 actor 数 (min/mean/max) | 候选场景树均值/最大 | 树节点均值/最大 | 最大深度 | 最大叶节点数 | 叶概率和 (min/max) | 节点段长集合 | Ego 速度 (m/s) | 加速度 (m/s²) | 转向角 (rad) |
|---|---:|---|---:|---:|---:|---:|---|---|---|---|---|
| `demo_1` | 120 | 28 / 35.55 / 40 | 2.433 / 4 | 4.390 / 7 | 1 | 6 | 1.000 / 1.000 | 8,10,12,14,16,18,20,30,32,34,36,38,40,42 | 0.057–2.958 | -0.014–1.045 | 0.007–0.226 |
| `demo_2` | 120 | 25 / 37.27 / 45 | 3.350 / 6 | 3.751 / 6 | 1 | 5 | 1.000 / 1.000 | 16,18,20,22,24,26,28,30,32,34 | 2.364–5.689 | 0.020–0.930 | -0.381–0.117 |
| `demo_3` | 200 | 7 / 10.62 / 16 | 2.880 / 6 | 3.198 / 7 | 1 | 6 | 1.000 / 1.000 | 10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,50 | 6.641–9.794 | -1.430–0.427 | -0.174–0.023 |
| `demo_4` | 120 | 14 / 22.82 / 29 | 3.067 / 5 | 3.582 / 7 | 1 | 6 | 1.000 / 1.000 | 12,14,16,18,20,22,28,30,32,34,36,38 | 1.609–6.263 | 0.318–1.126 | -0.031–0.005 |

说明：
- 速度/加速度/转向角统计基于使能后的 Ego 记录步；`demo_1/2/4` 为 300 步（4.0–10.0 s），`demo_3` 为 500 步（0–10.0 s）。
- 场景树深度按导出后的单棵 ScenarioTree 计（根节点深度 0）；本基线中所有场景树最大深度为 1，叶节点概率和经归一化后为 1.0。
- 预测调用次数为每规划步根预测 + 分支预测之和；每规划步均调用 2 次 `predict_scenes`。

### 4.3 各 Demo 详细统计

#### `demo_1`（CPU）

- 闭环：500/500 仿真步，60/60 规划成功，0 失败；总耗时 289.56 s。
- 计时：AIME P50 0.513 s，Tree-iLQR P50 4.016 s，单步总规划 P50 4.511 s / P95 8.105 s / P99 9.261 s / Max 9.605 s。
- 场景树：候选树均值 2.433、最大 4；树节点均值 4.390、最大 7；最大叶节点 6；叶概率和恒为 1.0。
- 控制与安全：速度 0.057–2.958 m/s，加速度 -0.014–1.045 m/s²，转向 0.007–0.226 rad；里程 15.99 m；最小中心距离 2.090 m（`71783`，4.42 s），无 `<2 m` 近似碰撞。
- 精选帧：plan 0（`enable_initial`，4.0 s，39 actors，3 棵树/11 节点，轨迹树 46 节点，选中索引 2）；plan 9（`interaction_dense`，4.9 s，40 actors，4 棵树/12 节点，轨迹树 34 节点，选中索引 1）。

#### `demo_2`（CUDA `cuda:0`）

- 闭环：500/500 仿真步，60/60 规划成功，0 失败；总耗时 440.81 s。
- 计时：AIME P50 0.823 s，Tree-iLQR P50 5.647 s，单步总规划 P50 6.472 s / P95 13.241 s / P99 15.057 s / Max 15.839 s。
- 场景树：候选树均值 3.350、最大 6；树节点均值 3.751、最大 6；最大叶节点 5；叶概率和恒为 1.0。
- 控制与安全：速度 2.364–5.689 m/s，加速度 0.020–0.930 m/s²，转向 -0.381–0.117 rad；里程 31.88 m；最小中心距离 2.618 m（`199448`，9.98 s），无 `<2 m` 近似碰撞。
- 精选帧：plan 0（`enable_initial`，4.0 s，40 actors，4 棵树/14 节点，轨迹树 53 节点，选中索引 3）；plan 40（`mid_late`，8.0 s，36 actors，3 棵树/11 节点，轨迹树 59 节点，选中索引 2）。

#### `demo_3`（CUDA `cuda:0`）

- 闭环：500/500 仿真步，100/100 规划成功，0 失败；总耗时 434.80 s。
- 计时：AIME P50 0.537 s，Tree-iLQR P50 3.387 s，单步总规划 P50 3.948 s / P95 8.465 s / P99 11.667 s / Max 12.483 s。
- 场景树：候选树均值 2.880、最大 6；树节点均值 3.198、最大 7；最大叶节点 6；叶概率和恒为 1.0。
- 控制与安全：速度 6.641–9.794 m/s，加速度 -1.430–0.427 m/s²，转向 -0.174–0.023 rad；里程 73.92 m；最小中心距离 3.045 m（`69866`，0.82 s），无 `<2 m` 近似碰撞。
- 精选帧：plan 0（`enable_initial`，0.0 s，10 actors，3 棵树/4 节点，轨迹树 26 节点，选中索引 0）；plan 46（`interaction_dense`，4.6 s，16 actors，2 棵树/6 节点，轨迹树 50 节点，选中索引 0）。

#### `demo_4`（CUDA `cuda:0`）

- 闭环：500/500 仿真步，60/60 规划成功，0 失败；总耗时 275.90 s。
- 计时：AIME P50 0.711 s，Tree-iLQR P50 3.664 s，单步总规划 P50 4.414 s / P95 7.868 s / P99 8.645 s / Max 8.653 s。
- 场景树：候选树均值 3.067、最大 5；树节点均值 3.582、最大 7；最大叶节点 6；叶概率和恒为 1.0。
- 控制与安全：速度 1.609–6.263 m/s，加速度 0.318–1.126 m/s²，转向 -0.031–0.005 rad；里程 30.65 m；最小中心距离 3.058 m（`29782`，8.68 s），无 `<2 m` 近似碰撞。
- 精选帧：plan 0（`enable_initial`，4.0 s，26 actors，4 棵树/15 节点，轨迹树 58 节点，选中索引 1）；plan 40（`mid_late`，8.0 s，20 actors，3 棵树/12 节点，轨迹树 58 节点，选中索引 2）。

## 5. 冻结 Fixtures 清单

冻结目录：`baselines/legacy_mind/fixtures/`

冻结目录总大小约 **2.8 MB**（含 `summary.json` 约 50 KB），共 49 个文件，满足 ≤ 5 MB 限制。

| Demo | 规划帧 | 角色 | Prediction (`.npz`) | ScenarioTree (`.npz`) | Tree-iLQR (`.npz`) |
|---|---:|---|---|---|---|
| `demo_1` | 0 | enable_initial | `demo_1_frame_000_prediction.npz` (347.8 KB) | `demo_1_frame_000_scenario_tree.npz` (80.3 KB) | `demo_1_frame_000_traj_tree.npz` (2.8 KB) |
| `demo_1` | 9 | interaction_dense | `demo_1_frame_009_prediction.npz` (356.5 KB) | `demo_1_frame_009_scenario_tree.npz` (88.7 KB) | `demo_1_frame_009_traj_tree.npz` (2.3 KB) |
| `demo_2` | 0 | enable_initial | `demo_2_frame_000_prediction.npz` (356.2 KB) | `demo_2_frame_000_scenario_tree.npz` (97.0 KB) | `demo_2_frame_000_traj_tree.npz` (3.1 KB) |
| `demo_2` | 40 | mid_late | `demo_2_frame_040_prediction.npz` (321.2 KB) | `demo_2_frame_040_scenario_tree.npz` (72.0 KB) | `demo_2_frame_040_traj_tree.npz` (3.1 KB) |
| `demo_3` | 0 | enable_initial | `demo_3_frame_000_prediction.npz` (91.8 KB) | `demo_3_frame_000_scenario_tree.npz` (18.0 KB) | `demo_3_frame_000_traj_tree.npz` (2.3 KB) |
| `demo_3` | 46 | interaction_dense | `demo_3_frame_046_prediction.npz` (145.1 KB) | `demo_3_frame_046_scenario_tree.npz` (25.7 KB) | `demo_3_frame_046_traj_tree.npz` (2.8 KB) |
| `demo_4` | 0 | enable_initial | `demo_4_frame_000_prediction.npz` (233.3 KB) | `demo_4_frame_000_scenario_tree.npz` (75.6 KB) | `demo_4_frame_000_traj_tree.npz` (3.3 KB) |
| `demo_4` | 40 | mid_late | `demo_4_frame_040_prediction.npz` (180.6 KB) | `demo_4_frame_040_scenario_tree.npz` (49.0 KB) | `demo_4_frame_040_traj_tree.npz` (3.3 KB) |

每个 `.npz` 均配有同名 `.json` 元数据文件；`summary.json` 汇总全部 4 个 demo、环境、计时分位数、控制与安全统计及文件清单。用途：
- Prediction 文件用于 M1/M2 新旧 AIME 在完全相同预测输入下对照；
- ScenarioTree 文件锁定原始 AIME 树展开、剪枝/合并与概率归一化行为；
- Tree-iLQR 文件锁定原始优化轨迹树、选中轨迹索引与首步控制输出。

### 5.1 Fixture 数据格式说明

- **Prediction 单帧**：`*_prediction.npz` 保存 `cls`、`reg`、`vel`、`orig`、`rot`、`trajs_ctrs`、`trajs_vecs`、`ego_state`、`ego_ctrl`、`target_lane`、`gt_target_lane`（均为 `float32`）；`*_prediction.json` 保存 actor IDs、类别、维度、设备与规划时刻元数据。
- **AIME ScenarioTree 单帧**：`*_scenario_tree.npz` 保存场景树拓扑数组（偏移、节点键、父节点局部索引、深度、概率、段长、actor 数量、叶节点标记）及逐节点 `trajs`、`covs`、`tgt_pts`；`*_scenario_tree.json` 保存完整树结构、概率和与段长信息。
- **Tree-iLQR 单帧**：`*_traj_tree.npz` 保存优化轨迹树的节点键、父节点键/局部索引、深度、状态与控制；`*_traj_tree.json` 保存节点数、选中轨迹索引、首步控制输出、候选轨迹树节点数与节点结构。
- **汇总**：`summary.json` 保存环境、4 个 demo 的闭环结果、计时分位数、场景树统计、控制与安全距离统计、冻结帧清单与文件体积。

## 6. 原始缺陷复现测试摘要

测试文件：`tests/test_legacy_mind_baseline.py`，仅使用标准库 `unittest`。

| 缺陷 ID | 复现测试 | 复现行为 |
|---|---|---|
| `LEG-01` & `LEG-07` | `test_leg01_leg07_empty_scenario_trees_raise_typeerror` | `MINDPlanner.plan()` 在 `branch_aime()` 返回 `[]` 时，`len(scen_trees) < 0` 永假，不返回 `False`，最终在 `traj_trees[best_traj_idx]`（`best_traj_idx=None`）处抛出 `TypeError` |
| `LEG-02` | `test_leg02_max_depth_terminate_flag_not_collected_by_end_set` | `decide_branch()` 在节点深度达到 `max_depth` 时设置 `terminate_flag=True` 而不设置 `end_flag`，`get_end_set()` 漏收该节点 |
| `LEG-03` | `test_leg03_prune_merge_drops_merged_mode_probability_mass` | `prune_merge()` 合并拓扑相似模态时只保留首个模态概率（0.6），被合并模态概率（0.4）未累加，概率质量不守恒 |

此外：

- `TestBaselineSourceFreeze` 校验核心路径相对 `main` 的 `git diff` 为空，并核对 11 个核心文件 Blob SHA 锚点。
- `TestFrozenBaselineFixtures` 校验冻结 `summary.json` 与全部单帧 `.npz` 可加载、字段完整、覆盖全部 4 个 demo、数值无 NaN/Inf、场景树与轨迹树结构合法。

## 7. M0 准出核对清单

- [x] 原始 `planners/mind/` 与 `planners/ilqr/` 零改动（`git diff main` 为空，Blob SHA 一致）
- [x] 非侵入式采集脚本支持全部参数并通过小样运行（`demo_1`，230 步）
- [x] 4 个官方 demo 完成闭环采集并落盘真实结果
- [x] 冻结 fixtures 覆盖 4 个 demo、总大小 ≤ 5 MB
- [x] 缺陷复现测试 LEG-01/02/03/07 全部通过
- [x] 中文基线报告完成
