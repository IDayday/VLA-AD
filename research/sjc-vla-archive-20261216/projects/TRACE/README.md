# TRACE

Teacher-guided Recovery at Critical Events for Closed-Loop Driving VLA。研究任务与产出见 [研究导航](doc/研究导航.md)。

## 仿真与模型资产

| 资产 | 路径 | 用途 |
| --- | --- | --- |
| 团队 WorldEngine | [使用说明](/mnt/data/WorldEngine/README.md) · [验收报告](doc/work-output/1215-worldengine/report.html) | 真武 810E 闭环渲染、批量导出、BWM 及 NAVSIM v1.1 与 v2.2 单阶段评价。当前可用场景见 `bin/we inventory`。 |
| TRACE 的 WorldEngine 加速与采集 | [任务版入口](1215-worldengine-throughput/README.md) · [报告](doc/work-output/1215-worldengine-throughput/report.html) | NR 评测及同世界多起点采集，按需保存低分决策。 |
| 团队 AlpaSim / AlpaGym | `/mnt/data/alpasim/0.197.0-ppu22/` | AlpaSim 0.197.0、团队 PPU 环境、控制器与评测器。入口见 [README](/mnt/data/alpasim/0.197.0-ppu22/README.md)。 |
| NuRec 26.01 场景 | `/mnt/data/alpasim/datasets/NuRec-26.01/all-usdzs/` | 团队共享 USDZ，包含 875 个 V5 评测场景。固定范围以 [eval875 清单](/mnt/data/alpasim/0.197.0-ppu22/public/manifests/nurec-26.01-eval875.csv) 为准，V5 导航在团队版 `public/alpasim/data/nav/v5_anonymized/`。 |
| NavSafe-∞ 数据 | `/mnt/data/NavSafe/` | `full_test/` 为 280 个场景，场景内 `arrow/` 提供自车、参与者、地图和灯态，USDZ 用于渲染。`asset/` 和 `gait_bank/` 是编辑场景使用的资产。 |
| NavSafe-∞ 参考评测 | `/mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation/` | 师兄的只读参考。查看 [DLC 记录](/mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation/dlc_deployment/README.md) 和 `run_scene_attempt.py` 获取协议及成功计分判据。 |
| PDM-Closed | [任务内源码](1210-batch1-pufferdrive_teacher/vendor/NavSafe-infty/navsafe/policy/state/pdm_closed.py) | NavSafe 原生规则规划器，注册名 `pdm_closed`，评测参数 `--checkpoint none`。基线固定到 [上游提交](https://github.com/VAIL-UCLA/NavSafe-infty/commit/d282f972fb9f85f13e945fdbefe340f68507104c)。 |
| PufferDrive 3.0 | `/mnt/LLM_weight/Emerge-Lab/PufferDrive-3.0/k_scaled_0036_1000/` | Pisco Sour 使用的 checkpoint。目录内有 `final_model.pt`、`config.yaml`、许可证及 [来源与校验](/mnt/LLM_weight/Emerge-Lab/PufferDrive-3.0/k_scaled_0036_1000/SOURCE.json)。 |
| Alpamayo 2 Edge | `/mnt/LLM_weight/nvidia/Alpamayo2-Edge/` | NVIDIA 原版权重。团队 SDK 在 `/mnt/data/alpasim/0.197.0-ppu22/public/tools/alpamayo2-edge/`，NavSafe 入口见 [视觉适配](1210-batch1-pufferdrive_teacher/code/navsafe_edge_policy.py)。 |

共享资产按只读使用，实验缓存、评测结果和运行记录写入任务包。AlpaSim 使用团队版运行时、控制器和评分器。NavSafe 使用上游评测代码及团队版 `bin/nurec-ppu`，评测入口见 [NavSafe 启动脚本](1210-batch1-pufferdrive_teacher/code/navsafe_eval.py)。DLC 提交和监控使用 [公共计算池](/mnt/workspace/compute-pool/README.md) 与 [排队节点等待器](/mnt/workspace/dlc-job-monitor/README.md)。

## 第一批实验产出

- [第一阶段 AlpaSim eval875 特权教师正式验收](1210-batch1-pufferdrive_teacher/output/privileged875/scored/ACCEPTANCE.json)
- [第二阶段 PDM-Closed 的 NavSafe-∞ 全量验收](1210-batch1-pufferdrive_teacher/output/navsafe/dlc-native-full280/ACCEPTANCE.json)
- [第三阶段原始 Alpamayo 2 Edge 的 NavSafe-∞ 全量验收](1210-batch1-pufferdrive_teacher/output/navsafe-edge/dlc-full280/ACCEPTANCE.json)
