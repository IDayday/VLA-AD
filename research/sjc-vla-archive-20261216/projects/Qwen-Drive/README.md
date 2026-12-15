# Qwen-Drive 基础设施手册

项目约定见 [AGENTS.md](AGENTS.md)，研究产出入口见 [研究导航](doc/研究导航.md)。

## 模型与环境

使用 Qwen-Drive-1.0-4B 上游推理代码。两套规划策略共用驾驶 VLM，`il` 对应 `planner-sft`，`rl` 对应 `planner-rl`。个人权重副本已弃用。正式权重位于 `/mnt/LLM_weight/Qwen-Drive-1.0-4B/`，原项目目录 `weights/Qwen-Drive-1.0-4B/` 中的 VLM、IL 和 RL 大文件均链接到团队版。固定发布版本和校验摘要见[权重清单](weights/Qwen-Drive-1.0-4B/manifest.json)。

运行入口在 [接入任务包](1125-qwen_drive_integration/PLAN.md)。模型环境使用载体的 Python 3.12 和 PPU Torch，Qwen-Drive 所需 Python 包由任务内的 `prepare_env.sh` 固定。模型使用 BF16 和 SDPA，三套入口默认使用 reasoning planning 并生成一条轨迹。仿真 renderer、控制器和评分器使用各自的进程与依赖。

```bash
task=1125-qwen_drive_integration
python -B "$task/code/fetch_weights.py"
"$task/code/prepare_env.sh"
```

权重准备脚本优先使用团队清单及固定 revision，按摘要核验大文件。锁文件、临时清单及运行输出归个人项目。推理入口默认离线加载。AlpaSim 的 SDK 2.2 通用环境与 NuRec 场景使用[团队版](/mnt/data/alpasim/0.197.0-ppu22/README.md)。

## 三套评测

运行时填写一个新的项目内输出路径。下面的 `il` 可换成 `rl`。

| 评测 | 输入与输出 |
| --- | --- |
| NAVSIM v1.1 | navtest 原始相机、nuPlan DB 和 v1.1 metric cache。输出 50×3 原生轨迹和官方 2 Hz 接口的 PDMS。 |
| NAVSIM v2.2 | NAVTEST 单阶段使用日志回放，NAVHARD 两阶段使用反应式 IDM 和官方映射权重。输出原生轨迹和 `epdms.json`，后者含分项与跨帧舒适度。 |
| AlpaSim | NuRec 26.01 实景及三相机 gRPC，输出 ASL、Evaluator parquet 和验收 JSON。使用兼容的 NuRec PPU 构建。 |
| HUGSIM | 小写 `/mnt/data/hugsim` 的兼容场景，输出逐步回执及官方 HD-score。CUDA 12.9 载体使用项目内重建的扩展，CUDA 13 载体可读取 Alpamayo 的共享扩展。 |

```bash
"$task/code/run_navsim.sh" il "$task/work/nav-example" --token 0000548db87959c2
"$task/code/run_navsim.sh" --v2 il "$task/work/nav2-test-example" \
    --token 00016f8b45c25a1d --token 9d9762d42ff5561d
"$task/code/run_navsim.sh" --v2 il "$task/work/nav2-hard-example" \
    --navhard-group 12f2dccfb88957f9
"$task/code/run_alpasim.sh" il "$task/work/alpa-example" --steps 45
"$task/code/run_hugsim.sh" il "$task/work/hug-example" --scenario pandaset/scene-033-easy-00
```

NAVTEST 可重复传 `--token`，跨帧舒适度需要同一条日志中的相邻预测。NAVHARD 用官方映射的第一阶段当前 token 作为 `--navhard-group` 标识，入口自动补齐整个映射组。NAVHARD 合成记录的四个 2 Hz 自车状态按名义时刻线性插值到 10 Hz。两个协议各自使用对应的共享 v2 指标缓存。

CUDA 12.9 环境下，HUGSIM 使用 [build_hugsim_sdk20.sh](1125-qwen_drive_integration/code/build_hugsim_sdk20.sh) 生成 GSplat 和 simple-knn，并通过 [build_alpasim_sdk20.sh](1125-qwen_drive_integration/code/build_alpasim_sdk20.sh) 的 `tcnn` 子命令生成 tiny-cuda-nn。AlpaSim 在 CUDA 12.9 环境读取项目内的 NuRec 构建，该构建还需要 `gsplat`、`nurec`、`python-ext` 三个子命令。CUDA 13 载体可读取 Alpamayo 的 SDK 2.2 renderer。通过 `QWEN_DRIVE_NUREC_PROFILE` 可指定另一个本地兼容构建。实际验收范围见[本地接入报告](doc/work-output/1125-qwen_drive_integration/index.html)。

默认 DLC 开发环境采用 PPU SDK 2.0、CUDA 12.9、Torch 2.8 和 Python 3.12。NuRec 的 SDK 2.0 渲染入口从项目构建的 `site-packages/` 加载 `debugpy 1.8.22`，两台 DLC 使用同一份依赖和 native 扩展。[运行交接](1126-batch1-baseline/RUN.md)

## 第 1 批基线实验

正式配置、单卡验收和 DLC 交接见[第 1 批 PLAN](1126-batch1-baseline/PLAN.md)及[运行交接](1126-batch1-baseline/RUN.md)。该批 NAVSIM 推理使用官方发布的历史观察数据，将输出交给独立的 v1.1 与 v2.2 评分入口。闭环回执与逐次推理记录支持精确重放，也支持按需提取指定层和 token 的表征。
