# Qwen-Drive-1.0 基础设施接入

## 范围与验收

- 固定 Qwen 官方代码提交与 Hugging Face 权重 revision。IL 使用官方 `planner-sft`，RL 使用 `planner-rl`，两者共享一个驾驶 VLM。保留下载文件的来源、字节数和摘要。
- 单卡验证两套规划头的真实推理，固定种子并记录模型模式。NAVSIM 使用官方 v1.1 navtest 与 PDMS 的小样本。AlpaSim 与 HUGSIM 在真实场景中复用已工作的环境和服务，使用单候选，核查模型输出、仿真执行及评分。正式全量实验另立计划。
- 以现有 DSW PPU 为冒烟环境。新增工具、环境、缓存、权重及输出归 Qwen-Drive，外部资产只读。正式多卡接入遵循共享计算池流程。

## 阶段

1. 核对团队和师兄资产、固定发布版本并校验权重下载。
2. 建立独立模型环境，检查上游输入、输出和本地 PPU 实际算子。
3. 验收 NAVSIM；为 AlpaSim 和 HUGSIM 接入统一的规划入口，验证相机、历史位姿、导航、坐标、时钟和评分。
4. 记录验证证据与适用范围，更新基础设施手册与正式报告。

## 固定配置

| 项目 | 本地接入 |
| --- | --- |
| 官方代码 | `28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0` |
| 规划权重 | `28484089a7cc8c335cf5089fb0745cf7c49b6eaa`，共享 VLM、IL 和 RL 的三个 SafeTensors 文件 |
| 推理配置 | BF16、SDPA、reasoning planning、单候选，冒烟种子 20261125 |
| NAVSIM v1.1 | navtest 三个 token `0000548db87959c2`、`00016f8b45c25a1d`、`0004474e9e3f5470`，取预测 0.5 至 4.0 秒的八个位姿，复用团队 v1.1 PDMS |
| AlpaSim | 现有 Alpamayo 原生 NuRec 26.10 服务和 NuRec 26.01 数据，默认已验证的录制导航 clip `clipgt-026d6a39-bd8f-4175-bc61-fe50ed0403a3`。本地测试控制步长 0.1 秒和 2.2 秒记录预热 |
| HUGSIM | 小写共享数据、HUGSIM `62c690d39fd90020e68a196bd8bcc1c4d4191f2e`、GSplat `88f2a40c4e2f6bafde2beeaba6c43bbb0ccb1f5f`，沿用 `corrected_heading_v1` 和官方 HD-score |

闭环采用当前 DSW 的 PPU-ZW810E 和 PPU SDK 2.0（CUDA 12.9）。将 Alpamayo 已有的 CUDA 13 渲染扩展按同一来源重建到项目目录，逐项验证加载和实景。HUGSIM 在启动时用首帧和初速补齐历史，真实观察足够后使用真实图像和位姿。AlpaSim 在 10 Hz 相机流中取四个相隔 0.5 秒的 RGB 观察，按相机时刻对齐自车位姿。

## 已验收证据

- 权重摘要、发布版本和文件列表见[权重清单](../weights/Qwen-Drive-1.0-4B/manifest.json)。
- NAVSIM 的三条实测轨迹均进入 v1.1 PDMS。见 [IL 评分](work/navsim-il-dsw/pdms.json)和 [RL 评分](work/navsim-rl-dsw/pdms.json)。
- HUGSIM 在当前 DSW 的 CUDA 12.9 构建上跑完同一个真实 PandaSet 场景。见 [IL 回执](work/hugsim-il-dsw-v2/episode/COMPLETE.json)和 [RL 回执](work/hugsim-rl-dsw-v2/episode/COMPLETE.json)。
- AlpaSim 的 IL、RL 两套驾驶服务已用保存的真实三相机和位姿记录通过 [gRPC 回放](work/alpasim-grpc-replay/receipt.json)。渲染与闭环以本地实景回执为准。
- AlpaSim 在当前 DSW 重建 NuRec 与 GSplat 后完成同一真实场景的两轮闭环。两轮各 45 个仿真步、23 次非空模型轨迹，三路 RGB 与官方评分均通过回执核对。见 [IL 回执](work/alpasim-il-dsw-v2/acceptance.json)和 [RL 回执](work/alpasim-rl-dsw-v2/acceptance.json)。

[正式报告](../doc/work-output/1125-qwen_drive_integration/index.html)汇总三套单卡小规模验收。全量评测的规模、场景清单和对照配置将在对应任务中固定。

## NAVSIM v2 补充适配

- 复用当前 IL／RL 权重与单候选 reasoning planning。评分固定到共享 NAVSIM v2.2 devkit 提交 `359c7f72304bfa8273e754224a213d3751bd2340`，轨迹仍取 0.5 至 4.0 秒的八个位姿。
- NAVTEST 采用单阶段、日志回放交通。用含一对相邻时刻的三条真实样本验收逐帧评分、跨帧 extended comfort 和最终 ePDMS。
- NAVHARD 采用官方两阶段映射和反应式 IDM。验收一个完整映射组，包含两条第一阶段原始记录及五对第二阶段合成记录。原始记录仍读取原生 nuPlan DB，合成记录用发布数据提供的四个相机时刻与自车状态，将自车历史插值到 10 Hz。
- 评分结果、采样口径和适用范围并入原正式报告。本次使用 DSW 单卡冒烟。

两套规划头已按同一批输入通过 ePDMS 验收。NAVTEST 各评分三条记录，其中一条具备相邻预测并参与 extended comfort。NAVHARD 各评分同一完整组的 12 条记录，按官方权重核对两阶段聚合。另清点了 225 组共 5,912 条输入的三相机文件、历史帧索引和缓存路径。原 v1.1 六条保存预测重新评分，结果逐项一致。见 [v2 验收回执](work/navsim-v2-smoke/acceptance.json)、[官方聚合对照](work/navsim-v2-smoke/parity.json)和[输入清点](work/navsim-v2-smoke/navhard-input-audit.json)。
