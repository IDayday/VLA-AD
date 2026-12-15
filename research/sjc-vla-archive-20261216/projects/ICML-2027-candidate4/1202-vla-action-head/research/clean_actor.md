# 自建动作库监督的单次连续动作头

该实验固定 2,048 个不同采集会话的 TRAIN 场景对，共 4,096 个训练场景。每个场景对的两端共享同一组 64 条动作，动作来自 256 条由 TRAIN 专家轨迹建成的自建库。两版标签均由冻结的官方评分器对八个 0.5 秒位姿逐轨生成。训练效用是 NAVSIM v1.1 的 `score` 和 v2.2 的 `score_no_ec` 等权平均。v2 分项按训练函数复算，与官方 `score_no_ec` 全量精确一致。训练与部署入口只引用本任务的 clean 源和冻结模型。 [动作库与场景清单](../manifests/score-clean-4096-512/complete.json) · [双协议官方标签](../results/clean-labels/complete.json)

输入组装只选择上述 TRAIN 场景和冻结的 512 个 TUNE 场景。全局行号、场景 token、日志、会话、共享菜单、原始 aux、训练 GT 和文件 SHA 均核对。完整块尚未齐时，工程冒烟可只选两端特征均已就绪的配对。TUNE 快照只持久化观测、身份和有效 mask。其预测不会读取 TUNE 的候选、指标或 GT。两版官方评分独立消费同一份预测 JSON。[数据绑定](../src/clean_actor_data.py) · [评分入口](../src/clean_actor_score.py)

## 对照与推理

| 臂 | 训练信号 |
| --- | --- |
| BC | 专家轨迹监督 |
| Best-of-bank | 从 64 个官方训练效用中选最高者作轨迹教师，与 BC 固定混合 |
| 场内偏好 | 与 Best-of-bank 共用绝对监督，额外按共同自车状态下的视觉条件拟合场内动作差 |
| 跨场位移 | 同样的绝对与场内监督，并加入配对场景间连续轨迹位移投影 |
| 逐场岭回归 | 同样的绝对监督，分别拟合带固定岭约束的逐场目标并蒸馏给同一动作头 |
| 场景错配 | 保持真实绝对与场内标签，跨场项将批内右侧视觉循环错配 |

所有试验沿用同一份样本课程，给定相同训练步数、每步场景对数、每对 64 个动作和同一曝光 SHA。场内与跨场偏好边从菜单前 48 个按观测和动作几何选入的槽抽取。全 64 个槽共同决定训练教师，距离正则为 0。效果对照的分母是连续动作头实际下发的轨迹评分。最佳动作教师、岭拟合、候选身份与官方训练标签只参与损失计算。部署时模型只接收图像槽、mask 和 24 维状态，单次输出 `[8,3]` 自车后轴相对位姿。[动作头与训练](../src/clean_actor.py) · [复用的训练损失](../src/train_direct.py)

接受两种固定视觉表示。384 维沿用此前工程路径，1536 维直接读取公开 VLM 原始末层特征，并由新动作头自行初始化图像归一化及线性层。动作头使用前 52 个图像槽，实际训练输入宽度写入 checkpoint。两条路径的 checkpoint 格式一致，部署时从文件读取输入宽度并严格加载。现存公开 IL 动作头参数未用于新头初始化。[原始 VLM](raw_vlm.md) · [部署接口](../src/clean_actor.py)

## 16 卡正式设置

独立正式配置 `clean-actor-grid16.json` 共 16 个试验，每个试验独占一张卡。六臂共享训练种子 270421、270422，跨场、场内、ridge 和 best-of-bank 另外使用 270423。全部试验共享曝光种子 270419。每试验 800 次更新、每步 32 对，合计 51,200 场景曝光。提交和资源维护沿用公共计算池。[正式配置](../config/clean-actor-grid16.json) · [多卡入口](../src/clean_actor_grid.py)

```bash
src/clean_actor.sh assemble --features runtime/raw_vlm_causal_v1 \
  --root runtime/clean_actor_raw_data

src/clean_actor.sh grid --config config/clean-actor-grid16.json \
  --bundle runtime/clean_actor_raw_data --output runtime/clean_actor_raw_grid --devices 16

src/clean_actor.sh score --protocol v2 \
  --predictions runtime/clean_actor_raw_grid/cross-270421/TUNE-plans.json \
  --scratch runtime/clean_actor_raw_tune_cross-270421 --workers 16
```

v1 用同一份预测文件并改用 `--protocol v1`。此入口的 TUNE 规模是固定 512 样本小面板，结果按小面板标注。该配置支持从已完成试验接续，冻结证明复核数据和代码哈希。现阶段已交付完整入口，正式 16 卡训练与真实 1536 维结果等待运行。

## DSW 工程验收

同一 384 维快照包含 12 个完整配对、24 个真实 TRAIN 场景和 8 个 TUNE 场景。六臂分别完成 6 次更新，每步 4 对，计 48 场景曝光，曝光 SHA 完全相同。每臂生成 8 条有限值轨迹。跨场臂同种同曝光复跑的训练张量和 TUNE 预测逐元素一致。其 TUNE 输出已通过两版官方 scorer 小样本流水。原始 1536 维图像层通过 CPU 形状与连续轨迹检查，实际训练由原始特征清单覆盖后验收。[冒烟总回执](../records/clean_actor_acceptance.json) · [六臂逐运行回执](../runtime/clean_actor_smoke_grid/complete.json)
