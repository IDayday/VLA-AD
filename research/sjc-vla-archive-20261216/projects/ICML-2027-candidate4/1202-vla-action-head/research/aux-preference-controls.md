# 同一低分边的梯度路径对照

既有 `ContinuousActor.observe` 由同一观测产生共享表征 h 和八姿态计划 p。九臂共用行为克隆、固定训练库 teacher、0.10 保护带的物理阈值损失。残差 R 使用既有 `TrainingOutcomeHead` 结构和零初始化的标量末层。部署只保留单次前向的策略头。 [实现](../src/aux_preference_train.py)

## 九臂和共用边

| 实验臂 | 低分监督 | 低分监督的梯度路径 |
| --- | --- | --- |
| high_only | 无低边附加项 | 无 |
| physical | 物理相似度 | p 及其上游 h |
| residual_stop | 真实符号，物理相似度加 R | R 与共享 h |
| residual_joint | 同一真实符号、同一前向评分 | p、R 与共享 h |
| shuffled_stop | 同边置乱符号，物理相似度加 R | R 与共享 h |
| shuffled_joint | 与 shuffled_stop 相同的置乱符号和前向评分 | p、R 与共享 h |
| residual_detached | 真实符号，物理项和 R 输入均停止到策略的梯度 | R 自身 |
| free_critic | 真实低边与自由标量读出 R | R 与共享 h |
| component_bce | 同菜单全候选的 14 个 v1/v2 分项 BCE | 常规分项读出及共享 h |

四格对照的初始 actor、R、动作、边、边权和随机数流一致。真实与置乱各有一个停止 p 梯度和一个保留 p 梯度的版本。置乱仅重排每场被选中低边的符号，保留符号数、幅度、原边端点及原始绝对分差。只有一种符号或仅一条边的场景维持原符号，实际变化率单独记录。自由标量读出同样零初始化。分项 BCE 保留该基线的随机初始层和全候选监督，标签与低边监督不同。

共同候选菜单按原动作 ID 排序去重，每场低边两端均严格低于最大原分数减 .10，原分差至少 .15。专用 RNG 给符合的无向 ID 对生成优先级，取至多 16 条。场景、选边和符号置乱各用独立随机源。所有臂生成并散列相同的场景和动作、教师动作、真实低边和置乱标签，含 high_only 与 BCE。首批和整段哈希随产物发布，并记录有效低边、符号改变及重合边计数。

D(p,a) 是既有 32 维物理坐标中半平方距离。纯物理评分为 −D，残差臂评分为 −D + R，自由读出仅用 R。低边以评分差除以物理动作间距与共同 margin .25，再按真实绝对 q 分差加权计算 softplus/log(2)。间距下限 .05，物理重合的不同 ID 仍参加边诊断。共同高层系数 .078379、低边系数 .111915 和常规 BCE 系数 .30 在配方中固定。BC 与 teacher 的权重沿已登记的共同设置。

策略与辅助头各使用 AdamW，分别按范数 5 裁剪。既有主训练入口将 actor 和可选 critic 合并裁剪。本次所有臂统一采用独立裁剪，防止完全截断残差通过辅助梯度范数影响策略。跨实验比较须记录这项优化器差异。 [既有联合裁剪](../src/continuous_train.py) · [本实验独立裁剪](../src/aux_preference_train.py)

## 两阶段 GPU 验收

在任务包目录执行，复跑需使用新输出根。第一阶段验证实际训练样本在前两次更新的梯度路径。第二阶段通过正式训练入口，验证完整短程训练、只读 TUNE 前向和产物的一致性。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/usr/local/bin/python

"$PY" -B src/aux_preference_train.py --audit --device cuda:0 \
  --recipe config/aux-preference-smoke.json --out runtime/aux_preference_routing_recheck

"$PY" -B src/continuous_grid.py --grid config/aux-preference-smoke.json \
  --trainer src/aux_preference_train.py --out runtime/aux_preference_grid_recheck --devices 1

"$PY" -B src/aux_preference_train.py --recipe config/aux-preference-smoke.json \
  --verify-grid runtime/aux_preference_grid_recheck
```

正式配方九臂×三个固定 warm actor 和种子，共 27 个独立试验。每臂 7,200 步，每步 40 对场景、120 个候选槽，共 576,000 场次。使用 85,813 行 TRAIN、8,192 个固定库轨迹、原 DriveSuprim 与 DAWAM 标签、冻结 64×1536 的原始 VLM 表征。17,475 行完整 TUNE 只发布当前观测下的单计划预测，训练入口不读 TUNE 目标，每臂仅持久化策略权重与诊断。显存中的完整 TRAIN/TUNE 表征及训练侧双协议打包标签约 37 GiB/进程，激活和优化器另计。预设一设备一臂，实际节点由任务所有者调度。 [正式配方](../config/aux-preference-confirm.json) · [小门配方](../config/aux-preference-smoke.json)

```bash
"$PY" -B src/continuous_grid.py --grid config/aux-preference-confirm.json \
  --trainer src/aux_preference_train.py --out runtime/aux_preference_confirm --devices 16

"$PY" -B src/aux_preference_train.py --recipe config/aux-preference-confirm.json \
  --verify-grid runtime/aux_preference_confirm
```

最终验证器逐种子核对曝光签名、低边计数、教师身份和输出 SHA，并要求全部截断与仅高层的 actor 张量与 TUNE 单计划逐位相同。本轮只运行单卡工程门，没有提交正式训练、评分或外域作业。

### 真数据验收结果

DSW 单卡用 64 场 TRAIN 和 64 场 TUNE 工程语料。九臂各 4 步、32 个训练场次，首批 BC、teacher 与高层损失逐值相同，首批和全程的场景/动作、teacher、边及置乱的 SHA 全部对齐。首批从 16,659 条合格低边中选 128 条，置乱改变其中 58 条的符号。全程选中 496 条，覆盖 31/32 场次，其中 224 条改变符号。所有臂输出 64 条有限单计划，无辅助头部署权重。

在零残差时，真实 joint 与纯物理臂的低损失和全 actor 梯度逐位一致。真实和置乱四格的初始 R 张量也逐位一致。对同一符号条件，stop/joint 低分前向相同，R 全部参数的首批梯度逐位一致。第二更新时，真实 stop 的 p 梯度为 0、h 梯度范数为 2.94×10⁻⁵，置乱 stop 分别为 0、1.88×10⁻⁵；真实 joint 与置乱 joint 对 p 的梯度非零。完全截断臂的 R 本身仍取得梯度，四步后该臂与 high_only 的整个 actor 张量和 TUNE 预测逐位相同。上述结果验证梯度路由与公平预算，尚无正式成绩。 [完整工程回执](../records/aux_preference_dsw.json)
