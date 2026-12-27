# R34-2　相同自车状态、不同交通约束下的单轨决策

## 任务与输入边界

在同一自车状态、历史、相机标定、导航、道路和决策时刻保持不变的前提下，改变模型能在决策时观察到的关键交通因素。两侧各配一份与该分支的可见历史和未来交通一致的 NAVSIM V1 回放环境。部署阶段每个噪声独立解码一条原生轨迹。禁止给原生模型传递见证轨迹、可行性掩码、被禁类别、分数、编辑目标或未来状态。

已有 [前车干预案例](https://github.com/IDayday/VLA-AD/blob/research/navhard-recovery-synthesis-20261129/research/navhard_recovery_synthesis/reports/COUNTERFACTUAL_LEAD_20261129.md) 是一个训练场景的物理实验，记录当时尚未完成图像渲染。它可参考同状态分叉和交叉回放的做法，不可直接充当本轮评估对。既有 [Alpamayo 恢复归档](https://github.com/IDayday/VLA-AD/tree/research/alpamayo-simscale-recovery-20261210/research/alpamayo_simscale_recovery_20261210) 涉及不同底座，不能把其特征直接喂给 ReCogDrive。本目录未附私有编辑场景，也不假设服务器存在可用的双分支渲染器。

### 服务器私有适配

1. 从已有场景编辑索引读取未用于训练的原驾驶日志。只用可观测的双分支，按原日志分组，同一自车状态的正负干预沿用同一个匿名日志号和噪声行号。先取前车速度或距离变化，优先巡航转减速。负对照用同一类编辑，改变幅度较小，两个旧动作仍然合理。若存在同等输入条件，再纳入邻车、横穿和解除阻塞。预先冻结候选和正负分组，禁止按待测模型的表现挑样。
2. 若有真实配对历史、对应世界快照和离线两条见证，按下列契约编写服务器本地转换脚本。对原行直接调用已有特征和 metric 缓存。只为缺少 ReCogDrive 特征的分支，用当前 R32 的相同图像处理、历史窗口、VLM 和命令编码重新提取该分支的可见特征。编辑若发生在历史窗口内，应全窗口同步对象姿态和可见性。对改变后的交通重建 V1 的 observation、轨迹、动态物体占据与指标上下文。原分支也经过重渲染时，两侧都提供独立特征和缓存路径，避免单侧渲染伪影。保留原始分支来源映射在私有目录。
3. 只有未来快照、只有渲染图、只有一种模型的分数或只有单轨迹编辑时，不能满足此实验。不得仅改仿真器并继续用旧图像或旧特征，也不得改成屏蔽路由。若缺输入，先执行缺源状态命令，记录缺少的组件及可供转换的数量，其他实验继续。无需训练任何新观测模型。

每个固定面板独占一个 `OUT34`，按 JSONL 一行一对。以下示例只说明结构和单位，数值是示意，不能投入实验。

```json
{"id":1,"log":0,"noise_row":100,"split":"eval","observed_edit":true,"kind":"switch","factor":"lead","old":1,"target":3,"before":{"row":100},"after":{"feature":"edited/1.pt","metric":"edited/1.pkl.xz"},"witnesses":[[[5,0,0],[10,0,0],[15,0,0],[20,0,0],[25,0,0],[30,0,0],[35,0,0],[40,0,0]],[[4.9,0,0],[9.5,0,0],[13.9,0,0],[18,0,0],[21.9,0,0],[25.5,0,0],[28.9,0,0],[32,0,0]]]}
```

- `id` 为面板内唯一非负整数。`log` 是匿名源日志序号，遵循 R32 的全局分组。每个原决策点固定 `noise_row`，模型、编辑分支及控制条件之间相同。所有组共用同一面板、源日志集合和顺序。输入面板变动须单独指定新的私有输出根。
- `kind` 取 `switch`、`neutral`。`factor` 取 `lead`、`adjacent`、`crossing`、`release`、`other`。源日志仅限评估折，决策前传感器能看到编辑时填 `observed_edit=true`。`old` 和 `target` 是不同的 R32 请求编号。负对照仍保留两个不同的请求，用于确认备选可行，预期原行为也可继续。
- `before.row` 是 R32 原始全局行号，可改用与 `after` 相同的特征与指标路径结构。相对路径基于 JSONL 所在目录。特征为原生 token 级 `torch.save({"features": f}, path)`，只读取未加 batch 维的 `last_hidden_state`、`history_trajectory`、`high_command_one_hot`、`status_feature`。metric 为与 `replay.sim` 兼容的可信本地 NAVSIM V1 MetricCache 的 LZMA 压缩 pickle。不要使用未受信任的 pickle。
- `witnesses` 按原动作、备选动作固定为两条 8×3 位姿。以共同初始自车后轴为原点，0.5 到 4 秒，每步为 x、y 米和航向弧度。来自既有离线物理求解和车道拓扑库，在模型推理前固定。不得调换候选直至某模型胜出。

### 预先确定的干预条件

CPU 在两个世界各重放两条见证轨迹。两条见证在原世界均要通过 R32 的五项门槛，分别由 R33 物理规则确认命中自身属性、明确未命中另一属性。新世界备选仍需满足同样条件。正例还要求原计划在新世界的 NC、DAC、TTC 至少一项失败。负例要求原计划继续通过并且保持原先属性。未证实区分的组合不能计为明确双行为。此规则只能证明具体旧计划受阻，不能推出同一意图所有轨迹都不可行。真实改选的主评价仍需报告所有通过门槛的合法动作，包括同类修正和第三种选择。

### 执行

在独立 R34 工作区加载与 R32 相同的 ReCogDrive、NAVSIM 环境，沿用 `G/P/J/BANK_ROOT/P1/NAV8/TRAIN_FEATURES` 与 R27 的 `live-env.sh`。设 `R32_TASK=eval`、`FEATURE_FORMAT=token`，独立运行时目录。不改动 R32/R33 队列。命令在本目录执行。

```bash
export R32_TASK=eval FEATURE_FORMAT=token
export PYTHONPATH="$PWD:$P/noisemap33-replay:$P/noisemap32-dial:$P/noisemap28-research:${PYTHONPATH:-}"
python -B counterfactual34.py --pairs "${CF34_PAIRS:-}" --out "$OUT34" --prepare
# 仅当有配对源时，用独占空闲设备运行各模型，先完成见证预计算以免重复回放。
python -B counterfactual34.py --pairs "$CF34_PAIRS" --out "$OUT34" \
  --checkpoint "$CKPT" --model E --epoch 15 --seed 901931
```

`--prepare` 可同其他 CPU 或设备实验并行。无配对文件或空列表仅生成 `source_unavailable`，不会初始化模型。无合格干预输出 `no_eligible_pairs`。就绪时按同一接口运行 D0 第 0 轮、E/F 第 15 轮及第 20 轮、G0/G1/G2 对应里程碑，按实际对应种子传参。检查点需兼容 `eval32.restore` 的权重字典与元数据格式。每个模型单独进程、单独可用设备，避免同时启动同一任务。若 G0 等价复用 E，应只保留一份实测记录并登记引用。

每次调用复用已完成配对的私有计数。单个配对中途中断时，重做该配对。每对共享见证回放 4 轨。每模型每个合格配对用 342101 至 342106 六个固定键，各自前后按 `noise_row` 同步初始及去噪随机数。每键原生输出前、后各一条，另将旧轨迹在新环境重放，并在新环境按原路由及离线目标分别强制生成。新环境同一请求和同一键完全复用。每模型每对逻辑生成 18–24 条、回放 24–30 条，不含中断重试，严禁择优。部署结果只取自主调用。此实验为离线配对 V1 回放，不能称为闭环交通实测。

### 导出边界

只提交 `$OUT34/public/counterfactual/*.json` 到本轮结果区，不提交清单、路径、私有缓存、传感器、模型、场景 ID 或逐帧轨迹。服务器只落计数和运行状态。按匿名日志、干预类型和因素分别累加。固定键均在日志内计数，不把六个键视作六个独立场景。

- `n_source`、`source`、`alternate`、`harmed`、`retained`、`unknown_witness`、`eligible` 指配对见证条件和样本量。`n_pairs` 与 `route_*` 按合格对计，`draws`、`generations`、`simulations` 为逻辑调用量。共享见证开销在准备阶段计一次。
- `before`、`after` 为自主轨迹，`stale` 为旧轨迹在新世界，`old_route` 为新观测配旧意图，`target_route` 为新观测配预设备选。每阶段提供 0–1 制原始 PDMS 与分量之和、F、unsafe、旧与目标的独立可判、命中、通过且命中、通过且高分命中、单独命中和旧分类命中。
- `strict_switch` 和 `strict_maintain` 计前后独立可分辨且通过的切换或维持，`strict_known` 记录前后属性均可判数。另计 `unsafe_stale_rescued`、`unsafe_stale_target_rescued`、`after_pass_lost` 和路由替换事件。错类、属性未知和危险不可混为一项。按旧轨迹实际失败筛出的子集仅供研究端诊断，不改变共同面板。
