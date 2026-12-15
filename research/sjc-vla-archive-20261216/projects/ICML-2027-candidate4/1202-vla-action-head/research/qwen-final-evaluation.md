# Qwen 前视骨干的独立冻结与原生终评

预先登记的两组都完整保留。`scratch` 是五个静态目标各两种子，共 10 头。`rank_levels` 对 `single_level` 是首次从头复制的主对照。`grid` 是四个静态目标各三种子，共 12 头，从该种子的 Qwen 暖头起步，主对照与第一骨干三种子确认对齐。两组独立报告、独立冻结，所有 22 个最终步头都进入正式评价。各 objective 在**本组完整 TUNE 17,475 场**按未舍入 ePDMS、PDMS、较小登记随机种子依序选一个点。没有用 TEST、NavHard、训练中途权重或另一组的分数选模。 [Qwen 前视协议](qwen-backbone-replication.md) · [scratch 配方](../config/qwen-backbone-scratch.json) · [grid 配方](../config/qwen-backbone-grid.json)

## 冻结验收

`freeze` 只打开本组 TRAIN/TUNE 来源、训练回执和两版完整 TUNE 评价。核对训练各头实际 recipe、最终步、初始化、实际场景曝光总数、首批完整曝光 SHA、全程场景动作曝光 SHA、同种子除目标之外的设置一致性及训练源码哈希。Scratch 的初始化为空。Grid 重验三份同 seed 暖头的原 recipe、步数、SHA 和同一实际前视表征來源。22 份权重都实载到 64×2560 的单轨 `ContinuousActor` 并严格检查参数键。Qwen 来源是正式发布 4B revision `28484089a7cc8c335cf5089fb0745cf7c49b6eaa` 与原 LFS SHA。每个视觉块都须证明发布 VLM 的 723 个参数键完整载入并绑定无未来观测清单。

每个头的 TUNE JSON 必须逐键等于全量官方 cohort，恰一条有限 `[8,3]` 轨迹。训练回执 SHA 和官方 TUNE 输入 SHA 必须相符。两版原生 scorer 回执须全覆盖，逐轨 parity 必须通过。按保留的原生逐场表重算标量平均和每个指标实际分母后才选种子。把核验过的最终头复制到新只读文件。每组的 `runtime/qwen_final_v1/freeze/<family>/complete.json` 和 `models.json` 固定真实初始化、训练曝光、TUNE 预测、选择顺序、原生分母和 checkpoint 字节。该入口拒绝部分完成或工程回执。 [冻结与输入校验](../src/qwen_final_evaluation.py)

## 推理与协议

`infer_policies` 使用实际完整 `runtime/qwen_backbone_corpus`。预测仅载入已缓存 `z.npy`、`mask.npy`、`aux.npy` 和 `token.npy`，无未来/专家、候选库、标签或规划专家输入。记录原视觉列、观测文件哈希、全键身份及每个预测的实际冻结权重 SHA。TEST 与 NavHard 分别在 16 卡上按场景分片。每卡同一观测分片复用全部 22 头，合并后再次逐模型复核所有键和有限 `[8,3]` 输出。

| 评价 | 输入场景数 | 主要聚合单位 |
| --- | ---: | --- |
| NAVTEST v1 | 12,146 | 官方 v1.1 PDMS 场景平均 |
| NAVTEST v2 | 12,146 | 官方 v2.2 单阶段 ePDMS，按每模型独立轨迹计算相邻场景 EC |
| NavHard | 5,912 | 官方 225 个两阶段组，450 个第一阶段分支，各自按原交互权重合成 |

原 NavHard 全量为 450 个 16 字符键和 5,462 个 17 字符键。已被任务绑定的 `score_policies.py` 保持 SHA `e6dafe4e0640c582cdee12098855510b949a458942318432edc100b84b7f9ca7`。新包装器在官方验证预测时留存无截断键，只在该版本的 `tokens.npy` 旧 U16 写入点置换整张自然宽度字符串表。实际评分循环、场景再加载、相邻段和双阶段聚合继续执行旧源码。包装器另隔离每协议新缓存，核对逐场表、键顺序、模型集合、仿真状态与每项分母，v1/v2 每版另对 4 场同一 22 模型核验 singleton。两阶段沿用原生逐模型逐轨仿真。原 Qwen 规划专家与多相机版输入不同，未作为这里的对照。 [无损官方评分包装](../src/qwen_final_score.py)

## 结果与配对

正式分析保留各组全部种子、TUNE 选定点、同配方所有种子均值与样本标准差。主对照分别给本组两 objective 的 TUNE 冻结点差，以及同训练种子先配对再平均的差。按录制 session 做 5,000 次块重抽样，NavHard 另对 225 个完整双阶段组重抽样。每个 NavHard 组的首尾场景和续接均隶属同一个录制 session。两阶段分分别从各模型实际权重和原分数重建两侧，回查官方 Stage 1、Stage 2 和乘积分数。模型各自的有效组、两个阶段的有效分支及每项场景分母单列。配对区间仅使用两臂均有资格的组，扣除数显式记录。区间以已经固定的训练种子为条件。两组不合并、不按终评点或种子回头重选。 [配对分析](../src/qwen_final_report.py)

## 已验证的小门与当前状态

DSW 一张 PPU 真实重新提取最小的一个完整官方 NavHard 组 12 场，采用已有正式同源前视 processor。2 个 U16 与 10 个 U17 穿过原图、控制状态、真实 64×2560 特征缓存、两份实际工程头连续预测、原 native 评分与双阶段组聚合，输出键、权重和轨迹状态全在。原有两场真实 TEST 观测分别验证 v1/v2 入口。全部小门只发布覆盖、时间、模型/输入哈希和误差字段。临时场景分与总分在技术检查后移除，未阅看或公布。人工构造的仅 TUNE 种子排序案例核对 v2 优先、v1 破同分及随机种子 tie-break，两个实际工程训练组的 matched-exposure 回执也通过。 [完整组技术回执](../records/qwen-final-official-smoke-v3.json) · [选择与数学自检](../records/qwen-final-selection-structure-v1.json)

交接时，正式 Qwen 特征提取已经产生原计划和部分块。`runtime/qwen_backbone_corpus`、正式两组训练与完整 TUNE 结果尚未发布，因此实际冻结点还没有登记。该条件由现有 `c4-1202-qwen-tune-scratch`、`c4-1202-qwen-tune-grid` 与祖先任务满足后自动触发。不用工程结果补齐正式覆盖。

## DLC 交接

以下第一条只打印八个依赖锁定的提交命令，不入队。第二条由父任务获得正式终评授权后执行。沿用 `src/node.py` 与 `/dev/shm/icml-candidate4-1202-action-head`，因此任务只在用户已绑定节点领取。创建时锁定所有主要源码和配方 SHA。

```bash
cd /mnt/workspace/ICML-2027-candidate4/1202-vla-action-head
bash src/qwen_final_submit.sh
bash src/qwen_final_submit.sh --submit
```

| 后缀 `c4-1202-qwen-final-…` | 已登记依赖 | GPU / CPU / 内存 GiB |
| --- | --- | ---: |
| `freeze-scratch` | `c4-1202-qwen-tune-scratch` | 0 / 6 / 50 |
| `freeze-grid` | `c4-1202-qwen-tune-grid` | 0 / 6 / 50 |
| `infer-test`、`infer-navhard` | 两个 freeze、`c4-1202-qwen-corpus` | 各 16 / 34 / 150 |
| `score-v1`、`score-v2` | `infer-test` | 各 0 / 42 / 180 |
| `score-navhard` | `infer-navhard` | 0 / 42 / 220 |
| `report` | 三个 score | 0 / 6 / 80 |

CPU 评分默认 32 个 worker。以 2 头小门的纯评分 CPU 计时线性外推，v1 约 2.2 核小时、v2 约 5.0 核小时、NavHard 约 35 核小时。32 核理想约 4、9、66 分钟，另计读取 cache、解释器启动、并发带宽、转储、长尾与队列。v1/v2 有多头向量化，线性数值不是目标 22 头吞吐承诺。NavHard 逐轨重载且可能更长。真实 16 卡 head-only 推理还没有计时验收，观测抽取的单卡耗时不用于估算它。各阶段回执在 `runtime/qwen_final_v1/`。正式报告在 `results/qwen-final-v1/complete.json` 与三个配对数组。 [DLC DAG](../src/qwen_final_submit.sh) · [节点执行入口](../src/qwen_final_dlc.sh)
