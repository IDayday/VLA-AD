# 复核与训练读取

公开包仅需 NumPy 即可执行 `python3 verify.py`。该检查复核完整集与抽样关系、分折、分数门槛、覆盖、采样期望以及一个小型人工例子。它不下载或重建受控数据。

## 来源与范围

使用 [2026-12-19 原始八类轨迹库](../intentcomplete19/README.md) 对应提交 259600d、当时的标签索引及 V1 评分环境。复用 [Stage 2 训练的划分与执行标签](../noisemap19-sft-results/README.md)。每帧 GT 来自 NavTrain 原始日志，在 labels8_19 的 execution 文件中逐一匹配专家记录、行号和原始 float32 计划。遍历 NavTrain 103,288 帧，未使用 NavTest 选阈值。当前 Stage 2 训练折为 85,109 帧，验证折为 18,179 帧，保留此前研究用的四折字段供追溯。

原始地图意图和执行意图均为八类，含义有差异。原库通过车道和连接段等信息定主标签，证据不足时可退为速度标签。Stage 2 执行意图由 V1 控制器跟踪后的八个位姿分类，依赖平均航向与步长，部分弯道可以呈现变道形态。两者都不能证明交通规则允许跨线。归档保留原证据和条件层，未把条件变道升级为严格许可。

## 原始数据复跑

在具有访问权限的原研究环境中，将本目录与 intentcomplete19、labels8_19、dual19、meta、prior17、request17joint、src 并列。沿用 V1 NAVSIM 和 nuPlan 依赖、原始日志清单、地图、训练指标缓存以及历史标签库。以下变量覆盖本地路径。

| 变量 | 含义 |
|---|---|
| V1_CACHE | NAVSIM V1 训练集 metric_cache_train |
| LABEL_ROOT | 已封存的原始标签索引 |
| SFT_DESIGN | 现有 Stage 2 的 design 目录，同级需有 tracked.npz |
| WORKERS | 本地 CPU 回放进程数，按实际空闲资源设定 |

在空的输出目录中执行 `bash run.sh`。若已有封存结果，脚本仅执行校验。新版本需另建目录。全量回放依赖历史私有输入。并发进程写入分片，在验证完成之后才发布高分库。全过程不改变原库、SFT 选择表、模型权重或现有训练进程。

1. ground_truth.py 按原场景顺序复核 GT 的 V1 分数。列顺序为 PDMS、NC、DAC、EP、TTC、Comfort、DDC，数值范围为 0 至 1。展示时乘 100。分数采用固定参照的单条等价计算，NC 和 DAC 为乘法项，EP、TTC、Comfort 的权重为 5、5、2。V1 配置中 DDC 权重为零，本次单列为筛选条件。
2. replay_sample.py 从原始场景等概率不放回抽取 4,096 帧，种子 20261220。回放全部 246,274 个候选及配对 GT。compare.py 的 pilot.json 为初步比较，按执行类别筛选，并测试过整场均低分时的保底选项。
3. score_all.py 按原始行号补算其余 99,192 帧，64 帧一个分片。实际使用两台既有节点的低优先级 CPU，按分片序号奇偶分配，每侧 84 个进程，未占用训练加速卡。脚本也支持单机 all 模式。快速多边形查询按场景号抽查原始实现。merge.py 检查两组不重叠、每条 GT 的七个分量、上轮新增 108,767 条轨迹原始 V1 分量、分数公式及 NavTest 标识无交集。
4. build.py 的 **full.json 是最终口径**。高分库不保留低于 80 的保底项。先检查原有运动学与跟踪筛查以及 V1 五项 NC、DAC、TTC、Comfort、DDC 满分。对至少 80 分的记录，分别按同场景同地图意图和同场景同执行意图计算最高值。与任一相应最高值相差不超过 3 分的记录取并集。每个标签体系在通过门槛后能出现的类都至少保留一个代表。
5. validate.py 根据原库、原始 V1 结果和两个标签表独立复核集合相等、全部位姿、场景、类覆盖、阈值、分折、空帧和采样概率。分数和权重使用 float32 存储。全量 V1 分数表与选择掩码保留在受控存储。

## 抽样口径

每个场景先在可用意图中均匀抽类，再在该类中均匀抽目标。高分子集可选择两种分配。第一种直接在保留的子集上均匀抽类。第二种是读取器默认的混合方式，80% 的抽样概率分给距该场景最高分 3 分以内的主集合，20% 分给整个保留集合。两部分各自按可用意图、类内轨迹均匀分配。主集合包含于整个保留集合，两个权重相加。它们是离线采样概率，不能作为模型最终分数。

full.json 中 per_plan_mean 表示所有记录等权。plan_weighted_by_frame 表示先对每帧的轨迹等权，再对帧等权。balanced_mean 表示各策略下每个有解帧的采样期望再对帧等权。matched_gt 仅在相同帧上计算 GT 均分。gt_fallback_sensitivity 为缺帧按原 GT 分数代入的敏感性计算，实际子集未补入任何额外轨迹。多主类按场景统计，单纯两条记录不要求最小轨迹距离。

## 读取

```python
from high import HighBank
import numpy as np

bank = HighBank(split="train", intent="execution")
rng = np.random.default_rng(17)
frame = bank[0]
target = bank.sample(0, rng)
```

- 默认按官方训练折读取。val 单独访问验证折。navtrain_all 读取所有有高分解的 NavTrain 帧，训练使用这个选项后不得将原验证折当独立留出集。intent 设为 intent 时按原库主类抽样。
- 按行访问返回 token、原始场景行号 row、计划、七列分数、两个标签、条件标志、来源和概率。下标只对应当前折内有解的行。与视觉特征对齐时按 row 或 token 连接，不能将压缩后位置当原始场景号。
- 指定类别可使用 `bank.sample(0, rng, intent=2)`。缺类时返回 None。默认调用的 intent_distribution 为当前分布的类别边缘概率。训练意图路由器时应使用与抽样一致的分布。
- keep_full.npy 是与原始 6,361,295 条计划等长的只读选择掩码。source_id.npy 是高分项在原库的绝对下标。score.npy 的第一列是 V1 PDMS。empty_reason.npy 按全部场景编号，0 为有解，1 为通过合规筛查但全部低于 80，2 为没有通过全部合规及运动筛查的候选。
