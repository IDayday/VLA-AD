# 执行单　两条线并行，分别锁定结论

[研究判断和公式](README.md) · [27 环境和实测](../noisemap27-intent-results/REPRODUCE.md) · [原训练链](../noisemap20-stage2/grpo/REPRODUCE.md) · [23 的现场协议](../noisemap23-scorer/SERVER_CODEX.md)

本轮新增两组离线训练、四路现场单条解码、原池复评、旧 52 组转换诊断和六组在线更新入口。CPU 复算与单测已通过。服务器私有数据、PPU/GPU、跨卡归约、实际耗时和长训尚未验证。请先完成原组复现和两个更新的接口验算，再按完整日程跑。不要另开几十种短跑来挑组。

## 0　准备

使用原分支最新包含此目录的完整工作树，沿用 27 的可信训练环境，保留原地图、V1 模拟器及数据路径。先查验输入身份。只对可信归档反序列化。路径均为绝对路径，OUT 独立于旧工作目录和仓库。每次新实验用新根，续训沿用同一根。检查存储、CPU 工人数及特征缓存读取速度。长训每个进程另启四个模拟器进程和两个预读线程。

- G 为仓库，P1 有原 design 和 attribution/e50/frozen。QROOT、BANK_ROOT、METRIC_ROOT、TRAIN_FEATURES、NAV8 以及 R、HIGH、IL_CKPT 等沿用原作业环境。FEATURE_LOCAL 要能读取全量 103,288 行的 2,800 × 1,536 表征和状态。核对 NAV8 的顺序摘要。
- NEW 是 fc35ede 的 full 与 pool 等归档，Z 是 2cf6a9b 的原根，OLD 是 23 的 Dense4096、extra、recovery/rebuilt 等。R26 需有 dense/manifest.npz、dense/vision、dev.npz 和 dev-vision。R27 指向 27 的私有输出，有 current/value 与 p2。旧根只读。课题二长训不需要课题一新路由。
- 所有脚本用 bash 调用。以下为单机顺序示例。将 OUT 设到有配额的私有空间。公开复算 check 只需仓库、Python、NumPy 和 PyTorch。

```bash
set -euo pipefail
umask 077
export G P1 NEW OLD NAV8 FEATURE_LOCAL R26 R27 Z QROOT BANK_ROOT METRIC_ROOT
export TRAIN_FEATURES R HIGH IL_CKPT
export P="$G/research/recogdrive-pareto"
export OUT="$(dirname "$P1")/noisemap28-run01"
cd "$P/noisemap28-research"
bash run.sh check
bash run.sh plan --cohort full
bash run.sh convert
```

convert 从原 52 份权重读取每组九个检查点，复核全部 468 个贪心读数，无更新、无新增真值。缺归档只阻塞此项。检查 OUT/convert28.json 的 runs 各生成器与奖励组合，优先看 D0-S 下 P4 对 Top-3。J 为部署采样器按概率抽请求，J3 只保留前三后归一，G 为第一名。比较全程、末步、首选变化率、向更好类转移的概率、获得与吐回的分数。若 J 增、G 平，检查变化是否仅发生在非首选类。报告 J3 以免把截断目标当作全支持目标。均在独立于前 32 键的 16 键上复算，但这些日志参与过研究讨论。

## 1　课题一先找到好轨迹

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh fit --arm repeat --workers 4
CUDA_VISIBLE_DEVICES=0 bash run.sh fit --arm partition --workers 4
CUDA_VISIBLE_DEVICES=0 bash run.sh inner --workers 4
CUDA_VISIBLE_DEVICES=0 bash run.sh panel --workers 4
CUDA_VISIBLE_DEVICES=0 bash run.sh rerank --workers 4
CUDA_VISIBLE_DEVICES=0 bash run.sh live --rank 0 --world 1
WORKERS=16 bash run.sh p1scores
```

- 训练沿用种子 19、32,768 帧、每类三键、4,096 次更新。固定 D0 第 200 轮、观测、顺序、宽度及优化日程。repeat 用两次以上 W90 可兑现请求中均值最高的类，缺失就退回均值，标签平滑 0.02。partition 的三事件分类与事件内条件分都使用所有轨迹。主假设是 partition 比同表征 value 减少高估风险，并超过旧 V 的现场 S。repeat 是简化对照。
- OUT/reliable28/inner.json 用 1,646 帧选定每个模型并记录摘要。面板前锁定。panel.json 复核原 16 键的观测决策。rerank.json 只在旧 91、137 两个键上操作，校验原 Q 和候选哈希，先还原 88.80。主方案以 partition 取前三类，在每类两条中照旧 Q 的全池分排序，比较无筛选、V、value、repeat 同口径和前二、前四。完整 16 条都生成、都评分，主方案只有 6 条可胜出。报告筛选后最好分、被删损失、剩余排序损失与最终 S。不能据此宣称降低了生成开销。
- live 逐帧单条调用，六键 270101 至 270106。多卡运行时在各进程指定不同设备、rank 从 0 到 world−1，全完成后只执行一次 p1scores。四路一共 6,144 次单条，解码不读取真值。先复现 Dense4096 86.45、value 86.12，偏差超舍入范围查键、摘要及模拟器版本。live 各子目录的 report.json 给出相对两条基线的日志配对结果。pi 为确定选择的独热向量，不用 max_pi 分析置信度。
- K=1 和 K=16 分表。主指标均为最终一条 S，附 F、W、WS、W90、零分、低于 60、进度、碰撞与驶出道路。记录风险改善和正常进度的贡献。仅控制变好不换榜首。点估计有利但区间跨零就标待复验，禁止靠旧开发组换阈值。若固定池有净增益，用 23 的真实 16 轨流程补六键、逐轨计分，再按同一脚本核对掩码，记录真实时间。这一步要另接新候选与新标签，rerank 不会自动做。若两路均无增益，优先按研究文档做沿候选路径的静态与动态局部风险替换，暂停同输入换损失。
- 确认时加 A 和 neg 各自同预算路由，先等量复训，分开列 K=1 和 K=16。校验吞吐、显存与标签成本。保留原始 A 和原生 D0，不能借助未来反馈、测试集选点或把模拟器当作部署模块。93 是现场目标。

## 2　课题二从 D0-200 做长程更新

| 组 | 请求分布 | 回报与执行更新 | 可回答的问题 |
|---|---|---|---|
| native | 冻结首选，同类 16 条 | 原工程 GRPO 损失，原进度权重和参考约束 | 延续原工程基线 |
| fixed | 冻结首选，同类 16 条 | V1 原分，另外 15 条为基线 | 与 native 比整套训练规则 |
| iid | 依策略独立抽 16 次 | 两个分支都用另外 15 条为基线 | 允许策略更新请求的参照 |
| global | 每类两条 | 路由按八类平均回报及策略概率求和，执行与另 15 条比 | 对 iid 测分层采样和路由积分的组合效果 |
| local | 同 global | 执行只与同类另一条比 | 同采样下隔离信用分配 |
| blend | 同 global | 用历史统计混合两种基线 | 检验执行端的降噪能否产生长期价值 |

native 在共同加载、调度和数值环境中复用旧损失，进度系数 10、采样下限 0.04、计分下限 0.10、BC 从 0.10 到 0.05，KL 0.02。它不等于原论文全训练复现。fixed 以后的五组用原 V1 PDMS，进度系数 5，不加 BC。严格按当前策略独立采五步高斯链，采样和计分下限同为 0.04，潜变量先算完整密度，末步交给模拟器的动作裁剪。每批新采只更新一次，不加 PPO 多轮重放或组标准化。执行梯度估计之后显式除 120，执行 KL 系数 0.02。可训路由有独立 KL 0.02。分块裁剪到 1，AdamW，余弦 1e−4 到 1e−5。原 VLM 冻结，路由只在最后四组训练。blend 的末层探针开销另报。分组估计式及适用条件见研究文档。

```bash
export GPUS=8 SEED=901931
arms=(native iid global local fixed blend)
for arm in "${arms[@]}"; do
  bash run.sh long --arm "$arm" --seed "$SEED" --cohort full --until 2
done
# 检查下面的接口验收。通过后，在同一个 OUT 继续
for arm in "${arms[@]}"; do
  bash run.sh long --arm "$arm" --seed "$SEED" --cohort full
done
```

- --until 是绝对更新数。两步只查同噪声轨迹一致、首轮路由与冻结参照一致、各卡梯度、初始 KL、评分公式、时延、存储和续训，不比较优劣。先拿其中一组用另一个私有根从原始状态连续跑至第 3 步，与原根恢复到第 3 步的参数和统计核对，记录非确定性误差。任何数值不符、非有限梯度、评分参考失配先修接口。每 128 步、每轮末及指定停止点保存 rolling.pt，整轮保留 epoch00 至 epoch20.ckpt。恢复时卡数、代码、输入、种子和日程保持一致。不要让多个作业写同一组目录。
- 单机 GPUS 支持 1、2、4、8、16，分配匹配的可见设备。OUT/long28/full-901931 下各组保留 config.json 和逐步记录。全局每批 64 帧，每帧 16 次。full 用训练折 85,109 帧，每轮轮换补齐 11 行，1,330 步 × 20 轮 = 26,600 次更新，每组 27,238,400 次训练反馈。六组每种子共 163,430,400 次，评估和失败重试另计。full 包含之前 23 的内验证日志，禁用这些日志为 RL 选点。若改 fit 则所有组都改，按 plan 重算，另表。训练先种子 901931，核心对照安排 901932、901933 的完整复验。固定 SFT 种子 19，仅评估 RL 种子差异。
- 资源不足先保全 native、iid、global、local 的完整日程，随后补 fixed、blend，不以短跑成绩淘汰。优先尽早提交长作业，将课题一和旧权重复算放到不同资源上。每 128 步报滑动均值与运行状态。每轮汇报 best16、sampled_S、estimated_policy_S、sampled_F/W/W90、路由熵、梯度范数、KL、无信号比例、混合系数和墙钟。positive_failed 为正优势且未通过 F 占所有槽的比例，计算正优势内占比要用同期累计值除以累计 positive。采样均分与策略加权值要分列。

## 3　评估与发布

各轮权重可一写完即评估。下例在全部完成后顺序执行，生成文件使用独占写。中断时只接着做尚未写出的阶段。多卡时 decode 同一权重用不同 rank 全部完成后再执行一次 score。额外面板另设 panel=extra，独立目录，权重和评估计划预先固定。每个面板内先评 epoch00。

```bash
panel=dev
folder="$OUT/long28/full-$SEED"
evalroot="$OUT/eval28/full-$SEED/$panel"
for arm in "${arms[@]}"; do
  for idx in $(seq 0 20); do
    tag=$(printf 'epoch%02d' "$idx")
    dst="$evalroot/$arm/$tag"
    args=()
    if (( idx % 5 == 0 )); then args=(--forced); fi
    CUDA_VISIBLE_DEVICES=0 bash run.sh eval decode --panel "$panel" \
      --ckpt "$folder/$arm/$tag.ckpt" --out "$dst" --rank 0 --world 1 "${args[@]}"
    bash run.sh eval score --out "$dst" --workers 16
    refs=()
    if ((idx>0)); then refs=(--reference "$evalroot/$arm/epoch00"); fi
    bash run.sh eval report --out "$dst" "${refs[@]}"
  done
done
for edge in global:iid local:global local:native fixed:native iid:fixed blend:global blend:local; do
  bash run.sh curve --root "$evalroot/${edge%:*}" --base "$evalroot/${edge#*:}"
done
```

1. dev 为 256 帧 13 条日志，extra 为 992 帧 31 条日志。两者按开发审计披露，先查日志重合，不拼成独立测试。原全量研究已读过部分验证数据。最终盲评须另锁尚未使用的日志或官方保留评测。每帧 6 次独立 K=1 调用取期望，保留固定键的配对。首轮前核验 D0 单次约 79.86。第 0、5、10、15、20 轮另评同键八类，每帧强制评估时共 54 条计分，另有批量接口丢弃的一条及每任务 3 次标量核验。dev 每组按本日程共 93,696 条计分加 63 次标量核验。单条实测优先，批量偏差单报。
2. 每轮 report.json 的 S 为真实单次贪心输出。强制检查点的 J 为部署采样器下随路由概率抽样的期望。G_grid 是在强制表上取首选，对照 batch_minus_single。paired 中 J 和 G_grid 的 route 与 execution 各将互换顺序取平均，二者之和须等于总变化。这是固定场景下的端点分解，不代表因果训练路径。训练链和部署链的差异还混有场景与键变化，不能用跨面板均值差定位采样器。
3. retention 保留固定分母。slot90 是同帧同类同键 W90，any90 为同类六键至少一次，repeat90 为至少四次，stableW 为六次均通过并兑现。每项分别报 original、kept、lost、added，按全体对应槽或请求计，条件保留率另以 kept / original 算，分母为零报缺失。stableW 和 27 的八键见证类别对双命中定义不同。另按 27 见证集合在起点和末轮复跑原八键双命中，不能用六键值代替。
4. 每个对照输出 curve-vs-组名.json。主读数 S_late 是 16–20 轮平均。S_final、全程归一梯形面积 S_auc、前后半程、达到相同分数的反馈量和时间、F、W90、失去和新增 ≥90 是补充。J 等只在每轮都有强制评估时做面积，否则只报告固定五点。逐种子给出表与曲线，再汇总种子间差异。配对区间按日志重抽 10,000 次，不能代表训练种子波动。重点比较 global 对 iid 与 local 对 global。若只有峰值改善，不能宣称长程有效。若只降方差无实际收益，保留阴性结果。
5. 结果另存为同层 noisemap28-results，更新实验索引。只提交汇总 JSON、图表、命令、预算、版本摘要、失败与偏差记录、独立核验脚本。保留私有权重、输出向量、样本标识、模拟器数据、服务器路径及逐帧明细在受控环境。第一次汇报可以只有接口、旧权重转换和课题一分数，明确标注长训进度与未完成组，不提前作研究结论。
