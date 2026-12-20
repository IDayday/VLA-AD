# 服务器任务单　复原旧候选，检验价值头读取了什么

[研究依据](README.md) · [原实验复现](../noisemap21-direct-results/REPRODUCE.md) · [本轮入口](run.sh)

## 0　输入与优先次序

用 2cf6a9b 的同一私有实验环境。G 是仓库，P1 是原始全量实验根，NEW 是 fc35ede 私有回放根，Z 是**已经完成** 2cf6a9b 的工作目录，含 main/models/top1、main/live、view/direct。OUT 为本轮新建的独立私有目录。路径均为绝对路径。保留原来的 QROOT、NAV8、FEATURE_LOCAL、HIGH、IL_CKPT、BANK_ROOT、METRIC_ROOT 等设置。下文用 bash。先回传无须训练的 previous，CPU 拟合与 GPU 复原可以并行，复原失败不应卡住其他工作。

```bash
set -euo pipefail
umask 077
export G P1 NEW Z QROOT NAV8 FEATURE_LOCAL HIGH IL_CKPT BANK_ROOT METRIC_ROOT
export OUT="$P1/scene-value-e200-run01"
export P="$G/research/recogdrive-pareto"
cd "$P/noisemap22-scene-value"
bash run.sh check
bash run.sh previous
```

- check 先检查原回传、[独立复算](evidence.py)和 11 项本轮 CPU 测试。测试数字来自合成样本。不要把它们写进实验成绩。若旧 view 缺失，用原说明中 restore.py 从原分片恢复到新目录，并让 Z 下的 main 与 view 分别引用对应的只读材料，勿覆盖已有归档。
- previous 只需要 Z 和 P1。它校验 K=1、16 的旧分片和 SHA，复算交付结果、按 PDMS 公式分解欠分、两两相同选项数。原 [audit.py](../noisemap21-direct-results/code/audit.py) 对二维 np.where 的结果取 len，得到轴数 2。旧 matched_pairs 不能用来判断一致率，原始 S 和配对区间不受这个计数影响。新 [delivery.py](delivery.py) 直接计数布尔掩码并比对同一槽位的轨迹与原始输出。
- 先上传 previous.json。比较三个旧模型已交付输出的事后最高分和用另一把键选择模型的回报。前者若涨得多而跨键收益小，说明模型分歧不易稳定兑现。两者只看三个赢家，不能推断全部 16 条。

## 1　GPU 复原真实 91/137 候选，独立于新头训练

```bash
bash run.sh recover
bash run.sh rescore --workers 14
bash run.sh report
```

单进程示例。多卡时把第一行改为每个进程 `CUDA_VISIBLE_DEVICES="$card" bash run.sh recover --rank "$rank" --world 32`，rank 为 0 至 31，全部分片到齐后仅执行一次 rescore 和 report。若需恢复只补缺片，保持原 world，已有分片不覆盖。重建后无需对每个旧头重复生成。

- [rebuild.py](rebuild.py) 复用原始随机流、D0-200、逐槽 solo.solve，记录同一池中三组旧权重的预测。先检查三臂每一行每个键的选中索引、类别、轨迹逐元素等于原分片。再用同槽两键一组的原回放方式，复算各槽的真值，三臂已交付的九项输出必须完全一致。若失败，检查代码版本、权重、设备精度、模拟批形状、噪声顺序，不能沿用“已复原”的结论。
- 此诊断额外生成 8,192 条并评分 8,192 条，只允许评价旧头。任何选轨、训练、定轮和超参均不得读取这些真值。重建不重算 K=1 的假想候选。reconstructed.json 给出现场池的 max S、max R、原始 90 分和 W90 捕获率、Top-2/4/8 上限、零分错选、大额遗憾和四项扣分。三组交付数值须回到原 85.39、85.34、85.51。尚未复原的 96.52 只来自旧缓存，不能作为复现门槛。

## 2　CPU 构建分段特征、拟合与同池测评

```bash
bash run.sh build
bash run.sh fit
bash run.sh audit
```

- build 读取已有 FEATURE_LOCAL/vision.dat 的 bfloat16 位模式。按行核对 VLM 索引签名、全局均值与旧观测。8,192 行约读 70.5 GB，train.npz 约 1.41 GB，建议在节点本地盘运行。audit 另构建 256 行 panel.npz。旧缓存缺失时按原流程恢复，禁止从轨迹或评分反推特征。
- [scene.py](scene.py) 用原 6,546 帧拟合，1,646 帧内验证，按日志隔离。8 类 × 3 键，失败保留。K=1 仅用观测，真实效用按键求均值，K=16 每类无放回抽两条。验证排列与上轮相同。每组 24 轮、批量 128、初值 19/37/71，与上轮同一训练配置和 Top-1 选模。每个预算 7 组，共 42 次拟合。头独立选轮，三头预测平均后取最大。每组固定输入和目标，禁止根据外部 256 帧选轮。若需拆分，fit 可按 `--arms global_mse token_mse` 等互斥集合分别启动，全部到齐后统一 audit。已完成权重不覆盖，中断时在新 OUT 内引用只读 train.npz 并重新启动缺失臂。
- [audit.py](audit.py) 验证三组旧模型的缓存指标与旧表一致。使用前 32 键四个同池排列评估多选一，最后 16 键估计单次分布。K=1 的 reference32_minus_chosen 是额外 32 键按类取均值选请求、换 16 键执行后的差，带额外信息且有估计误差，不是绝对上限。缓存键与现场 91/137 分表报告。

| 固定组 | 比较 | 解释 |
|---|---|---|
| state_mse | 对 global_mse 和旧 MSE | 不直接读序列、隐层及先验。K=16 保留提案，提案可间接携带场景信息 |
| global_mse、token_mse | 相同网络不同信息 | 主比较。分段输入能否改善泛化 |
| global_direct、token_direct | 同一输入下对 MSE | 软选择目标的增益及其与信息的交互 |
| global_part、token_part | 同一输入下对 MSE | 分项欠分监督能否减少大额错误 |
| token_*_swap | 保持原观测、候选及权重，错配另一个日志的分段 | 依赖性检查。测试时干预，不能用作部署方案 |

### 读 audit.json

- levels 为日志等权水平。differences 给出新减旧、token 减 global、同输入变目标及差中之差。interaction_part 等于 (token_part−global_part)−(token_mse−global_mse)。所有三元组为均值和日志配对 95% 区间，乘 100。一次生成与多选一分别读。结果按训练内验证选轮，外部表做机制诊断。
- S90 只看原始分数，W90 还要求 F=1 且实际行为等于请求。supply 是池内有至少一个的比例，miss 是池内有但没选中的全体比例，capture_pct 是日志等权均值之比并按日志配对重抽。若有重抽分母为零，报告空值。avoidable_zero 和 avoidable_low 为池中存在 90 分且赢家为零或低于 60 分的比例。large_loss 是单池遗憾至少 30 分的事件对全体均值的贡献。selected_bias 为赢家预测分减实得，和全部候选 MAE 一起看。
- class_loss、within_loss 是同一方法距事后最优的两项差。switch 对同池的两个评分器交叉使用赢家类别与类内排序，按先换类别和先换类内规则两种顺序平均。两项相加严格等于新减旧。用于判断真实提升来自更好的跨类决策还是同请求内比较。net_* 四项是相对同一最高 S 的逐项净欠分，可正可负，总和等于 regret。
- 若 Top-4 的最高 S 已接近全池最高 S，优先让前四条再查询更精细的局部特征。若高分轨迹在 Top-4 前已大量丢失，应先改初筛。若换输入和目标都失败，先核对各类标签重复键方差、训练与现场提案差异，再考虑重新导出真实图像掩码或增加监督。先不要用不断扩 K 替代诊断。

## 3　冻结配置，现场只交付一条

优先执行 global_mse 与 token_mse 两个预算的现场配对。之后复验 Direct、Part，state_mse 保留缓存对照。以下单卡示例运行六组，每个 K 每臂独立生成，K=1 每臂 512、K=16 每臂 8,192，各自只评分 512 条。两组主比较合计 17,408 条生成和 2,048 条交付回放，六组合计 52,224 条生成和 6,144 条交付回放。另列第 1 节诊断成本。

```bash
for k in 1 16; do
    for arm in global_mse token_mse global_direct token_direct global_part token_part; do
        bash run.sh generate "$arm" "$k"
        bash run.sh score "$arm" "$k" --workers 14
        other=()
        if [[ "$arm" = token_* ]]; then
            other+=(--other "$OUT/live/global_${arm#token_}-$k")
        fi
        if [[ "$arm" != *_mse ]]; then
            other+=(--other "$OUT/live/${arm%%_*}_mse-$k")
            if [[ "$arm" = token_* ]]; then
                other+=(--other "$OUT/live/global_mse-$k")
            fi
        fi
        bash run.sh compare "$arm" "$k" "${other[@]}"
    done
done
```

多卡只对 generate 追加 `--rank "$rank" --world 32`，按上一节相同方式隔离设备与汇总。新现场计时含序列转出及分段，仍缺 VLM 提特征和模拟器回放，不作端到端速度。每次 K=1 只生成一次，K=16 交付原候选，不重抽，不用真值筛选。旧基线从 Z/view 和 Z/main 恢复。相同槽位必须得到完全相同的候选及九项模拟器输出。

## 4　验收与回传

1. 主结论按每个预算的 token_mse−global_mse 单列，补相对 K=1 旧 MSE、K=16 旧 Direct 的差。再列直接效用和分项监督的同输入差及交互。报告 S、NC、DAC、TTC、P、F、W、WS、W90，返回每臂真实总调用数和计时。只有配对区间下端高于零才称本面板有明确正效应。旧 D0、V3、FullR、IL、A 继续列出。
2. 若 token 胜过等容量 global、错配使收益减弱，且扣分和漏选同步改善，支持新增序列信息有用。若换目标两种输入都有效但换表征无收益，优先改目标。若只有二者结合有效，报告交互。未通过检验只能说明此实现证据不足。不能把同池最大值当可部署目标，也不能将本面板当正式 NavTest。
3. 保留旧保护要求，分别对 D0 和同预算强基线检查 F、W 差下端各不低于 −1 个百分点，WS 不低于 −0.5 分。未达标保留旧策略。对预先锁定的主方案再做更大日志面板和独立 D0-37/71 复验，逐一重新建立相应生成器的训练表与摘要。若使用既有 992 帧必须先核查日志与 256 帧面板的交集，独立的未用日志另报。本版严格绑定原 D0-200，不能通过取消哈希检查套用到新权重。
4. 分三批回传 previous.json 与 reconstructed.json、audit.json 与训练曲线及选轮、新现场比较 JSON 和输入摘要。以独立结果目录提交并更新上级 EXPERIMENTS.md。所有原始日志、标识、模型、私有路径、逐条标签、分段和轨迹留在私有环境。若复原卡住，单独交代差异所在和受影响的比较，其余组继续运行。
