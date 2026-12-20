# 服务器首轮任务　直接优化最后一次选择

[研究问题与训练公式](README.md) · [后续独立强化学习研究](EXPLORATION.md)。本轮主任务只需要固定数据，不启动新的 GRPO、G 系列或生成器重训。以下命令在仓库根目录进入本目录。使用 fc35ede 已完成的原私有归档。真实部署结果尚待服务器执行。

## 1　复用既有输入

- 沿用[上一轮执行环境](../noisemap20-value-results/REPRODUCE.md)。G 为仓库根目录，NEW 为已有私有归档，P1 为原全量实验根目录。三个变量均为绝对路径。OUT 是新的私有目录。不要向原归档写入任何东西。
- 拟合使用 NEW/full 下 16 片 train、labels.npz，以及 P1/design 的日志和切分。8,192 帧中 6,546 拟合，1,646 内验证。每帧前三把键 × 8 类，末条 solo 不参加。共 196,608 个评分标签，包含训练内验证。保留失败。校验 SHA、划分、键序和公式。拟合阶段不读外部执行表。
- 零新增生成的缓存评估另需 full/held 分片、routes.npz、pool/D0 的 16 个原始提案分片和 scored.npz。若旧池缺失仍可直接拟合并执行 live，不能由真实评分倒推候选几何。
- 实际调用另需旧环境的 QROOT、NAV8、FEATURE_LOCAL、HIGH、IL_CKPT、BANK_ROOT、METRIC_ROOT 和原模型归档。直接配对基线读取 NEW/direct/D0/scores.npz。不要混用原冻结摘要和等价部署归档的文件哈希。原有生成与评分协议保留。
- 所有真实输入和生成缓存留服务器。这里只上传过代码、公开复算和实验说明。未对私有 GPU、模拟器和缓存做远程执行。

## 2　先运行 CPU 验证

```bash
set -euo pipefail
cd "$G/research/recogdrive-pareto/noisemap21-direct-value"
export G NEW P1
export OUT="$P1/decision-e200-run01"
bash run.sh check
bash run.sh fit
bash run.sh replay
```

命令 check 先复核 fc35ede 的公开表和上次汇总，然后跑本轮八个测试、有限反例、协方差复算。fit 使用 NumPy，按 2 种决策 × 3 种目标 × 3 个初值共 18 次拟合，每次保存按 S 和按误差选出的两个权重。拟合 24 轮、批量 128、AdamW 形式更新，保持同臂公平对照。训练及选模按日志等权。每个种子单独选轮，部署将三次预测平均再 argmax。三种初始化不等于三份独立训练的规划器。

- one 输入 1,760 维场景特征与各请求标识，在八类间选择。三个键的原始效用先取均值。预测不读任何候选坐标。推理只需算一次小网络，随后才生成。
- pool 用原始提案位姿与运动差分。每轮每帧每类从三把键无放回抽两把，共 16 条，在完整 16 项上计算同一个选择损失。内验证固定三轮排列使每条恰好出现两次。各类之间会复用部分噪声，真实执行采用独立槽位，需报告该分布差异。
- 外部只读缓存的前 32 键评估八类均分 K=8/16，4 个固定排列，各臂索引完全一致。末 16 键用于 one，以每把键一次执行估期望，不挑最好的键。每个场景先平均键，按日志配对重抽 10,000 次。缓存 replay 只验证选择，在现场执行前不能宣称跑通完整部署。

`OUT/cache.json` 的 one、pool8、pool16 各有 levels、direct_minus 和 stopping_only。三元组为均值和区间两端，均乘 100。mse/rank/direct 默认按 Top-1 选模，后缀 _error 表示同轮训练按均方误差选模。stopping_only 为 mse/top1 减 mse/error。关键是 direct 减 rank 或 mse，不要把单独更换早停规则的收益归到损失上。

## 3　从观测到单条输出的真实复验

```bash
export QROOT NAV8 FEATURE_LOCAL HIGH IL_CKPT BANK_ROOT METRIC_ROOT
bash run.sh live 1
bash run.sh live 16
bash run.sh live 8
```

优先 1 和 16。只支持原 D0-200，非训练推理均以原始观测缓存开始。每个命令对 direct、mse、rank 各执行 256 帧和控制键 91、137。每臂分别调用 512、8,192、4,096 次单条生成，每个场景键只给模拟器一条最终轨迹做真实回放。每个 K 自己比较，不把多次生成当成一次。多选一的 K 个槽逐一调用 solo.solve，共享观测，首槽噪声与旧单次控制流相同，余下槽独立。执行代码不按真值过滤。计时不含 VLM 特征提取、读取、噪声生成和事后回放，不能当成端到端实时延迟。

完整入口用串行生成保证旧 torch.randn_like 补丁不互相干扰。如需多卡，使用与 [run.sh](run.sh) live 分支相同的导出环境，逐进程运行 `python -Bu live.py generate "$OUT/models/top1" direct "$OUT/live/direct-1" --k 1 --rank 0 --world 8`，分别更改 rank 为 0–7，各进程显式分配设备。全部完成后在独立进程 `CUDA_VISIBLE_DEVICES='' python -Bu live.py score "$OUT/live/direct-1" --workers 14`。三臂要各自完成，再执行 `python -Bu assess.py "$NEW" "$P1" "$OUT/live" "$OUT/direct-1.json" --live-k 1`。K=16/8 另改任务名与参数。原 CLI 禁止覆盖已完成目录或分片。分片中断时只补缺失分片，不重复执行总入口。

## 4　如何判断这一轮的结果

**第一优先级是得到真实单轨表。** 先回传 direct-1.json，再补 direct-16、direct-8 及缓存比较。每张表给出 S、R、NC、DAC、TTC、进度、F、W、WS、W90、生成和评分次数、运行耗时。逐项核对以下问题。

1. 运行是否正确？同一观测和同一臂在 K=1 两键选类必须一致，每个请求独立生成一次。检查输出哈希和旧单轨 D0、V3、FullR 的同口径均分。相同类和同一键优先对照原缓存的逐项打分，若不相符，先查版本、额外生成和随机流，暂停归因。
2. 价值训练是否真的转化为最终分？主比较为 K=1 的 direct−rank、direct−mse 和 direct−V3。配对区间下端高于 0 才称本面板有明确收益，同看对 FullR 的差及与原 IL 和 A 的距离。FullR 绝对分数不能略去。新的 direct 若未胜出，按同一协议保留更好的简单方案。
3. 候选后评分有多大价值？K=16 同池 direct−rank、direct−mse 为核心。先确认实际 S 是否超过单次生成及相同旧读出基线。缓存表把 max S 减最终 S 分成 class_loss 和 within_loss。能看到每个候选时才可复算这两项，现场只回放了交付项，不得从无标签池推断最大值。
4. 原保护条件在同一参照下另列，F、W 差的下端各不低于 −1 个百分点，WS 不低于 −0.5 分。NC、DAC、TTC 单报。初版不把低于门槛的真实轨迹删掉，也不允许把 S 换成通过后条件均分。报告最高 S 行与同时满足保护条件的行。
5. 若 pointwise、rank、direct 都差，先诊断场景信息。固定网络单独加局部视觉 token 或轨迹查询，补仅运动状态与先验的廉价模型。若都能稳定击败 V3，优先在 992 帧及独立规划器种子上冻结配置复验。各臂均使用同批缓存，不能把胜出的开发集结果视为正式 NavTest 成绩。

## 5　回传顺序

先在本分支新结果目录上传命令版本、输入摘要、运行完整性、训练/内验证曲线、两种选模轮次、cache.json 和 direct-1.json 等脱敏汇总。然后追加多选一、独立日志、完整训练种子和速度。模型权重、轨迹、场景 ID 和原始日志不入库。将状态登记在上级 EXPERIMENTS.md。发生阻塞时单独回报缺失输入、受影响步骤和已完成表，不用进行中的 loss 预测 PDMS。
