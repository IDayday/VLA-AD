# 可选的监督质量试验

先跑冻结 D0 的评分器主线。此处先在 CPU 核算有多少监督会真正改变，再决定是否单独启动生成器试验。下文没有新模型分数。

## 低分监督可能来自两种不同问题

[原采样器](../noisemap19-sft-results/code/schedule.py)每帧先等概率选有见证的执行类，再在类内均匀抽一条。D0 的[路由监督](../noisemap20-stage2/sft/code/intent_model.py)是支持集均匀分布的交叉熵，系数 0.01，推理取最高概率类。它学到的主要是可用性。即使每条目标都能完美复现，训练也没有要求首选类的平均 PDMS 最高。

- [原库](../noisemap19-sft-results/exposure.json)官方训练折 85,109 帧、101 条来源日志、5,231,465 条轨迹。种子 19 的 200 轮实际用过 3,669,716 条不同轨迹。小规模的评分器拟合集与这张监督表应分开统计。
- [首 50 轮实际曝光](../noisemap20-stage1/high-50/exposure.json)共 4,255,450 个槽位，不含 DDP 补齐。原表目标均分 86.98，未通过五项检查占 13.89%，通过但低于 80 分占 15.63%。后者在原 V1 公式下主要丢进度，可能包括必要让行。高分表均值 95.96，但场景与请求组合从 240,169 变成 194,082，1,782 帧全部失去见证，需要补位。
- [第 200 轮固定终点](../noisemap20-stage2/sft/RESULTS.md)使用原 solo 噪声，A/B/D0/High 单轨 S 依次为 86.51/82.60/78.75/81.18。High 对 D0 进度 +13.77 个百分点、F −9.59 个百分点、稳定双命中 −10.68 个百分点，S +2.43 的日志区间为 [−2.34,7.86]。额外的 [G2 对 G0](../noisemap20-value-results/README.md)仅从第 50 轮续训十轮，原 W90 丢失 286 次，新增 342 次。高分过滤影响了数据支持和原有能力，无法据此单独归因。以上不同评估口径不直接作差。

## 设计

[制表代码](quality.py)在原 200 轮全量表上固定训练场景、执行请求、轮次、类先验监督和训练步数。按下表分别出两组试验，互不叠加。每组比较原 D0、Random 和 Quality，主效应为 Quality 减 Random。两臂在完全相同的训练槽位替换，均排除原候选行。所有原来 S≥80 的槽位、停车低速类以及非目标分层逐槽保留。

| 模式 | 原槽位 | Random | Quality |
|---|---|---|---|
| slow，优先 | F 通过、S<80、非停车低速 | 同帧同请求，均匀抽另一条通过轨迹 | 同帧同请求，均匀抽通过且 S≥90 的轨迹 |
| fail，另做 | F 未通过、S<80、非停车低速 | 同帧同请求，均匀抽另一条轨迹 | 同帧同请求，均匀抽通过轨迹 |

有至少一条目标候选和至少一条非目标备选才可干预。每个符合条件的槽以固定种子 50% 概率入选。两臂共用同一分位随机数，Random 可能抽到 Quality 同一条。统计不同训练目标时单独扣除这样的重合。slow 用通过样本间的进度差检验提高质量的作用。fail 隔离原失败样本的替换位置，但替换可同时改变进度与多个通过项。八类运动相同不代表相同路线与交互，不能把分差直接解释成纯速度效应。

## 先做 CPU 审计

沿用 P1、NAV8、HIGH 的原始私有目录，QUALITY_ROOT 设为新的绝对路径。输入索引和评分字段遵循[原始表核验](../noisemap20-stage2/attribution/code/generator_table.py)。先检查这些输入的原始版本及摘要，禁止把另一版 v1.npy 和原计划表拼接。

```bash
set -euo pipefail
umask 077
cd "$G/research/recogdrive-pareto/noisemap23-scorer"
export QUALITY_ROOT="$(dirname "$P1")/quality23-private-01"
python -B -m unittest -v test_quality
for mode in slow fail; do
    python -B quality.py "$P1" "$NAV8" "$HIGH" "$QUALITY_ROOT/$mode" --stratum "$mode" --seed 19
done
```

只回传两份 dose.json，标清所属组。先核对 low_moving、no_target、no_contrast、eligible、changed、distinct_treatments、affected_frames、affected_logs 和 changes_by_request。overall 的 quality_minus_random 为全部槽位上的 S、进度、F、F90 变化，on_edited 为实际改动槽上的变化。F90 此处是监督标签的通过且高分，不是模型的 W90。统计按抽样槽等权，候选行号不同仍可能存在相同几何。零对比时不导出训练表。若有效对比很少、仅来自个别日志、slow 的全表 S 或 fail 的全表 F 几乎不变，先报告干预幅度，不能用无收益声称低分监督无影响。

## 条件满足后才训练

仅在主线仍存在生成质量疑点且制表核实有实际对比时，分离启动一组。使用与原 D0 相同的环境、训练种子、缓存、设备和训练代码。每个目录只提供 D0 训练所需最小 design 视图，其他臂的 drop 和 negative 文件按原加载器要求复制，D0 不使用它们。只在子进程替换 P1，禁止对视图运行 schedule.py，禁止用视图去训练 neg 或 D10。另以原 P1 重跑相同初始化 D0 作为对照，已确认原版训练过程与指标可复现时可复用原轮次。

```bash
sft="$G/research/recogdrive-pareto/noisemap20-stage2/sft/code"
mode=slow
for arm in random quality; do
    view="$QUALITY_ROOT/$mode/$arm"
    test -f "$view/design/select19.npy"
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 P1="$view" PYTHONPATH="$sft:$G:${PYTHONPATH:-}" torchrun --standalone --nproc_per_node=8 \
        "$sft/train.py" D0 "$view/train" --seed 19 --init stage2 --scale 0.2
done
```

核对对应 config.json 的 indices 摘要与 dose.json、初始主干、每轮 665 步以及补齐顺序。记录每个训练种子的实现差异。先按相同控制键和相同请求报告原 D0 首选、固定请求轮转的 S、F、P、W、W90、稳定双命中、覆盖类数和原 W90 损失转移。再单列新模型原生首选以及用新生成分布重新拟合的价值头。改变生成器后，旧评分表不再是新策略的预期价值。现有主线入口锁定旧 D0 权重，新权重需单独接入原 SFT 评测及重新收集轨迹，不能移除原哈希校验冒用。结论只覆盖有替代解的请求与既定干预强度。
