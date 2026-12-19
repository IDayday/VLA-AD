# 服务器执行单　不用等到 200 轮就能检验选意图的价值

[研究判断](README.md) · [GRPO 后续](GRPO.md)。复用 115d089 的目录与评分协议。不要停掉已有训练或改动已定的第 50 轮及以后评测。先完成第 0、1 项，在有空闲资源时并行第 2、3 项。保留原版 IL 与 A、B、C、D0、D10 曲线。只处理课题一。

**状态**　公开结果复算和 NumPy 单测已在本地运行。以下私有 NPZ、真实 checkpoint、Torch 序列化、GPU 生成及 V1 评分等待服务器实测。脚本是独立研究入口，不替换当前训练。所有路径参数均指受信任的私有数据。只提交去标识化报告、代码和配置。

## 0　复查

从仓库根目录进入此目录。第一组命令不接触私有数据。含 Torch 的服务器上要求 test_swap.py 的四项都执行。

```bash
cd research/recogdrive-pareto/noisemap20-intent-value
python -IB derive.py --check
python -B test_swap.py
python -B audit_cache.py --self-test
python -B value_head.py self-test
python -B one.py self-test
```

[derive.py](derive.py) 检查旧公开 JSON 并复算监督暴露、配对差值、四组合和预算表。[derived.json](derived.json) 中区间按 [点估计, 下界, 上界] 排列。分数和比例乘 100，类数不缩放。下列私有新报告仍用 0 到 1。

## 1　直接读旧缓存，只需 CPU

设置原有 P1、QROOT，分别指全量和高分实验根目录。WORK 是全新的仓库外绝对目录。以下使用同一个 Bash 会话。

```bash
set -euo pipefail
umask 077
test -n "$P1" && test -n "$QROOT" && test -n "$WORK"
mkdir "$WORK"
base="$P1/curves/20"
high="$QROOT/curves/20/D0-19/private.npz"
for arm in D0 D10; do
  python -B audit_cache.py --design "$P1/design" \
    --model "$base/$arm-19/private.npz" --donor "$high" \
    --baseline "$base/B-19/private.npz" --out "$WORK/$arm-cache.json"
done
```

[audit_cache.py](audit_cache.py) 假设原版 [curve.py](../noisemap19-sft-results/code/curve.py) 的固定布局且条件组 limit=64。需要原始未重排的 private.npz。先逐一核对来源帧、fold、turn、F 和 V1 分数。自然组 D0 的 native.PDMS、observed_donor.level.PDMS、unconditional_B.level.PDMS 应分别约为 0.75478、0.77974、0.78001。若不符，先核对缓存、请求顺序和分折。不得使用开发组复制的第二把控制键。

| 字段 | 选择信息 | 评价信息 | 用法 |
|---|---|---|---|
| native / observed_donor | 当前 / 高分 D0 路由只看观测 | 控制键 91、137 | 可部署规则的离线对照 |
| rotation8_to_controls_R | 固定轮转的 64 槽，每类 8 个独立噪声，按平均 F×PDMS 选类 | 另外两把控制键 | 测用评分选出的类换噪声后是否仍好，有未来信息，不可部署 |
| rotation8_to_controls_PDMS | 同上，改用平均原始分数 | 同上 | 检查失败惩罚的影响 |
| same_data_best_mean_* | 两把控制键上取平均最优类 | 同两键 | 同数据事后上界，含选择偏差 |
| same_data_best_each_* | 每个控制键分别取最优类 | 同一键 | 允许事后知道噪声结果，最乐观 |

控制区原始列 0…15，solo 在 16，路由采样在 17…80，按 0…7 轮转在 81…144。后两段共享噪声，严禁一段选择另一段验证。相同输入下取两键均值最大和每键分别取最大之差，说明这两键上最优类随噪声变化的代价。不能把它当成真实总体中的类内误差。独立选类仍需看平均分、F、执行命中和日志区间。轮转样本有限，收益低时在训练子集增加独立抽样核实，不可直接断定路由没有价值。

## 2　不改 DiT，替换路由

加载[原环境](../noisemap19-sft-results/REPRODUCE.md)。脚本要求 P1、QROOT 均保留第 20 轮 D0-19 原始证据文件。仅加载可信 checkpoint。新文件用作评估，严禁恢复训练。若输出盘不支持硬链接，WORK 选同一台机器上支持硬链接的私有目录。

```bash
export P1 QROOT WORK
source ../noisemap19-sft-results/dlc.sh
python -B swap_router.py --arm D0 --epoch 20 --out "$WORK/D0hr.ckpt"
python -B swap_router.py --arm D10 --epoch 20 --out "$WORK/D10hr.ckpt"
```

[swap_router.py](swap_router.py) 保留完整生成器及其原意图嵌入，仅换 6 个路由张量。写入前后逐字节核查。D10hr 使用全量 D10 生成器和高分 D0 选择器。二者不要求路由与 DiT 共用权重，前提是同一套八类执行定义和相同观测。可先跳到第 4 项去掉尚未生成的 V、VR 两个规格。新增比较另开目录，避免在看到结果后改验收口径。

## 3　用冻结模型自己的执行结果学选类

[value_head.py](value_head.py) 只用官方训练折。固定 2,048 帧随机前缀、8 个请求、每类两把独立噪声，类间共享噪声。先抽 16 帧做冒烟检查，后换新目录正式跑。调用原 curve.run 会附加生成一条 solo，每帧丢弃该条，不计入监督，另记计算开销。原有协议在第一帧对比缓存与无缓存前向，也单列。评分保留所有失败。可空闲时单卡运行，生成和进程池评分分开。

```bash
for n in 16 2048; do
  dir="$WORK/fit-$n"
  mkdir "$dir"
  cmd=(python -B value_head.py)
  opts=(--work "$dir" --n "$n" --draws 2 --arm D0 --epoch 20)
  "${cmd[@]}" collect "${opts[@]}"
  "${cmd[@]}" score "${opts[@]}" --workers 8
  "${cmd[@]}" fit "${opts[@]}" --target PDMS
  "${cmd[@]}" fit "${opts[@]}" --target R
done
```

先用已有路由末层之前的 192 维场景特征做岭回归，按训练行标准化并将变换折叠进末层，正则系数初始 0.1。V 拟合各请求平均原始 PDMS，VR 拟合平均 F×PDMS。比较的主要候选预先定为 VR，V 用于解释 F 门槛。两个导出均只替换最后一个线性层。**输出是效用，不能把 softmax 当作经过校准的意图概率**。仅用 argmax。要测原生成能力请沿用原固定请求、固定轮转或原路由采样。失败与错类保留在当初请求下。若训练质量不足，比较训练日志隔离的折外误差、有效类排序、分场景的选择后悔值，再考虑训练整个两层头或分开预测通过率和通过后的进度。不要在开发或复测轨迹上训练。

## 4　用新的随机数独立测一次选择

[one.py](one.py) 每次只生成一条，固定配对新键 701、709、719、727，各自独立执行，同一帧先均值。保留每把键结果，**不许四选一**。第一组用作配对差参照，默认 D0。若输入包含 B、D10 或 D0hr，脚本还会用它们分别作配对参照。沿用同一批场景，只解决噪声复用问题，仍属于诊断，不能替代独立日志。

```bash
mkdir "$WORK/fresh"
ck=epoch020-step13300-full.ckpt
python -B one.py generate --work "$WORK/fresh" --models \
  "D0:D0:$P1/sota/D0-19/$ck" "B:B:$P1/sota/B-19/$ck" \
  "D0hr:D0:$WORK/D0hr.ckpt" "D10:D10:$P1/sota/D10-19/$ck" \
  "D10hr:D10:$WORK/D10hr.ckpt" \
  "V:D0:$WORK/fit-2048/fit-PDMS.ckpt" "VR:D0:$WORK/fit-2048/fit-R.ckpt"
python -B one.py score --work "$WORK/fresh" --workers 8
```

保留 one.json 中开发与复测、自然与富集分层。对每个组合报告改选率、含失败的 PDMS、失去与新增 F、NC、DAC、TTC、进度、执行命中、通过且 ≥90、通过但低于 80。每一比较报告配对区间和种子。只有 PDMS 增长但 F 下降时，明确列代价，不按“无显著差别”认定安全不退。高分路由的历史 +2.50 分只是假设来源。第二次验证锁定第 50 轮，再跟随既有日程，在各自成熟 SFT 和独立训练种子上复验，不按复测表选最好。切换 epoch 时同步换输入目录、模型、参数和新输出目录。高分组没有对应种子时不虚构同种子对照。

## 5　决定下一段投入

- 轮转区选类在独立控制键有收益，V 或 VR 也兑现。优先用更大训练折拟合价值，接[固定请求 GRPO](GRPO.md)。单独报告选择器带来的收益。基座是否更利于 RL，比较等总预算的最终表现与学习曲线。
- 轮转区有收益，观测预测未兑现。检查同一请求在可见信息下是否可排序、特征和样本量是否不足，先分离价值头容量与信息不可见。保留 D10hr 的直接对照。不要拿事后选出的类充当可部署上限。
- 仅同键事后选择有收益。先优化同类一次生成的通过率和进度，按[训练质量消融](README.md)做 F 筛查、同帧同类实解替换与保守的类内进展控制，做固定请求 GRPO。控制能力较强又常在固定请求下失败的场景优先看跟踪与道路几何。
- 路由额外链路持续带来代价。补一个 `AUTO` 蒸馏对照，比较显式首选与直接单轨。保留可指定意图分支，监控覆盖与自主分数。独立记录额外训练与评分开销。

先形成第 20 轮旧缓存报告，再给新键单轨表和新的权重曲线。公开目录不提交 train/val token、逐帧评分、私有路径或模型权重。
