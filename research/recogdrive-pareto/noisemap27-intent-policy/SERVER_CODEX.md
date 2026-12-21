# 服务器执行单 · 先回放，再训练，最后真实解码

[研究判断与公式](README.md) · [26 的私有环境](../noisemap26-visual-results/REPRODUCE.md) · [23 的训练与评估](../noisemap23-scorer/SERVER_CODEX.md)

目标是检验 D0 的多种请求能否提高换噪声后一次生成的实际 PDMS。一次选一个请求，只做一次五步 DDIM。十六选一冻结 Dense4096 做对照。课题一不进行在线强化学习。本目录已有公开汇总复算、反馈曲线、分类策略训练和重放、生成适配器训练原型与合成单测。真实解码、逐轨重算和独立日志确认需要原服务器运行环境，下面第 4 节是接入要求，未在本目录封装成新的现场评估命令。禁止将缓存分称为现场成绩。

## 0　准备与边界

复用 26 训练节点，完整 103,288 行 FEATURE_LOCAL，P1 原划分，NEW 为 fc35ede 私有归档，OLD 为 23 私有根，含 Dense4096、extra。R26 改指上轮私有 OUT，需有 dense/manifest.npz、dense/vision、dev.npz、dev-vision。原始隐状态及视觉塔身份按 26 复验。G 是仓库绝对路径。以下均在可信环境执行，OUT 在仓库、旧输入及权重目录之外，用全新目录。只读旧文件，只写入新的私有 OUT，结果目录另用 noisemap27-intent-results。先按上一轮选择只跑训练种子 19，避免把有限资源分给大量变体。

```bash
set -euo pipefail
umask 077
export G P1 NEW OLD NAV8 FEATURE_LOCAL R26
export P="$G/research/recogdrive-pareto"
export OUT="$(dirname "$P1")/intent-policy27-run01"
cd "$P/noisemap27-intent-policy"
bash run.sh check
CUDA_VISIBLE_DEVICES=0 bash run.sh teacher
bash run.sh targets
```

check 需要 Python、NumPy、PyTorch 和仓库中的旧结果与代码。本地可先跑，不需要 NAVSIM 权重。teacher 不需要视觉缓存或新增模拟。targets 需要 23 的 dense 全训练归档。训练只使用由 fit26.data("dense") 锁定的 32,768 帧和每请求三把键。20 条内验证日志不参与新模块拟合。D0 本身可能见过内验证场景，不能声称整个系统跨日志泛化。256 帧旧开发池只供诊断，禁止从开发反馈产生训练标签、选点、调阈值或选择新模型。不要向仓库提交私有路径、样本标识、逐帧向量、权重和缓存。

## 1　当日先交付两个汇总

1. teacher27.json 应复现 D0 79.72174、Dense4096 86.91592、mean32 93.61788，配对差约 +6.70196。若复现失败先检查 D0 归档类型、V 权重、特征和键。mean32 每帧消费 256 个真分。前 32 键只选请求，后 16 键只估一次重采样的期望。逐帧平均，按日志等权，10,000 次重抽日志。发布 levels、vs_Dense4096、vs_mean、cyclic3、request_controls。
2. 画 1/2/3/4/8/16/32 键的换键曲线，横轴明确为每请求键数，真值成本乘八。报 mean、winner、repeat、ws 的 S、WS、W90、F、W、low60、severe。repeat 至少两次且严格多数 W90 才在这些类中按均值选，否则回退 mean。对比 winner 的 peak_minus_held 和 mean 的 selected_bias。teacher 并列取最小编号，训练 winner 将并列类均分。重点看 mean_cyclic3 和 winner_cyclic3。32 个窗口有重叠，只能先帧内平均。within2_held16 的分母基于后 16 键最佳类，带乐观偏差，不能当作部署规则。
3. 报全局固定请求、每类固定请求、保持请求频率并拆掉帧配对的结果。列出 mean32_minus_Dense_parts 的 frequency、between_logs、within_log、total 和区间。若比例变化占大头，先做固定类别、导航和自车状态的弱基准。若三键收益弱、八键明显改善，下一次只在训练日志做等真值预算的广度/深度对照，例如 32,768 帧 × 3 键和 12,288 帧 × 8 键，每键都有八类，共 786,432 个标签。两臂重采相同日志比例，额外键必须独立，均保持优化步数相同。三键均值规则的表现不构成三键训练策略的理论上界。
4. targets/targets.json 只报支持度。列出各请求的合格单元数、覆盖帧数、控制与高分目标同槽率、分差与进度差。targets.private.npz 不入库。若极少类有成对样本或控制几乎都抽中高分目标，先说明统计支持，避免对八类做广义结论。

## 2　三组真实训练并行

```bash
pids=()
arms=(value winner regret)
for gpu in 0 1 2; do
  CUDA_VISIBLE_DEVICES="$gpu" bash run.sh fit --arm "${arms[$gpu]}" --workers 4 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
CUDA_VISIBLE_DEVICES=0 bash run.sh inner --workers 4
CUDA_VISIBLE_DEVICES=0 bash run.sh panel --workers 4
```

- 单卡可依次运行三次 fit。三臂固定同一初始化、输入、打乱顺序、每步 64 帧、AdamW 0.0002、宽度 256、4,096 步，每 512 步验证，内验证单轨 S 取最高，平局取最早。输入完整末层、状态和仅当前前视 6×10 网格。若 R26 缺失，所有命令统一追加 `--vision vlm` 后可独立做三组，单列结果。不要把两种输入配置的不同臂拼作损失对照。
- value 对三个样本的请求平均 S 做 BCE，winner 模仿单条最高分所属请求，regret 对选错代价做分类监督。三者推理均只看观测。固定主比较 regret − value，次比较 regret − winner，三者均对旧 Dense4096 V。旧 V 联合学过 Q，架构也不同，不能从对旧 V 的差异单独归因到损失。
- inner.json 必须复现父模型 89.52110，并与各次最佳内部成绩一致。panel.json 必须复现父模型 86.91592。先锁权重再评价，按请求在 3 或 16 个键上平均，禁止在键间取最大。检查每类选择率、低于 60、零分、WS、W90、S、F、W、NC、DAC、TTC 和进度，报告改选率及净收益。这里 gained、given_back 先对每帧重采样求期望再拆正负，26 是按候选池逐次拆分，勿横比绝对数。
- 先在内验证按 S 确定进入真实解码的主策略，同时保留匹配 value 和旧 Dense4096。公开全部三臂，勿依据 panel 改选。若价值回归仍最强就继续用它。若三组都未显著改善且老师的三键与八键相近，优先对比加入局部交互证据与简单状态条件的差异，再决定是否扩帧。

## 3　独立的执行实验

D0 固定，分别训练 good 和 control。需要原 ReCogDrive 的 NAVSIM 和 CUDA 环境、G、P1/formal/D0-19/epoch200.ckpt、QROOT/matched/200/verified.json。遵循原实验可信本地权重的加载方式。旧表 full 标签对应 frozen 哈希 bc404f1f，48 键开发池使用 matched 的 archive 哈希 7a307b45，两者不可直接对调。适配器训练走原 extract.checkpoint("full",200)。先确认原两种打包的动作权重和输出一致。

```bash
export QROOT G
for arm in good control; do
  CUDA_VISIBLE_DEVICES=0 bash run.sh execution --arm "$arm" --smoke --workers 0
done
for arm in good control; do
  CUDA_VISIBLE_DEVICES=0 bash run.sh execution --arm "$arm" --workers 2
done
```

只更新零初始化输出的 384 维残差适配器。匹配臂使用同一训练单元、打乱、步数、DDPM 随机流。每步 16 对应的场景请求单元，主实验固定 1,024 步，AdamW 0.0002。两步 smoke 只查接口、梯度、内存，绝不据此判断算法。正式训练报样本重复倍数、梯度、残差 RMS 和饱和比例。暂不打开 quality。若支持度不足或持续饱和，记录后再定下一轮，不能用同一个 OUT 覆盖旧结果。

## 4　真实解码与判据

复用 [live.py](../noisemap21-direct-value/live.py) 的 control 噪声和 [eval23.py](../noisemap23-scorer/eval23.py) 的特征顺序及旧打分入口。每个样本一次请求，一次 solo.solve。逻辑如下，真实运行需要把已锁的请求、适配器和回放记录接入原 worker。

```python
# t 为 [1,L,1536]，e 顺序为历史12、状态8、导航4，front 为当前视图
# 一个 worker 对应一个 agent。原始分数和候选不得进入这里
with torch.inference_mode():
    z = policy.eval()(t, e, front).argmax(1)
    if adapter is None:
        plan = solo.solve(agent, x, eps, int(z[0]))
    else:
        with adapted(agent, adapter.eval(), t, e, z):
            plan = solo.solve(agent, x, eps, int(z[0]))
```

1. 原接口与零残差旁路先检查同键输出等价。旧 V、匹配 value、主策略三种路由与原 D0、control、good 分开测。最低要求先比较固定 V 改执行、固定 D0 改路由、联合主策略。全部复用同观测同键，单独跑 91 和 137 与旧表对齐，再增加未见键。训练过执行适配器的轨迹必须重新模拟。记录请求、实际执行类和独立逐轨 PDMS 子项。现场生成一次成本还应包括视觉编码、路由、五步去噪和峰值显存。
2. 报自主单次与强制各类两套结果。K64 只审计覆盖，固定每类八键、旧见证和原有 W90 分母。逐类列同键保留、换键恢复、失去、新增、仅一个旧好解的稀有子集，比较原模型与打开适配器后的结果。关闭适配器的强制接口另列。相同资源下再加打乱配对训练的 neg 或 B 作为无语义控制，分别报告其候选机会和实际交付，不能仅凭 D0 的分数宣称语义必要。
3. 课题一建议以相同 K 实际交付分为主，附配对日志区间。拟采用的升级条件是独立日志 ΔS 下限大于零，F、W 下限各不低于 −1 个百分点，WS 不低于 −0.5 分，严重错选点估计不升。适配器还要报告稳定双命中、稀有子集保留和每类变化，不允许通过隐藏失败类别提分。93 是目标，没有达到就实报。旧日志已反复使用，只能作方向信号。最终确认需事先锁定独立日志、输入、评估器、键与读出。不得用 NAVTEST 或 NAVHard 选模型、拟合或调阈值。
4. 仅在有额外局部运动或道路几何特征时再考虑评分器。可复用 [24 的独立补充训练行](../noisemap24-intent-scorer/fresh.py)并核对与 23/26 拟合帧无交集，同日志仍有相关性。按日志分拟合和校准，训练父赢家对全部挑战者的分差和新增失败。冻结规则后用独立日志评估。建议只有当内验证至少净增 0.5 分且严重错选不升才扩展。若只提升候选对准确率就暂停。此处是预设研究门槛，暂未实现校正器。

回传实际运行的模型清单、所有失败或偏离项、汇总 JSON、配对表与分项，区分 K=1 现场、K=1 重采样期望、K=16 现场与固定候选重评。脚本和数据身份可记录哈希。只归档可公开的汇总表和复算程序，更新上级 EXPERIMENTS.md。
