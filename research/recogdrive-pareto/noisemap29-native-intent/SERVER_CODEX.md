# 第一批只运行两项缓存诊断

[研究问题与后续消融](README.md) · [候选库口径](../oracle26/REPRODUCE.md) · [原生模型口径](../noisemap27-intent-results/REPRODUCE.md)

复用服务器已有权重对应的缓存，不训练打分器，不启动模拟器，不重新生成 636 万条轨迹。两项彼此独立，均只需要 CPU 和 NumPy。若任一归档不在这台机器，先做另一项，缺失项报告缺什么。不要写回旧目录或把私有数据提交到 GitHub。本批只提交原始汇总及命令和范围，无须服务器端解释结果。

## 运行

沿用 G、P1、NEW 和 NAV8。P1 为原训练输出根，含 design/{split,group,label,gt_label,support}.npy。NEW 是 fc35ede 的私有根，含 pool/D0/scored.npz 与 routes.npz。NAV8 为 intentcomplete19/private/navtrain8_v1 数据根，需要 offset.npy、intent.npy。DATA26 是曾运行 oracle26 的私有工作目录上级，包含 oracle26、gridstart18 和 pdmscut20。若已迁移，直接传这三处的实际路径。输入应同属原 103,288 帧、6,361,295 条完整轨迹的相同顺序。按训练日志和开发日志分开输出。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$G/research/recogdrive-pareto/noisemap29-native-intent"
out=$(mktemp -d)
echo "$out"
python -B native.py --p1 "$P1" --new "$NEW" > "$out/native.json"
python -B ties.py --p1 "$P1" --nav8 "$NAV8" \
  --oracle "$DATA26/oracle26/private" \
  --manifest "$DATA26/gridstart18/manifest.json" \
  --v1 "$DATA26/pdmscut20/private/v1.npy" > "$out/ties.json"
```

仅复制已成功生成的非空汇总到同层新目录 noisemap29-native-results，附运行命令、使用的归档版本及缺项，提交原分支。不得上传路径、样本 ID、向量、截图、模型、旧评估表或缓存。旧表均为开发数据。原始提交中的 [evidence.json](evidence.json) 为已核对的历史复算，和新服务器输出分开。

## A　原生头在预测什么

native.json 复用 D0-200 的 256 帧、13 条日志。输出按日志等权再放大 100，三元组为均值及日志配对重抽 95% 区间。单日志不报区间。对每个子组给分母，不把小组上的正差看成独立复现。

| 读数 | 所检验的问题 |
|---|---|
| top_in_bank、mass_in_bank、TV_to_uniform、top_margin | 原首选是否在库中出现，分布接近均匀支持目标多少，第一名领先第二名多少 |
| top、pi、bank_uniform | 取最大项相对原概率抽样、已知库类别均匀抽样的增益。重点看 multi_top_in_bank 内排序 |
| GT_request | 若用跟踪后的 GT 类驱动同一个 D0，会得到什么结果。不是新 GT 分类头的预测表现 |
| second、rest_uniform | 人工禁用第一名后，第二名是否胜过随机剩余类 |
| second_bank、rest_bank | 已知库的支持集合后，比较次选与其余见证类均匀抽样。只在 compare_remaining_bank 至少两个备选时有意义 |
| top_unreliable_with_alternative | 前 32 键中第一名 W90 少于一半，且至少一类达一半。另一组 16 键独立计算替代效果 |
| multi_stop | 多类场景且原首选停慢。用真实分项和替代行为检查是否有多余停车 |

估计 S、W 等时统一使用后 16 键平均，始终保留失败。覆盖分类不是判错标签，几何类不能代表所有真实语义。已知库、GT 和分组筛查均带事后信息。若原生头已把大部分概率放在有见证的类、但类内首选无优势，优先换默认监督；若集合识别本身很差，再测输入与容量。

## B　上一帧的决定能提供多少信息

ties.json 读取 oracle26/private/inputs.npz 和 edges/*.npz，沿用原来的每块 24 个片段，按完整片段使用相邻边。每帧只允许原 V1 满分或该帧能达到的最高 V1 轨迹，精确并列不放宽。全程的 V1 都相同。

### 整段分解

| 字段 | 选择规则 |
|---|---|
| first | 按原库顺序取第一个 |
| unary | 独立最大化当前帧 V2 的非跨帧分项，最终带跨帧项评价 |
| execution_locked / main_locked | 每帧保持 unary 的执行几何类或库主类，在类内对整段求最优 |
| free | 开放全部并列类，对整段求最优 |
| random_size_matched | 各帧保留与锁类相同的个数，始终含 unary 选择，其余随机抽，默认五次 |

first 到 unary 的变化含重新选轨后的跨帧项变化。free 减 unary 给出在当前基线之上利用跨帧关系的剩余空间。within 为锁类仍能恢复的部分，unlock 为必须离开这些固定类才能恢复的部分。两个锁类实验各自分解，不能相加。标签切换计数只反映某条最优解路径，价值差比单看切换次数更可靠。train 和 val 的 free 应分别接近 94.3936 和 91.9298，精确参考见 oracle26/summary.json 中 v2 对应的 pdms_first.epdms。结果单位为帧等权百分制。

### 固定当前帧，改变传入的参考计划

pairwise_reference 对每个相邻帧对，把前帧所有 V1 最高轨迹等权视为不同的计划参考 i，当前帧所有 V1 最高轨迹视为可选执行 j。定义 U(i,j) 为当前轨迹的 V2 分（含与前一参考的跨帧项）。报告以下三个信息条件，按相邻边等权。

$$
A=\max_j E_i U(i,j),\qquad
B=\max_z E_i \max_{j:\ell(j)=z} U(i,j),\qquad
C=E_i \max_j U(i,j).
$$

- A 对应 fixed，先选一条执行且不看参考。B 对应 fixed_class，先定一个类，看到参考后可以在类内改变轨迹。C 对应 free，看参考后再选类别和轨迹。
- within_fixed_class = B−A，class_needed = C−B，reference_gain = C−A。no_shared_best_class_pct 为 C 大于 B 的相邻对比例。上下界允许真实回放分，不能当作可训练模型的实际提升。
- route_only_gain 先为各类锁定在参考分布下均值最高的一条代表，再只允许按参考在这些代表间切换，相对 A 的收益。该对照与 B 的选择空间不同，不能与 B−A 相加。
- 每帧打乱候选上的类别，同时保留每类大小，得到 shuffled 对照。单看 C−B 大不证明语义有价值，随机切分也能产生类间差异。若不同结构无差别，先核实语义。

该分析使用同一日志的当前状态，前帧替代计划并没有实际驱动车辆进入该状态。它只说明计划参考与后续的潜在相容性。相邻对独立最大化与整段优化的分母、约束不同。不能由此声称场景变化迫使模型切换，也不能推断闭环收益。后续优先限制前缀落在实际当前自车状态附近，按原模型采样频率重算，并单独复测在可见约束变化下能否自主改变决策。

## 后续实验已设计，当前不批量训练

1. D0 原生头同预算三组实验，保留原始条件生成器。训练折 32,768 帧上同时提供库均匀、GT 执行类、可兑现类集合。前两组使用交叉熵，后一组集合负对数似然加 GT 交叉熵，首轮等权。以真实 GT 请求为单独参照，禁止部署时用 GT。三键先取至少两次过检且兑现，用三键中过检且兑现的轨迹平均进度与同走廊最佳值比较，差不超过 0.10 的类全部保留。缺少可比或可靠信息不加进度过滤；必要等待优先保留。集合为空只用 GT。报告每项过滤的覆盖和个数。相同输入、初始化、步数和内验证方式，独立种子与等预算头宽对照分开。
2. 先在旧 184 个近远场景对复测 D0-200，再做同步改变可见观测和交通真值的配对试验。原动作仍可行时测同走廊调速，原动作被明确排除时测成功改选，无关变化时测无谓改选。按相同日志分组、同噪声比较 A/B/C/neg/D0，对所有方案使用共同独立的物理评测。不得把仅对 D0 可定义的 W 当作 B 的失败。
3. 若出现可复现的跨类收益，再加入历史输入。显式历史类、上次完整计划、两者结合、打乱历史、简单沿用、同记忆无意图模型都需比较。先看单条真实 PDMS、通过率及错误停车，再看有效改选、无谓改选、跨帧 EC 和稳定多解保留。保护测试用另锁日志或独立正式评测，重复使用历史开发日志只做诊断。
