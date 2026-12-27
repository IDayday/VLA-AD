# R34-1　同场景、同噪声的巡航与减速复测

本实验同时记录新噪声上的原分类结果、跟踪器速度证据、回放门槛和分数。目标是区分有限采样、标签冲突和条件执行概率下降。这里固定请求，路由不参与。它只测可调用性，不能替代交通变化下的自主改选实验。

## 面板与调用

- 直接读取 R32 节点 a 的 D0 第 0 轮面板。沿用原始全局行号，排除 `P1/design/split.npy == 0`，只对有至少两类离线见证的行生成。dev 与 extra 独立发布。绝不把二者用于训练、乘子更新、参照构造或阈值选择。
- 提前冻结三个嵌套分层。主分层 `dual_w` 要求离线见证同时支持请求 1 巡航与 3 减速，且 D0 在 R32 原强制库的两个独立键中，两个请求各至少一次通过门槛并匹配原类。`dual_support` 仅要求离线双见证。`dual_w90` 额外要求双类各至少一次 W90。`multi` 覆盖全部多见证行，用于诊断。新键结果不参与分层。主分层若为空或极小，保留原始分母，不临时改规则。见证表明存在可供回放的示范，不能证明任一动作在当前真实道路上都适宜。
- 先跑 dev 的 D0-0、E-15、F-15，再补 E-20、F-20。节点空闲可并行。extra 仅 D0-0、E-20、F-20。G0、G1、G2 使用同一冻结面板，指定独立检查点。按计划仅在约定的里程碑调用。
- 每行请求 1 和 3 各调用 8 次。固定新键 340101–340108，R32 `eval32.solve` 根据相同的行和键生成相同的初始噪声和五次去噪噪声，成对改变请求。与 R33 原始独立键复测分别报告。共用噪声的双请求事件不使用独立乘积公式，不解释为独立随机部署概率。按八次全量采样记数，禁止挑选得分最高的轨迹作为单轨表现。
- dev 若为 201 行，每臂 3,216 次轨迹调用及评分。五个模型合计 16,080 次。extra 若有 M 行符合条件，每臂 16M 次，M 至多 992。D0 每面板只做一次。R33 旧键和新键与本实验键不同，不得复制其结果充作本次调用。

## 复用与启动

工作目录为 `research/recogdrive-pareto/noisemap34-retention`。模型及仿真使用与 R33 相同的在线环境。先在调度器内获得独立设备并继承已有的 P1、NAV8、BANK_ROOT、FEATURE_FORMAT、TRAIN_FEATURES 或 FEATURE_LOCAL、地图和运行时路径。R32 两节点使用 `RUNTIME32/{a,b}`，也可以指定 `OUT32_A`、`OUT32_B` 两个包含 seed901931 的目录。OUT34 指向新的私有绝对路径，不能落在 R32/R33 或工作树中。以下为独立启动方式，若外层已装配环境，直接执行 Python 命令。

```bash
set -eo pipefail
umask 077
export G="$(cd ../../.. && pwd)"
export P="$G/research/recogdrive-pareto"
export J="$P/noisemap27-intent-policy" PYTHONPATH="${PYTHONPATH:-}"
source "$P/noisemap27-intent-results/code/live-env.sh"
export PYTHONPATH="$PWD:$P/noisemap33-replay:$P/noisemap32-dial:$P/noisemap28-research:$PYTHONPATH"
export NAVSIM_DEVKIT_ROOT="$G" R32_TASK=eval HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset R32_PROFILE PYTHONOPTIMIZE
export NAVSIM_EXP_ROOT="$OUT34/private/runtime/probe/$HOSTNAME/$$/navsim"
export TRITON_CACHE_DIR="$NAVSIM_EXP_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$NAVSIM_EXP_ROOT/inductor"
python -Bu probe34.py --panel dev --arm D0 --epoch 0
```

以下每行是一项独立作业，每项只给一张空闲卡和一名 CPU 工作者。不同任务可并发，同一任务只允许一个写入者。示例中的 G1 权重路径由训练运行目录给出。

```bash
python -Bu probe34.py --panel dev --arm E --epoch 15
python -Bu probe34.py --panel dev --arm F --epoch 15
python -Bu probe34.py --panel extra --arm D0 --epoch 0
python -Bu probe34.py --panel dev --arm G1 --epoch 20 --seed 901931 --ckpt "$G1_CKPT"
```

D0 采用节点 a 的 B/epoch00.ckpt。E、F 默认使用各自节点同轮权重。G 臂和其他种子必须用 `--ckpt` 指明与 R32 相同的检查点结构。一个目录内同一面板、臂、种子和轮次只对应一份固定权重。新实验变体使用独立私有根。运行中断时按原参数续跑，先复用已完成行的私有计数，其次复用已生成的私有计划。R32、R33 只读。无需设置 OUT33。

当 E/F/G 在 D0 前完成时返回 `WAIT_D0`、退出码 75，等待相应面板 D0 完成后重投 CPU 汇总，不重算轨迹。仅汇总时若本臂仍有缺行则返回 `WAIT_CURRENT`、退出码 75，继续原设备作业。R32 同轮强制评分库就绪后，E、F、G 另外各运行一次 `--link-old`，直接把旧键失效与新键中的物理属性对齐。CPU 命令不需要设备，示例如下。

```bash
python -Bu probe34.py --panel dev --arm E --epoch 15 --aggregate-only
python -Bu probe34.py --panel dev --arm E --epoch 15 --link-old
```

## 原始计数

公开范围限 `$OUT34/public/probe/{panel}-s{seed}-{arm}-e{epoch:02}.json.gz` 与同名 `-old.json.gz`。不提交 private 中的行编号、计划、模型、面板或路径。只记分层覆盖数量及匿名日志内加总值，不由服务器做分数比较、区间估计或判定。logical_calls 统计逻辑预算，CPU 关联不新增调用，不代表异常重试的实际耗时。

| 记录 | 维度与含义 |
|---|---|
| populations、n | 按预定义层计场景数。各层互相包含，不跨层相加。日志编号沿用 R32 全量设计匿名编号 |
| slot | 每日志、分层累加 2×8 数组。score 为 0–1 原分，W、W90 沿用 R32。`physical` 要求明确满足本请求的跟踪速度属性。`upper` 另计不可判。`phys_pass` 和 `phys_high` 依次再要求过门槛、≥90。按上界处理时仍需过相应门槛 |
| slot 同键事件 | base、keep、lost、gain 使用同一新键的 D0 和当前模型。physical 的 lost 含不可判，另列 phys_definite_loss 和 phys_unknown_loss。high_wrong 是 D0 的 W90 变为当前高分通过且错类，comparable 再要求 D0 物理属性确认及当前可判，分开记录保留、流失及远离阈值子集 |
| pair | 8 键逐项累加双请求共同满足对应条件的次数。`decel_diff` 为同键下请求减速的明确减速指示减去请求巡航的明确减速指示。`dv_diff` 为巡航时的速度变化减去减速时的速度变化。二者分母为 speed_pair |
| scene | 2×9 直方图分别累计每个请求在八键中成功 0–8 次的场景数。old_any_hist 仅限 R32 D0 原有 W90 请求。both_requests_any、repeat 表示两种请求各至少成功一次、各至少成功两次，可在不同键成功 |
| link-old | 限 R32 同轮 E、F 或 G 的同轮强制库，按请求汇总。G 读 `$OUT34/private/seed{seed}/evaluation/{panel}/{arm}/epochXX/scores.npz`，按全局行号对齐。旧 D0 两键至少一次、两次 W90 分别记 old_any、old_twice。blank 是原有请求且当前模型在这两个旧键均未 W90，not_blank 是剩余原有请求。各层同时记 D0 与当前的八个新键表现。事后分组只能用于定位变化 |

物理判据沿用 R33 的 `semantic.observe`。全程第 10 百分位车速至少 2 m/s、首末各 0.5 秒中位速度之差绝对值至多 1 m/s、90 与 10 百分位之差至多 1.5 m/s 才算明确巡航。末减初 ≤ −1.5 m/s 才算明确减速。灰区保留未知，不将姿态近似速度当作状态速度。独立验证属性不等同于真人判定，也不强制原八类定义与速度属性互斥。八个新键都未成功仍不能断言该行为不再存在。

## 未用于训练的速度读数

预先固定连续辅助量，不选择新的成败阈值。取仿真 41 个状态的平面速率，以 t=0 的瞬时速率作参考。`mad_v0` 为 0.5–3.5 秒包含两端共 31 个采样点相对初速的平均绝对偏差，`drop2` 为初速减去 2 秒时速率，均以 m/s 计。slot 存请求内原始和及 `mid_known`；pair 中两项 `_diff` 同取减速请求值减巡航请求值，分母是 `mid_pair`。状态不全或缺速率时仅从该测量的分母中排除。该读数不回传、不设门槛，与训练用末端速度判据共享回放器，不能视为独立环境。
