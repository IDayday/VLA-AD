# 多意图强化学习能否让驾驶模型选好第一条轨迹，同时保留另一种可执行的行为？

**ICML 2027 研究方案 · 2026 年 12 月 27 日 · 预实验与方法草案**

**Working title** · *Beyond Balanced Rollouts: Preserving Callable Alternatives in Single-Trajectory Driving Policies*

**决策**　以 DIAL 的均衡意图采样为出发点，只推进一个问题。给每个场景 16 次训练反馈，推理只选一次、生成一条。能否在优化自主首选回报时，让模型在确实有多种可行解的场景，仍能按要求稳定执行至少一个不同的好解？关键实验检验这种训练能否提高独立日志的单次驾驶表现，或者在首选不可用时带来可测的改选收益。两个结果都没有，就不把多意图保留当成独立贡献。

> 执行更新（第 32 轮）　用户已决定直接运行六组。所有统计解释、人工评估和后续研究决策由研究端负责。服务器只按 [SERVER_CODEX.md](SERVER_CODEX.md) 落地、运行并提交固定计数，任何研究判断均不构成长训前置条件。

**第一天先做的事**　复用 D0 第 200 轮、neg、旧 V、R27 强制请求缓存和 R28 训练接口。并行启动缓存计数与六组等反馈训练，记录前 200 个正式步的耗时。暂停新建轨迹库、放大视觉网络、复杂打分器、连续意图发现及自适应采样。保留已有任务和结果。本材料没有启动服务器训练。

## 1　先把问题说清楚

一辆慢车挡在前面，给定导航和当前交通状况，跟车和左变道都有经过验证的可行轨迹。模型首选跟车，得 95 分。再要求左变道，两次都继续跟车，得 94、96 分。两类均分一样高。若左侧实际不可用，继续跟车可能合理。若两类确实都能安全执行，且左侧的空隙足够，后两次就没有提供会左变道的证据。仅优化所有请求下拿到的总分，有可能让同一种高分行为替代多种原来可调用的行为。

这个例子中的分数是假设。实际研究首先要查明这种情况有多普遍，并区分合法回退、标签边界和能力遗忘。若固定执行器的唯一目标是最高平均 PDMS，按请求的实际总回报选意图完全合理。无论最后做了什么，该回报都由这次请求产生。把错类高分直接判为错误梯度，或把实际行为类别改写成采样时的请求再计算似然，均缺少依据。

本课题增加的要求有明确适用范围。系统只交付一条轨迹，但上层决策应有可用的调整余地。模型按原偏好选得好，且当上层可用动作集合改变时可以低成本地改选。如果每次决策始终只有一条允许轨迹，或替代行为并无使用场景，本文的附加目标就缺乏收益依据。用实验检查这个边界。

### 1.1　DIAL 到底证明了什么

依据 [DIAL v2 §§3–4、表 2–4](https://arxiv.org/pdf/2605.12625)。论文以轨迹几何产生八类标签，用意图条件和 CFG 扩大生成分布。强化学习每场景八类各两条，将回报合并标准化，式 5–6 对给定请求的随机去噪路径构造比率。部署由分类器先选意图。公式未单列以最终轨迹回报直接更新意图分布的项，不能因此断言分类器完全冻结，共享表征也可能变化。

| 论文证据 | 支持的判断 | 需要补的证据 |
|---|---|---|
| WOD-E2E 的 438 个验证序列分为 338 个用于 RL、100 个留出。表 2 同为 16 次反馈，八类组留出峰值 8.211，最好的单类随机组 7.992，SFT 起点 7.696 | 该设置中多意图有实质优势 | 单类和八类没有覆盖固定 16 次的两类、四类分配。不能断定八类对所有场景最优 |
| 表 3 的 D1 是平均轨迹距离，D2 是 RFS 离散度，D3 量化多抽几次的机会。D1、D2 在关 CFG 的条件下测量 | 可以观察空间差异和质量差异 | 轨迹相距远可能来自坏解。两个正确高分行为也可能分数相近。三者都不直接核对请求与实际执行 |
| 表 3 的多类 D3@16 从 SFT 的 6.617 到 6.540。表 4 的峰值与后期稳定性随奖励设置而变 | 有必要跟踪好解的流失、获得及后期走势 | 这些诊断与表 2 部署峰值口径不同，不能相减，也无法从这里断言原方法会丢失行为能力 |
| 原文限制包括手工规则误标和反馈数据规模 | 长尾覆盖和标签有效性应受检验 | 本轮固定类别，增加独立语义核验和新日志。不能宣称解决了开放技能发现 |

DIAL 的 RFS 与本地 NAVSIM 的 PDMS 属于不同评测。本文将先做 DIAL 机制在 ReCogDrive 上的迁移，使用 D0 的原类别、训练权重和原生部署采样器。D0 含停车，DIAL 含掉头，采样链和数据也不同。若未用原数据、模型和协议运行，在论文表格里写 **DIAL-style / ReCogDrive**。

### 1.2　已有实验给了什么信号

以下数字来自 [原分支归档](https://github.com/IDayday/VLA-AD/tree/fa7ea74b8005c9fa3980d7a544d82d1f88aae29d/research/recogdrive-pareto)，开发面板 256 帧、13 条日志。不同实验的键和可用信息不同。

| 来源 | 观测 | 对本轮的约束 |
|---|---|---|
| [单轨现场](https://github.com/IDayday/VLA-AD/blob/fa7ea74/research/recogdrive-pareto/noisemap27-intent-results/delivery.md) | 原生 79.86，旧 V 与同一 D0 为 86.45，差 +6.59，按日志配对区间 [3.79, 9.77]。六次独立单轨调用取平均。W 从 85.15% 到 85.66% | 选什么确有改进空间。仅赢原生头说服力不足。原生 F 为 85.65%，通过但错类仅约 0.50 个百分点，不能把当前原生低分全归因于错类 |
| [强制请求](https://github.com/IDayday/VLA-AD/blob/fa7ea74/research/recogdrive-pareto/noisemap27-intent-results/coverage.md) | 八类各八键，D0 与训练时打乱配对的 neg 均分 55.15 与 78.57，W 为 44.09% 与 13.49%。在 201 个多见证帧中，见证类别对的八键稳定双命中为 57.98% 与 0 | 意图与轨迹的绑定确有信息。均匀强制请求包含不适合的请求。这里既不是部署分数，也不能推出 RL 一定导致退化 |
| [独立重采样](https://github.com/IDayday/VLA-AD/blob/fa7ea74/research/recogdrive-pareto/noisemap27-intent-results/feedback.md) | 每帧用 24 次真值反馈选请求，另 16 键评估。按均值与优先重复兑现分别为 92.51 与 92.48。W90 为 61.12% 与 71.07%，WS 差 +7.88 [1.27, 18.47]。PDMS 差 −0.03 [−0.37, 0.43] | 在有特权信息时，得分相近、行为兑现却不同。尚未证明只看可见观测可以实现相同效果或达到等效 |
| [原生选择审计](https://github.com/IDayday/VLA-AD/blob/fa7ea74/research/recogdrive-pareto/noisemap29-native-results/native.json) | 以发现阶段 32 键至少 16 次 W90 为筛选，首选未过而另有类过线的日志等权比例为 32.04% [23.30, 42.17]。约 23.65% 无类过线 | 前一类可能需要改选，后一类可能需要改进执行。阈值是开发诊断，不能据此断言每一帧的真实最优决策 |
| [冻结生成器实验](https://github.com/IDayday/VLA-AD/blob/fa7ea74/research/recogdrive-pareto/noisemap27-intent-results/budget.md) | P2 的梯度协方差迹下降约 56%，与 P1 的末步分数为 80.85 和 80.86。P4 在六新键仅高于 Top-3 0.08 [−0.70, 0.80] | 降低方差和自适应采样暂不作为主创新。仍需要完整的执行器训练 |

F 沿用仓库 NC、DAC、TTC、舒适度、方向五项门槛，W 还要求回放行为类匹配请求，W90 为 W 且 PDMS 至少 90 分，WS 为 W 乘百分制 PDMS 后平均。它们是离线代理指标。本文提出的新量与旧八键稳定双命中分母、噪声安排和主选权重均不同。

## 2　哪些改进已经被做过

| 已有进展 | 关键论文和具体做法 | 排除的贡献说法 |
|---|---|---|
| 拓宽行为分布 | Curious-VLA 已将可行轨迹扩展接上自适应 RL 采样，AMPT 已将多解监督与策略优化、蒸馏结合，Cartender 引入反事实指令与轨迹 | 造多解，再做意图 RL |
| 验证行为一致性 | DriveMA 以轨迹反投影验证动作并分轮反馈，Language2Drive 固定场景配对更换指令，Clutch 研究动作和推理失配 | 首次检查意图是否被执行、首次做成对测试 |
| 从执行质量改进决策 | CoMeT-VLA 为每个语言候选用共享的 6 个噪声反复评估，固定解码器，用运动质量与一致性反馈语言。STEER 以路线对照优化是否推理 | 用多次回报均值或加一致性奖励训练上游 |
| 分层信用 | DiffusionDriveV2 做过锚内与跨锚截断，AIGB-R1 的 D-GRPO 用组间均值差和组内残差，CF-MoE 按路由与动作分配信用 | 单纯将优势拆成两项、局部与全局加权 |
| 保护多样性 | SMERL、行为模式发现与互信息正则、SetPO、GAPO、GCPO 已研究保技能、保集合覆盖和按边际贡献给信用 | 首次把多样性写成组奖励、首次用留一项 |
| 反复成功与部署上限 | τ-bench 的多次全成功、Pass@K、随机解码路由上限和置换检验，都有先例 | 首次要求重复成功，或首次指出事后最优高于事前决策 |

最值得验证的区别是把三件事绑定到**同一个场景、同一套当前策略**上。首选由模型在生成前决定。首选自己要反复正确。还要有另一种不同的指定行为可以反复正确。最后用新噪声、新日志以及首选受限时的真实改选结果验证。检索未确认已有工作完整覆盖这一联合目标，不能据此断言首创。文末按模块列出具体论文和引用键。

## 3　只改训练目标，保持 8×2 和单次部署

### 3.1　如何给首选和备选计分

给定场景 $x$，$\pi_i$ 是生成前的八类意图概率。训练用全部八类各两个相互独立的噪声。只在离线库事先见证至少两种不同可行行为的场景置 $m(x)=1$，否则为 0。标记只开关附加项，不作输入，不强迫没有候选的路口变道。通过现场核验的新类别也能计入。用同一标记分别训练所有利用额外标签的对照，避免把额外监督误算为目标收益。

记 $r=S/100$，$Y$ 由实际轨迹独立判定。定义

$$
u_{ik}=r_{ik} F_{ik}{\bf1}\{Y_{ik}=i\},\quad
p_i=\mathbb E[u_{ik}\mid x,i],\quad h_i=p_i^2,\quad q_i=\mathbb E[r_{ik}\mid x,i].
$$

若只用 $u=W$ 或 $W90$，$p_i$ 是成功概率，$h_i$ 是两次独立调用全成功的概率。训练主配方使用连续质量 $u=rW$，故 $h_i$ 是两次质量乘积的期望。也可理解为在通过 W 后，每次另按 $r$ 的概率接受，计算两次都被接受的概率。计算时直接取期望，无需再抽样。

首选为 $i$ 时，定义

$$
c_i=h_i\left[1-\prod_{j\ne i}(1-h_j)\right],\qquad C_\pi=\sum_i\pi_i c_i .
$$

括号内表示另外至少有一个请求也能独立兑现两次。一条偶然的轨迹不够，两个不同条件反复输出同一行为也不够。若多个备选已经可靠，继续增加相似选项的额外收益很小。部署评价使用 $g=\arg\max_i\pi_i$ 和 $C_g=c_g$，另报 $C_\pi$。实际部署只生成一次，评估 $C_g$ 的多次强制调用在独立审计中进行。

**主目标**以所有场景的原始 PDMS 为基础。附加项只在事先支持多解的场景生效。

$$
\max_{\phi,\theta} \ \mathbb E_x\left[\sum_i\pi_i q_i+\lambda m(x) C_\pi\right] .
$$

沿用原链 KL 和路由 KL，各方法相同。$\lambda=0.05$ 是初版预设，按归一化回报量纲，单场景附加值上限相当于 5 分，实际值通常更小。它并不保证最终性能无损。各项用全批场景均值，禁止只在命中组内重新标准化。先固定，再用同一开发预算补一个低权重敏感性实验，禁止在测试集调权。

**作用边界。** 两类场景中 $c_1=c_2=h_1h_2$，附加项对二选一路由没有直接偏好。它主要改变执行器，首选优劣仍由 $q_i$ 决定。八类中若多种能力已经饱和，备选项也可能接近常数。这两个反例正好说明必须与只奖励首选重复成功作对照。

### 3.2　为什么不能用平均命中率替代

假设场景只有两个请求，模型按等概率选择。模型甲第一类总能命中、第二类从不命中。模型乙两类都只有一半概率命中。二者单次平均 W 都是 50%，$C_\pi$ 分别是 0 和 1/16。后者也可能来自无视请求的随机输出，故只观察到非零不构成证据。

**命题一，忽略请求时的上界。** 假设固定场景，执行分布完全不随请求改变，每条轨迹只能被核验为一个互斥行为类，核验者看不到请求，质量权重在 $[0,1]$，不同轨迹噪声条件独立。此时 $\sum_i p_i\le1$。对任意事前指定的首选 $i$ 有

$$
c_i\le p_i^2\sum_{j\ne i}p_j^2
\le p_i^2(1-p_i)^2\le 1/16 .
$$

第一步是并集界。对任意生成前的路由分布求均值仍成立。一个无视请求、等概率输出两类满分轨迹的模型达到界。无论有几种标签，界相同。完美控制两种满分行为且选择其中一种时可达到 1。该界也适用于选择规则固定的贪心评价。

上界是**总体期望**的必要条件。观察 16 条中的一次成功不构成统计拒绝。单侧下界高于 6.25% 才与相应整体零假设不符，低于界不能推出模型无控制。跨请求共用噪声、通过结果选择首选、核验标签可以同时取多类、只筛已命中的评估场景都会破坏部分前提。若做纵横向多标签核验，则先固定一个互斥分区，或分别报告、重新推导。这个数值不用于设定成功门槛。

**命题二，能说明什么。** $c_i\le h_i\le p_i\le q_i$，所以该量下界约束了首选本身的质量。提高较松的下界并不保证提高真实均分。固定执行器、无正则且能精确优化路由时，令 $i^*=\arg\max q_i$，$a=\arg\max(q_i+\lambda c_i)$，则 $0\le q_{i^*}-q_a\le\lambda(c_a-c_{i^*})\le\lambda$。这个界对训练中不断变化的执行器和神经网络泛化误差没有保证。必须观察真实单次表现。

### 3.3　如何复用现有 16 条数据给信用

用 $H_i=u_{i1}u_{i2}$ 替换 $h_i$。令 $B_i=1-\prod_{j\ne i}(1-H_j)$。$\hat c_i=H_iB_i$，$\hat C_\pi=\sum_i\pi_i\hat c_i$。各请求的两次轨迹和不同请求之间均独立时，这个多线性估计在给定场景下无偏。不得先算两样本均值再平方，后者多出条件方差的一半。

1. **路由项**　对 $\sum_i\pi_i[\bar r_i+\lambda m\hat c_i]$ 求梯度，回报和联合项停止梯度。采样是强制枚举，路由概率来自当前观测。不得把八类等频索引当成从 $\pi$ 随机抽到的动作。
2. **执行项**　保留 R28 的原始回报策略梯度。额外给第 $k$ 类的两条路径相同的组边际系数

$$
a_k^{\rm extra}=\lambda m H_k\left(\pi_k B_k+
\sum_{i\ne k}\pi_i H_i\prod_{j\notin\{i,k\}}(1-H_j)\right).
$$

第一项奖励首选本身能兑现并已有备选。第二项奖励它作为另一首选的关键备选。在二值情形，已有其他可靠备选时该部分为零。两条路径都乘各自的条件路径对数似然梯度，按路径求和再按场景平均，不再额外除以 16 或 2。该系数已含路由概率。

**推导**　从每个场景的组奖励中减去把 $H_k$ 设为零时的反事实基线。基线与该类两条动作采样无关，乘任一条件分数函数的期望为零。原表达式对 $H_k$ 是线性的，作差即上式。严谨条件为采样器一致、路径密度正确、样本固定后重算似然、回报不经可微捷径回传、单次同策略更新、条件独立及常规的积分求导可交换。共享参数需把路由和执行两项加起来，分别停止另一项的直接梯度。原始梯度恒等式不直接适用于 PPO 多轮重放及裁剪、组内标准化、Adam、额外 KL 或分支缩放。将此附加项移植到裁剪 GRPO 是一项工程消融。

**实现**　同附的 dial_pair_credit.py 提供纯 NumPy 核心与可选 PyTorch 包装。按 [credit28.py](https://github.com/IDayday/VLA-AD/blob/fa7ea74/research/recogdrive-pareto/noisemap28-research/credit28.py) 和 [joint28.py](https://github.com/IDayday/VLA-AD/blob/fa7ea74/research/recogdrive-pareto/noisemap28-research/joint28.py) 传入 [B,8] 的 logits、[B,8,2] 原始条件路径 logp、同形状的 u 和 [B] 训练场景标记。先用单步同策略版本研究目标，再检查放入 DIAL 式裁剪后的表现。

~~~python
route_b, actor_b, C, coef = torch_bonus(logits, logp, u, eligible, mode="pair")
# R28 已经对原始执行分支的路径项除过 120，KL 保持原样
loss = base_loss + 0.05 * (route_b + actor_b / 120.0)
~~~

这里给出的额外 loss 由调用方乘一次系数。脚本已经在三类、每类两次、全部 64 种二值结果上检验四种模式、两种质量权重、期望与路由和执行两组梯度。NumPy 枚举与有限差分最大绝对误差约 $5.1\times10^{-12}$。尚未运行 Torch、GPU、模拟器或真实训练，不能由数值检查推出性能。

### 3.4　最可能失败的地方

- $H_i$ 的乘积会让几乎从不成功的动作缺少正信号。它适合保留 SFT 已学会的能力，无法从零创造动作。按初始可调用程度分层报告，重点看旧好解流失是否减少。
- 粗标签可能把略微变速判成新行为。固定核验规则，另以车道序列、目标分支和实质性进度变化做二次核验。独立于训练判别器的核验看不到请求、模型和分数。若增量只出现在阈值附近，停止语义主张。
- 保护备选可能让模型偏好容易保留多个解的行为。记录首选低分率、各项失败、零分和进度。真实回报不因错类被删除，合理的安全回退不会被直接扣分。
- 仅靠改路由也可能提高 $C_\pi$。交换新旧执行器和新旧路由做四格评估，同时测固定首选与强制类别对。仅路由改善时应按路由结果陈述。

## 4　最快能否定假设的实验顺序

### 4.1　第一天使用已有权重和缓存

- 用 D0、neg 和旧 V 固定生成前选择。优先用 NEW/pool/D0/scored.npz 的 48 键表，前 32 键只作发现，后 16 键只作评价。评估单批时每个场景随机排列 16 个独立噪声键，每一请求取两个互不重用的键。预定 100 次重排仅用于降低重排误差，先逐场景合并，再按日志聚合。不能把 100 次当成更多场景。若缓存缺少 F、实际类、分数或训练路由，只对缺项按原链补算。只有八个共享键的旧表可做同键对照，不套用 1/16 界。
- 同一张表依次算原生、旧 V、同场景内打乱请求与轨迹的对应、忽略请求的 neg。对 neg 自主分数应另训等预算路由。置换时保留每场景的轨迹、真实执行类和分数，重新算匹配。检查标签不确定、单一见证、停车、并线等子集。
- 输出原始 PDMS、W、W90、首选重复命中、首选与备选联合命中、任意两类重复命中、最大单条、附加系数非零率。对照先验支持数量和首选本身能力，报告至少多少场景会产生备选独有的信用。逐组汇报备选项系数绝对值总和占比，避免把首选项重复记功。
- 先用一半噪声找高回报请求，另一半重新执行，交换两半后平均。只估被选请求在独立噪声上的收益。另报告事后最高、最优固定请求、原生首选和旧 V。所有见证集、入选规则和干预子集必须在评价键之前固定。
- 在已经存在的多个 RL 检查点上用相同协议复算，缺少的检查点随基线运行补。研究主张要求看到真实训练中备选丢失，或在同等单次表现下关键场景存在可修复缺口。只拿人为破坏的 neg 作证据不够。

**研究端完成实验后决定是否扩展**　若在可核验的多解场景中，D0 的控制量和打乱对照没有稳定差异，先查语义与信号。若命中接近饱和、几乎没有能改变备选的样本，或只能在不可能的请求上观察到差异，不追加下一批长训。若已有基线在长程中既保住原有能力，又没有改选损失，就接受 DIAL 式均衡采样已经足够的结果。

### 4.2　只比较必要的训练组

所有主对照使用同一 D0、视觉表征、八类、场景顺序、训练反馈预算、评估键和单轨部署。以相同的原生路由起步，预先指定旧 V 加 D0 为冻结强参考。若改用 V 训练初始化，所有需要比较的组同时改，记录其额外监督成本。单 GT 基线 A 与原有最好 RL 结果须同协议实测后才进入主表。

| 组 | 做法 | 能排除的解释 |
|---|---|---|
| A | DIAL 式迁移，八类各二，组内统一标准化，路径裁剪和参考约束，明确分类头训练方式 | 相对出发点的增量。R28 的 global 是不同估计器，不能直接改名 |
| B | R28 global，按请求实际平均回报更新路由，按路由权重更新执行器，附加系数 0 | 直接对准回报是否已经足够 |
| C | B 加逐条质量一致性，脚本 single | 仅增加标签、一致性奖励或监督密度是否已经足够 |
| D | B 加首选自己两次兑现，脚本 repeat | 只提高同一意图的执行稳定性是否已经足够 |
| E | B 加任意至少两种行为各兑现两次，脚本 set_only | 只加集合覆盖是否已经足够 |
| F | B 加本方案，脚本 pair | 绑定自主首选与备选是否有独立收益 |

C、D、E、F 使用同样见证开关和质量定义。统一初始系数，记录实际梯度量级。额外对最强简单对照做等调参预算或按训练折初始梯度范数匹配的验证。A 到 B 同时改变了多项设置，不作单因素归因。**主比较是 F 对 D 和 E，且必须同时看到它相对 B 的效果。** 若对外写成直接改进 DIAL，再在 A 的共同裁剪实现上加同样的路由和边际奖励，与带相同路由的 A 对照，标明代理梯度。

**相关工作要怎样对照。** 不要求同一周把所有 VLA 重新训练一遍。CoMeT-VLA 风格的冻结执行器、平均质量加一致性路由可直接读缓存。D-GRPO 式分层均值与残差、DiffusionDriveV2 式组内与跨组截断至少应有一个强实现进入确认实验，保留相同路由、K 和真值接口。精确注明移植的思想和被省略的原论文模块。若算力只够 B、D、F，最多说明相对重复奖励的增量，不能宣称优于集合方法和 DIAL。

### 4.3　最终评估要给出可用的决策证据

| 评估 | 只允许什么信息 | 判断 |
|---|---|---|
| 自主单轨 | 标准观测，首选一次，原部署采样器一次。六个预定键分别独立调用后求平均 | 主结果为原始 PDMS，报告 NC、DAC、TTC、舒适、方向、进度、零分和延时。禁用评分后选优 |
| 能力审计 | 固定自选请求，强制枚举八类新键。核验动作由回放轨迹给出 | 预先指定 $C_g(W90)$、$C_g(W)$、原八键双命中、旧高分解保留和新增。按共同的多解场景分母计算 |
| 首选受限 | 路由只看观测和共同的允许集合，仍只生成一条 | 先用冻结参考路由确定被排除的同一个请求，各组共享，不能按各自结果挑场景。统计改选后 PDMS、可行且未实际执行禁用动作的比例、W90。另与只用第二名、剩余类均匀比较 |
| 独立行为核验 | 保留日志上做车道序列、道路分支或独立人工复核。要求同组至少两种动作可行 | 预先分层抽取 100 个场景对，记录无法核验数和两位标注者分歧。不得用同一几何阈值自证 |
| 迁移检验 | 同一协议用独立日志、第二个可得生成器或真实可用动作变化的成对场景 | 只有机械屏蔽时，仅陈述受限意图集合的重选表现。要声称道路变化下更强，需真实不同交通条件、重新计算可行性及仿真，或独立闭环再验证 |

首选受限实验包含一个负对照。在不改变任何交通条件时，任意屏蔽原来唯一合理的行为只会制造无解。只在屏蔽前已见证可替代行为的子集评估改选，同时公布其在全部日志中的占比。单一见证场景独立观察是否误导模型切换。所有指标均须另报全量成绩。不能把复算最高分、附加奖励或模拟器事后回填计入自主单轨。

**统计判据，实验前锁定。** 全部场景同日志配对，先场景后日志等权，按日志配对重抽 10,000 次。公开每个训练种子的数值、区间以及种子间差异。开发 256 帧和看过的 extra 992 帧不作为盲测。用未用于学习、选点和讨论的日志或保留评测。主比较预先指定 F−D、F−E，明确多重比较校正。正面故事优先要求 F 的单轨 PDMS 增长、相对 B 有用且独立核验的备选能力同步改善。另一个可接受的结论需预注册单轨非劣界，例如 0.3 分须先由业务容忍度与开发精度论证，单侧置信下界应高于 −0.3，且必须在有实际约束变化的评测中改选更好。区间覆盖 0 无法证明无损。若仅优化出的自定义指标上升、用不到备选，或简单单轨奖励已同样好，收缩或放弃该主张。

## 5　按投稿倒排

[ICML 2027 日期](https://icml.cc/Conferences/2027/Dates)和[官方征稿要求](https://icml.cc/Conferences/2027/CallForPapers)给出摘要 1 月 14 日、全文 1 月 22 日 23:59 AoE。对应北京时间 1 月 15 日和 23 日 19:59，日本时间均为 20:59。官方建议 12 月 31 日前办理 OpenReview 账号。按本轮实际使用范围记录 AI 辅助选题、文献综合、数学推导、实验设计及代码，并准备必需的 AI Disclosure Statement。还应留意投稿费用和减免申请通知。

| 日期 | 并行工作 | 当期交付 |
|---|---|---|
| 12 月 27–29 日 | 缓存重排、按 8×2 训练、实测训练吞吐，锁定保留日志。开始 A、B 的同预算准备 | 一张现象表、一张信号稀疏度表，六组同时排队 |
| 12 月 30 日至 1 月 6 日 | 继续并行 B、D、F 和 A，以同一计划跑到末期。C、E 及冻结路由对照尽早并行 | 每轮单轨、每五轮强制评估。短跑仅作接口与资源测试 |
| 1 月 7–12 日 | 优先补 D、E、F 的新种子、最强相关方法、独立行为核验和受限改选 | 核心效应及失败分层。1 月 12 日决定可支持的摘要主张 |
| 1 月 13–14 日 | 提交有实际证据的摘要和作者信息 | 不把仍在运行的结果预写成提升 |
| 1 月 15–21 日 | 锁定权重，完成保留评估、训练曲线、复现、匿名和披露 | 1 月 21 日冻结稿件，留出提交缓冲 |

[现有 R28 预算](https://github.com/IDayday/VLA-AD/blob/fa7ea74/research/recogdrive-pareto/noisemap28-research/SERVER_CODEX.md)为全局批量 64、每帧 16 条、每轮 1,330 次、20 轮。每组每种子 26,600 步、27,238,400 次训练反馈，六组一轮完整种子为 163,430,400 次，另计评估和重试。若每个独立训练组希望 8 天内完成，需要约 39.4 次反馈/秒，或平均每步不超过 26 秒，尚未包含排队和评估。单资源顺序执行六组则相应乘六。首 200 步计入正式训练，只记录耗时。六组直接采用完整训练折，资源有限则排队续跑，不缩短日程。

主读数为第 16–20 轮平均、末轮和全程曲线面积。独立评估用预先锁定的末轮或由开发规则选出的同一口径。训练与部署采样链分别记录。先用原始种子 901931，关键比较追加 901932、901933。单个种子只能形成初步结论。

### 服务器执行入口

见 [执行单](SERVER_CODEX.md) 与 [六组训练代码](train32.py)。本轮已批准的范围是种子 901931 的 A–F 全部六组、缓存固定计数及配套评测。追加种子、旧 V 交叉评估、强基线移植、统计推断和闭环验证是后续工作。

## 6　参考文献与检索边界

截至 2026 年 12 月 27 日。以下 57 条是按问题归档的引用候选，与 DIAL_ICML_2027.bib 对应。首组应进入相关工作主段。其余按实际实验和篇幅选择，不必将所有论文塞进正文。DIAL 的具体数值取自论文表格。部分新预印本根据论文索引、摘要和方法片段归纳，引用采用 arXiv 条目，不据此推断录用状态。对外投稿前按具体主张阅读所引版本的原文。邻近研究已经覆盖大量组件，本材料没有证明全球首创。

### 方法最接近的工作。正文必须直接比较或解释差异

| 编号 | 文献与引用键 | 已有结果和本课题处理 |
|---|---|---|
| 1 | [Driving Intents Amplify Planning-Oriented Reinforcement Learning](https://arxiv.org/abs/2605.12625) · DIAL | 训练时均分八意图并汇总优势。对照组保持 16 条和单次部署，区分原协议与本地迁移。 |
| 2 | [DiffusionDriveV2: Reinforcement Learning-Constrained Truncated Diffusion Modeling in End-to-End Autonomous Driving](https://arxiv.org/abs/2512.07745) · DiffusionDriveV2 | 已提出锚内和跨锚截断优势，且结合打分。比较优势规则时统一部署接口，原版多候选结果另表。 |
| 3 | [CoMeT-VLA: Towards Compact Driving Decisions through Trajectory Feedback](https://arxiv.org/abs/2612.01352) · CoMeT-VLA | 冻结动作解码器、共享噪声库、多次执行后用质量和一致性更新语言。必须比较平均奖励加一致性及只更新上游。 |
| 4 | [DriveMA: Driving Vision-Language-Action Models with verifiable Meta-Actions](https://arxiv.org/abs/2605.31271) · DriveMA | 通过轨迹反投影核验元动作，分轮分配奖励。直接排除把单轨一致性和分层信用本身作为原创。 |
| 5 | [Language2Drive: Do Vision-Language-Action Models Really Follow the Instructions in Autonomous Driving?](https://arxiv.org/abs/2610.16634) · Language2Drive | 同场景配对指令，直接测可行行为能否切换。这里需再检验自主首选和另一种行为能否分别重试成功。 |
| 6 | [Cartender: Verifiable Language-Conditioned Driving by Learning the Drives Not Taken](https://arxiv.org/abs/2610.26390) · Cartender | 合成同场景反事实指令、错配和不支持的指令。借鉴可行性筛选，未见证类别不作反例。 |
| 7 | [Clutch: Reasoning by Consequence with Selective Chain-of-Thought for Driving VLAs](https://arxiv.org/abs/2612.06901) · Clutch | 研究推理与行动失配，引入反事实监督和利用两条候选后果的选择。与生成前仅选一次的成本分开。 |
| 8 | [STEER: Route-Aware Adaptive Reasoning for Autonomous Driving](https://arxiv.org/abs/2611.00718) · STEER | 路线感知优势比较直接输出与推理。分路线对照有先例，本文关注不同驾驶行为的重复兑现。 |
| 9 | [Devil is in Narrow Policy: Unleashing Exploration in Driving VLA Models](https://arxiv.org/abs/2603.06049) · CuriousVLA | 同时从模仿数据和自适应采样拓宽策略。避免把多可行解加 RL 或采样多样性作为主张。 |
| 10 | [Behavioral Mode Discovery for Fine-tuning Multimodal Generative Policies](https://arxiv.org/abs/2605.11387) · ModeDiscovery | 机器人生成策略微调时发现潜在行为模式并以互信息保多样性。应对比模式可辨认度，尤其防止标签置换。 |
| 11 | [Aligning Multi-Trajectory Supervision with Policy Optimization for VLA Driving](https://arxiv.org/abs/2608.30122) · AMPT | 已有策略兼容多解监督、可行性优先的分组优化及迭代蒸馏。用作自身前作边界，披露共享数据与权重。 |

### 多解生成、场景先验和质量监督

| 编号 | 文献与引用键 | 已有结果和本课题处理 |
|---|---|---|
| 12 | [ManeuverFlow: Maneuver Hypothesis Generation with Future Evidence for Trajectory Evaluation and Refinement in End-to-End Autonomous Driving](https://arxiv.org/abs/2610.13409) · ManeuverFlow | 以动作假设和未来证据评价、精修候选。多模式先验和候选重排有直接先例。 |
| 13 | [CarPlanner: Consistent Auto-regressive Trajectory Planning for Large-scale Reinforcement Learning in Autonomous Driving](https://arxiv.org/abs/2502.19908) · CarPlanner | 上游模式与条件生成，结合 RL 规划。分开学模式和执行已有先例。 |
| 14 | [Beyond a Single Human Demonstration: Learning from Scored Trajectory Alternatives for End-to-End Driving](https://arxiv.org/abs/2611.27515) · DriveSTA | 由日志衍生打分备选轨迹并监督提案及精修。单示范扩增已有直接方案。 |
| 15 | [Drive-JEPA: Video JEPA Meets Multimodal Trajectory Distillation for End-to-End Driving](https://arxiv.org/abs/2601.22032) · DriveJEPA | 以视频表征和多轨迹蒸馏缓解单示范限制。用作训练数据来源对照。 |
| 16 | [FPD-Drive: Future Policy Distillation for End-to-End Autonomous Driving](https://arxiv.org/abs/2610.13232) · FPDDrive | 从特权未来蒸馏多目标和选择能力。测试时隔离未来特征。 |
| 17 | [FlowR2A: Learning Reward-to-Action Distribution for Multimodal Driving Planning](https://arxiv.org/abs/2606.24231) · FlowR2A | 将稠密模拟反馈作为生成条件。可与按意图条件生成后再反馈的路线区分。 |
| 18 | [DIVER: Reinforced Diffusion Breaks Imitation Bottlenecks in End-to-End Autonomous Driving](https://arxiv.org/abs/2507.04049) · DIVER | 以环境上下文扩展参考，再用强化学习优化扩散生成。需要区分候选质量和意图响应。 |
| 19 | [HAD: Combining Hierarchical Diffusion with Metric-Decoupled RL for End-to-End Driving](https://arxiv.org/abs/2604.03581) · HAD | 层次扩散和按指标拆解 RL。单纯拆分驾驶奖励不足以构成创新。 |
| 20 | [Drive As You Like: Multi-Head Diffusion with Reinforcement Learning for Personalized Driving](https://arxiv.org/abs/2508.16947) · DriveAsYouLike | 多头扩散按偏好优化。偏好身份与同场景行为可切换性不可混同。 |
| 21 | [Efficient Multi-Modal Planning with Reward-Guided Preference Optimization for Autonomous Driving](https://arxiv.org/abs/2609.38862) · EMPlan | 稀疏锚点、偏移和奖励引导的偏好优化。属于低成本多候选评价路线。 |
| 22 | [ICR-Drive: Instruction Counterfactual Robustness for End-to-End Language-Driven Autonomous Driving](https://arxiv.org/abs/2604.05378) · ICRDrive | 反事实扰动指令进行诊断。借鉴语义不变扰动与真正换行为的区分。 |

### 技能、条件策略与分层信用

| 编号 | 文献与引用键 | 已有结果和本课题处理 |
|---|---|---|
| 23 | [Diversity is All You Need: Learning Skills without a Reward Function](https://arxiv.org/abs/1802.06070) · DIAYN | 用技能可辨认性学习多种行为。互信息高时仍可能把左右语义对调。 |
| 24 | [Dynamics-Aware Unsupervised Discovery of Skills](https://arxiv.org/abs/1907.01657) · DADS | 关心可预测且相互区别的技能效果。用于区分行为差异与给定语义的对应关系。 |
| 25 | [One Solution is Not All You Need: Few-Shot Extrapolation via Structured MaxEnt RL](https://arxiv.org/abs/2010.14484) · SMERL | 在完成任务的前提下保留多种行为。质量与多样性并行已有先例。 |
| 26 | [Hybrid Actor-Critic Reinforcement Learning in Parameterized Action Space](https://arxiv.org/abs/1903.01344) · HPPO | 参数化动作中离散与连续决策分支已有成熟做法。 |
| 27 | [Data-Efficient Hierarchical Reinforcement Learning](https://arxiv.org/abs/1805.08296) · HIRO | 低层改变会使高层历史动作的含义漂移。解释为何冻结缓存只适合筛查。 |
| 28 | [Skill-Critic: Refining Learned Skills for Hierarchical Reinforcement Learning](https://arxiv.org/abs/2306.08388) · SkillCritic | 从离线技能先验出发，联合优化技能选择及低层策略。联合微调本身已有先例。 |
| 29 | [AIGB-R1: Self-Evolving Generative Auto-Bidding via Hierarchical Planner-Executor Optimization](https://arxiv.org/abs/2607.17281) · AIGBR1 | D-GRPO 用策略间均值差和策略内残差分别更新规划器和执行器。必须设置无联合事件的分层对照。 |
| 30 | [CF-MoE: Decision-Aligned Credit Factorization for Mixture-of-Experts Agents](https://arxiv.org/abs/2612.16587) · CFMoE | 对专家路由和条件动作分别分配信用。把选哪个与怎样执行拆开已有先例。 |
| 31 | [Thinkless: LLM Learns When to Think](https://arxiv.org/abs/2505.13379) · Thinkless | 决定是否思考与后续生成分别优化。是跨领域决策标记的先例。 |
| 32 | [Conditional Advantage Estimation for Reinforcement Learning in Large Reasoning Models](https://arxiv.org/abs/2509.23962) · CANON | 按条件进行优势估计。避免宣称首创分条件基线。 |
| 33 | [Stratified GRPO: Handling Structural Heterogeneity in Reinforcement Learning of LLM Search Agents](https://arxiv.org/abs/2510.06214) · StratifiedGRPO | 分层和整体标准化的组合。注意标准化改变目标的权重。 |

### 组级奖励、反复成功与选择偏差

| 编号 | 文献与引用键 | 已有结果和本课题处理 |
|---|---|---|
| 34 | [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045) · TauBench | 以多次尝试全部成功衡量可靠性。本文每一请求重复两次是有限预算近似。 |
| 35 | [Pass@K Policy Optimization: Solving Harder Reinforcement Learning Problems](https://arxiv.org/abs/2505.15201) · PassK | 至少一次成功的策略优化。这里需要指定首选和至少一种不同备选各自反复兑现。 |
| 36 | [Group-Aware Reinforcement Learning for Output Diversity in Large Language Models](https://arxiv.org/abs/2511.12596) · GAPO | 在整组回答上构造覆盖和多样性奖励。组级目标本身不能宣称原创。 |
| 37 | [SetPO: Set-Level Policy Optimization for Diversity-Preserving LLM Reasoning](https://arxiv.org/abs/2602.01062) · SetPO | 对样本集合定义多样性目标并按留一边际贡献赋值。直接对照去掉首选绑定的组奖励。 |
| 38 | [Breaking Winner-Takes-All: Cooperative Policy Optimization Improves Diverse LLM Reasoning](https://arxiv.org/abs/2605.11461) · GCPO | 让多次生成协作完成组级目标。区别是角色由部署路由和请求语义固定。 |
| 39 | [Uniform-Correct Policy Optimization: Breaking RLVR's Indifference to Diversity](https://arxiv.org/abs/2605.00365) · UCPO | 研究正确解内部的概率集中。保留多种正确解已有直接目标。 |
| 40 | [What Does a Routing Oracle Measure Under Stochastic Decoding? Coupling, Scorer Choice, and Single-Commit Ceilings](https://arxiv.org/abs/2607.03436) · RoutingOracle | 区分事后选优、噪声耦合和一次承诺的上限。引用此结论，单轨不与事后最高混排。 |
| 41 | [Oracle Gaps in Reliability Coverage: Sampling Noise or Policy Specialization?](https://arxiv.org/abs/2609.32996) · OracleGaps | 用置换检验拆分噪声与真实特化。用作场景内请求置换的先例。 |
| 42 | [Dynamic LLM Routers are Often Misguided](https://arxiv.org/abs/2610.02762) · MisguidedRouter | 强调固定和随机路由的必要性，防止以动态路由的表面收益代替增量。 |
| 43 | [EBPO: Empirical Bayes Shrinkage for Stabilizing Group-Relative Policy Optimization](https://arxiv.org/abs/2602.05165) · EBPO | 小组估计可向历史统计收缩。列作两样本稳定性对照思路，不作为新增训练模块。 |
| 44 | [Where to Spend Rollouts: Hit-Utility Optimal Rollout Allocation for Group-Based RLVR](https://arxiv.org/abs/2605.07114) · HORA | 基于追加命中的效用分配采样。自适应预算已有先例，本轮固定预算。 |

### 生成模型训练和评测协议

| 编号 | 文献与引用键 | 已有结果和本课题处理 |
|---|---|---|
| 45 | [ReCogDrive: A Reinforced Cognitive Framework for End-to-End Autonomous Driving](https://arxiv.org/abs/2506.08052) · ReCogDrive | 本地 VLA 和动作扩散头的起点。 |
| 46 | [NAVSIM: Data-Driven Non-Reactive Autonomous Vehicle Simulation and Benchmarking](https://arxiv.org/abs/2406.15349) · NAVSIM | 非反应式驾驶评测，限制对真实交互和闭环恢复的推断。 |
| 47 | [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) · PPO | 裁剪目标改变精确梯度的条件。必须标识代理更新。 |
| 48 | [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) · DeepSeekMath | GRPO 的基础文献，分开报告标准化和原始回报。 |
| 49 | [Training Diffusion Models with Reinforcement Learning](https://arxiv.org/abs/2305.13301) · DDPO | 用去噪链进行策略梯度。对应各步条件概率和完整路径。 |
| 50 | [The Mirage of Action-Dependent Baselines in Reinforcement Learning](https://arxiv.org/abs/1802.10031) · Mirage | 动作相关基线的理论和实际效果可能分离。仅比较方差无法证明有效探索。 |
| 51 | [Understanding Sampler Stochasticity in Diffusion RLHF](https://arxiv.org/abs/2510.10767) · SamplerRLHF | 随机采样器会改变训练效果。限定理论模型，不能直接把结论外推至 PDMS。 |
| 52 | [Precise: SDE-Consistent Stochastic Sampling for RL Post-Training of Flow-Matching Models](https://arxiv.org/abs/2605.23522) · Precise | 研究与 SDE 一致的流策略采样。解释为何训练链和部署链必须分别测量。 |
| 53 | [LC-GRPO: Bridging Train-Inference Gap for Flow-Based GRPO with Langevin Correction](https://arxiv.org/abs/2608.05600) · LCGRPO | 以 Langevin 校正处理训练推理差异。采样器落差已有直接方法。 |

### 策略评估与信用分配的补充原文

| 编号 | 文献与引用键 | 已有结果和本课题处理 |
|---|---|---|
| 54 | [Double Q-learning](https://proceedings.neurips.cc/paper_files/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html) · DoubleQ | 选择与价值评估分样本已有先例。禁止用同一批噪声选胜者和估计其期望。 |
| 55 | [Analysis of Classification-based Policy Iteration Algorithms](https://www.jmlr.org/papers/v17/10-364.html) · CBPI | 误选的价值损失可以指导分类，路由按后悔值加权已有理论。 |
| 56 | [On Many-Actions Policy Gradient](https://proceedings.mlr.press/v202/nauman23a.html) · ManyActions | 同状态多次采样与估计精度的关系。固定反馈总数和训练步数。 |
| 57 | [HiPER: Hierarchical Plan–Execute RL for Multi-Turn LLM Agents](https://proceedings.mlr.press/v306/peng26h.html) · HiPER | 多轮智能体已有分层规划与执行强化学习。单场景一次轨迹决策应单独说明采样分布。 |
