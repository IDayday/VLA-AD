# 同一驾驶策略同步改选，能比逐端改选多获得多少收益？

**结论（2026-12-02）**　撤下“交叉差分保证同步改进”的独立方法主张。保留一个可证伪的问题。**同一冻结驾驶 VLA 给出候选时，哪些需要相邻端配合的改选，能由只看本次图像与自车历史的同一个动作头在新录制上实现？** 本次只查文献和代码。

## 一个反例和一个可检验的上界

以一条相邻边为例，每端的 0 表示旧策略实际选择，1 表示该端一条具体替代轨迹。用 $x,y$ 表示两端是否改选，$F_{xy}$ 表示边效用。收益为 $x(F_{10}-F_{00})+y(F_{01}-F_{00})+xyD$，其中 $D=F_{11}-F_{10}-F_{01}+F_{00}$。四帧相加要求目标能分解成节点与相邻边之和，节点只计一次。正式分数若含额外聚合，应重评完整输出。

设效用为 `[[4,5],[5,2]]`，等于逐端改选各加 1、两端兼容再加 4。每端单改都赚 1，双改亏 2。若两端局部观测和有序候选完全相同，同一确定性动作头只能选 00 或 11。先知可得 5，可部署最优仍为 4。完整反事实也无法区分端点角色。反例仅推翻普遍保证。[共享参数的表达限制](https://proceedings.mlr.press/v162/fu22d.html) · [局部观测下的专家蒸馏](https://proceedings.mlr.press/v139/warrington21a.html)

令 $H$ 为预先固定、包含旧策略的可部署硬策略类，$J(h)=A(h)+C(h)$ 为相对旧策略的平均收益，$A$ 累加逐端冻结邻居的收益，$C$ 累加该策略**实际双改**的交叉修正。分别令 $h_A$ 最大化 $A$，$h_J$ 最大化 $J$。因为 $A(h_J)\le A(h_A)$，有

$$0\le J(h_J)-J(h_A)\le C(h_J)-C(h_A)\le \max_{h\in H} C(h)-\min_{h\in H}C(h).$$

在训练录制上精确枚举小规则类。若交互摆幅低于预设的实际意义阈值，该样本与规则类的双端收益空间已经封顶。摆幅大仍可能选出同一策略。

## 最接近的先行工作

| 直接先例 | 本题仍需交代的差别 |
| --- | --- |
| 图贝叶斯博弈已优化按私有类型选动作的共同收益。Viviano 已用训练网络上的干扰信息，学习部署时只凭个人特征决定是否干预的规则。[图贝叶斯博弈](https://arxiv.org/abs/1108.0404) · [Viviano 论文](https://doi.org/10.1093/restud/rdae041) · [实现](https://github.com/dviviano/NetworkTargeting/blob/850fd0e5b46c7d682c877a2170a29dfab7474e64/R/gurobi_optimization.R) | 同一规则要跨时复用，候选随帧变化。协调图的 max-plus 和整段动态规划使用邻端信息。[Deep Coordination Graphs](https://proceedings.mlr.press/v119/boehmer20a.html) |
| COMA 固定他端动作，TRPO 限制更新步幅，HAPPO 顺序更新，CoPPO 协调同步步幅，MAPO 分析邻域优势与概率比。[COMA](https://arxiv.org/abs/1705.08926) · [TRPO](https://proceedings.mlr.press/v37/schulman15.html) · [HAPPO](https://arxiv.org/abs/2109.11251) · [顺序实现](https://github.com/PKU-MARL/HARL/blob/main/harl/runners/on_policy_ha_runner.py#L42) · [CoPPO](https://papers.nips.cc/paper/2021/hash/de73998802680548b916f1947ffbad76-Abstract.html) · [MAPO](https://arxiv.org/abs/2607.17924) · [MAPPO](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract.html) | 随机策略更新的理论保证不能直接用于硬 argmax。确定性多智能体 rollout 已给出借助公共信息或信号的改进条件。保留旧动作与独立验收亦有先例。[Rollout](https://www.mit.edu/~dimitrib/Multiagent_Sinica_2020.pdf) · [SPIBB](https://proceedings.mlr.press/v97/laroche19a.html) · [High Confidence Policy Improvement](https://proceedings.mlr.press/v37/thomas15.html) |
| DAgger 聚合学习者状态，LOLS 用续策代价比较局部偏离，结构化预测可直接最小化任务损失。[DAgger](https://proceedings.mlr.press/v15/ross11a.html) · [LOLS](https://proceedings.mlr.press/v37/changb15.html) · [结构化损失](https://proceedings.neurips.cc/paper_files/paper/2010/hash/ca8155f4d27f205953f9d3d7974bdd70-Abstract.html) · [延迟反馈](https://proceedings.mlr.press/v28/joulani13.html) | 录制固定、训练标签完整，关键限制是部署时看不到邻端。延迟反馈讨论标签到达时间。 |
| World on Rails 蒸馏动态规划价值，Versatile Scoring 学冻结规划器的候选评分，World4Scorer 通过 `sel[P]` 读取上帧已选轨迹。[World on Rails](https://github.com/dotchen/WorldOnRails/blob/7d0e3286c78f92b6b73271eedb96dbc1305e35dd/rails/bellman.py) · [Versatile Scoring](https://arxiv.org/abs/2609.01799) · [逐候选分量实现](https://github.com/PurdueDigitalTwin/Versatile-Scoring/blob/0a147d33c8f03f5395cb49bd01e1fc63e83f79ed/tools/dump_components.py) · [World4Scorer §3.5](https://arxiv.org/html/2609.36438v1#S3.SS5) · [重排实现](https://github.com/World4Scorer/World4Scorer/blob/7814310e0bd65c6e21f06b81eedfec2ac9a06aa9/tools/inertial_reranking/rerank.py#L72) | 整链先知与有状态重排应单列。 |

## 去留实验

1. 训练录制内固定旧动作、本地生成的替代动作及规则类，按录制划分拟合与校验。报告先知与局部规则各得多少、实际双改率、收益翻号率及其损益总量。重叠边共用中间动作。
2. 同候选、输入、容量和预算，比较逐端优势、同改选率的分差门槛、直接优化硬策略联合效用与反事实筛选。只赢前两种，尚不能归功于筛选。独立留出录制上给出配对收益单侧下限，并分报舒适、碰撞、进度。蒸馏头须重评其实际输出。
3. 替代研究可检验**本帧看得见的哪种状态能区分“只改一端”和“两端可同改”**。可用训练录制交叉拟合“历史制动变化”与拟部署邻端的有符号修正 $yD$ 的关系。只估改选概率会丢掉它与损益大小的相关性。若同改选率分差门已解释增益，或增益靠牺牲碰撞与进度换取，停止该方向。结论限于录制回放。
