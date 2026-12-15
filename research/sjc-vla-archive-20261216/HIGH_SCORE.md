# Alpamayo 2 Edge + DrivoR：高分方案实现

本页以 [1214-ga-full-navtrain](projects/Alpamayo/1214-ga-full-navtrain/) 的代码与回执为准；上一批 GD1/GA1/GD2/GA2 预实验与此次完整 NAVTRAIN 正式实验分开保留。

## 结构

```mermaid
flowchart TD
  A[多视角四帧图像、历史运动、导航] --> B[Edge VLM：冻结原参数，语言 LoRA]
  B --> C[第7、14、21、28层 KV]
  D[64个可学习Query + 11维自车状态编码] --> E[四层生成Decoder]
  C --> E
  E --> F[64 x 8 x 3 轨迹]
  F --> G[轨迹几何编码 + 四层评分Decoder]
  C --> G
  G --> H[6或8个分项预测，固定公式组合]
  H --> I[最高分轨迹]
  H --> J[GA2-EC：跨帧舒适性重排]
```

1. 基模为 nCOC SFT E7 / checkpoint-11095。代码删除原始动作专家和语言输出头。视觉编码器、投影和语言原参数冻结；LoRA rank=32，V 覆盖28层、Q覆盖前27层。
2. 生成器使用64个256维可学习Query，加上11维自车状态的线性编码。四个Decoder层依次读取VLM第7/14/21/28层KV；MLP输出每条轨迹的8个(x,y,heading)，0.5秒间隔、4秒未来。64槽位没有预设64种驾驶意图，也未发现额外的显式多样性正则。
3. 评分器将候选的24个坐标值编码为256维，再通过独立四层Decoder读取同一组KV。每项用256→1024→1的MLP预测。
4. GA1的六项为NC/DAC/DDC/TTC/EP/Comfort；GA2的八项为NC/DAC/DDC/TTC/EP/TLC/LK/HC。分别表示碰撞、道路可行驶性、行驶方向、碰撞时间余量、进度、红绿灯、车道保持及舒适性等分数。

GA2 的选轨公式：

`S = NC * DAC * DDC * TLC * (5*EP + 5*TTC + 2*LK + 2*HC) / 14`

GA1 当前代码的选轨公式是 `NC * DAC * (5*EP + 5*TTC + 2*Comfort) / 12`；DDC 被监督，但未出现在该 v1 选轨组合式中。以上是归档实现的描述。

源码：[model.py](projects/Alpamayo/1214-ga-full-navtrain/code/model.py) · [assets.py](projects/Alpamayo/1214-ga-full-navtrain/code/assets.py) · [输入处理](projects/Alpamayo/1214-ga-full-navtrain/code/data.py)

## 训练

- 生成损失：对64条候选计算与真人未来轨迹的L1距离，仅使用最接近的一条，即 best-of-64 模仿学习。
- 评分监督：每次前向产生的64条轨迹交给CPU NAVSIM仿真，取得分项真值，使用逐项BCE。总损失为生成损失加按`6 / 分项数`缩放的分项BCE之和。
- 评分器输入候选坐标时做detach；评分损失不沿轨迹坐标直接反传至生成器，两路损失仍共同更新共享LoRA等参数。
- v2进度标签按参考轨迹与当前单候选归一化，避免候选集合改变单条动作的标签；代码检查了批量标签与官方单候选评分的一致性。
- 每组单节点16卡，10轮，全局batch=64；AdamW，LoRA学习率5e-5、动作头2e-4、weight decay 0.01、10%预热加余弦退火。
- 训练种子2；主评测种子20261122。每轮103,288个唯一训练token，完整课程16,140次更新。

源码：[train.py](projects/Alpamayo/1214-ga-full-navtrain/code/train.py) · [labels.py](projects/Alpamayo/1214-ga-full-navtrain/code/labels.py) · [完整计划](projects/Alpamayo/1214-ga-full-navtrain/PLAN.md)

## EC 重排

GA2-EC复用GA2的候选和预测分。当前候选经自车动力学rollout后，与上一帧实际已选计划对齐，使用扩展舒适性检查；通过者保留原分，不通过者乘0.01，再取最高分。首帧或历史失效时使用原排序。只使用当前可见自车状态、时间、候选、预测分和先前已选计划，选轨后才计算评测奖励。

同一份E9权重：ePDMS **94.40610595068058 → 95.2202275944668**，增加 **0.81412164378622**；PDMS **93.98654262997648 → 93.82118058619551**。这是同权重配对，不把不同轮次的最佳点差值当作纯重排收益。

源码：[geometry.py](projects/Alpamayo/1214-ga-full-navtrain/inertial/geometry.py) · [navtest.py](projects/Alpamayo/1214-ga-full-navtrain/inertial/navtest.py) · [逐轮配对CSV](results/paired_ec.csv)

## 成绩解读

原始Edge到nCOC基座的提升发生在前置NAVSIM SFT阶段；新动作头与新增训练在88.83/88.72基础上达到GA1的95.55 PDMS、GA2的94.43 ePDMS；EC达到入选95.22 ePDMS。多候选覆盖、评价指标监督、共享VLM适配和跨帧重排是实现机制；本轮结果不足以逐项量化KV读取、LoRA、候选数量的独立贡献。

训练使用官方训练85,109场加官方验证18,179场，本轮没有独立NAVVAL。NAVTRAIN与NAVTEST的token交集为零，但NAVTEST参与选模，因此不能视为未用于开发的封存测试结果。主表是一评测种子记录。GA系列AlpaSim Scene Score为0.4732～0.5443，低于原始Edge的0.9234，跨基准收益不一致。

[原始结果JSON](projects/Alpamayo/1214-ga-full-navtrain/records/results.json) · [正式HTML报告](projects/Alpamayo/doc/work-output/1214-ga-full-navtrain/report.html) · [跨基准CSV](results/high_score_summary.csv)
