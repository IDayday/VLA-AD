# R34　高回报驾驶策略能否保留原来可调用的第二种行为？

**服务器执行入口为 [SERVER_CODEX.md](SERVER_CODEX.md)**。先提交能独立运行的作业，不等 R32 全部完成。保留 R32/R33 的原进程和路径。首个种子 901931 的 G0 直接引用 R32 E，不再训练第三份模型。G1 和 G2 从 D0-200 分别训练，同一个冻结的训练折参照供两组读取。

| 任务 | 代码与执行文档 | 核心产出 |
|---|---|---|
| R34-1　共同噪声诊断 | [probe34.py](probe34.py) · [输入和指标](PROBE.md) | 同一新轨迹上记录物理行为、旧标签、门槛、得分、旧键流失与新键恢复 |
| R34-2　交通约束变化 | [counterfactual34.py](counterfactual34.py) · [配对格式](COUNTERFACTUAL.md) | 同一观测起点的正负干预、原生改选、旧计划、固定路由、强制备选 |
| R34-3　训练信号 | [grad34.py](grad34.py) · [研究设计](RESEARCH.md) | 在同一检查点及同一批路径上分开测量 PDMS、KL、E 和 F 的梯度内积，另用独立样本分箱 |
| 训练参考 | [engine34.py](engine34.py) · [reference34.py](reference34.py) | 同一份 D0 训练折参照，筛选与估值用两套独立采样 |
| G0–G2 | [retention34.py](retention34.py) · [train34.py](train34.py) | E、E 加固定保护、E 加按行为分组的投影对偶更新 |
| 调度与发布 | [run.sh](run.sh) · [queue34.py](queue34.py) · [export34.py](export34.py) · [publish.sh](publish.sh) | 根据资源和依赖并行调度。仅发布既定匿名计数和作业状态 |
| 研究端 | [研究设计](RESEARCH.md) · [文献边界](REFERENCES.md) · [BibTeX](R34.bib) | 假设、反例、推导、预定比较、停止将方法作为贡献的条件 |

本目录增量复用同分支的 [R32](../noisemap32-dial)、[R33](../noisemap33-replay) 和 [R28](../noisemap28-research)。仅下载本目录无法单独运行。R34 使用新的私有根与独立作业。模型输入仍是标准场景信息。常规部署只选择一次并生成一条。所有改变请求、固定路由和多次调用都属于离线诊断。

代码提交时 R32 和 R33 仍在运行。以下固定读数来自 [0d53853](https://github.com/IDayday/VLA-AD/commit/0d53853e2fea8af335aee8d47c2c0f13aabbea23) 及之前的计数。没有 R34 真实运行结果。实验结果另放在同级目录 noisemap34-results。
