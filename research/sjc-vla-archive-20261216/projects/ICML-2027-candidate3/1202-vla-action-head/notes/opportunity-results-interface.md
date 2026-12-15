# TRAIN 机会头的选择与留出评估

输入目录为 `runs/opportunity-pilot-v1/{recipe}-s{seed}/`。四种配方是 `direct`、`direct_focused`、`all` 和 `all_focused`，训练种子为 `1202` 至 `1205`。各目录提供 `val.npz` 和 `hold.npz`。分析核对 16 份文件的 token、源录制、64 候选顺序和原生真值。每条策略预测同一输入的一条动作，依据两版预测效用均值加 `α×logprior`，同分取记录在前的候选。

```bash
python3 -B src/opportunity_results.py check
python3 -B src/opportunity_results.py select \
  --output evidence/opportunity-val-frozen.json
python3 -B src/opportunity_results.py assess \
  --selection evidence/opportunity-val-frozen.json \
  --fingerprint <select阶段冻结的SHA256> \
  --output evidence/opportunity-hold-assessment.json
```

`select` 只读取 768 个验证场景的 `val.npz`。选择文件保存逐文件哈希、完整 64 组合搜索表和预定义选择口径。主方法从两种 `joint` 读出选，对照从全部同预算非 `joint` 读出选，同时固定每族最佳。各候选先按场景均值再按四个固定训练种子等权平均。全体种子选同一配方及 `α∈{0,.01,.025,.05}`，验证分同分依次按读取名、配方名和较小 `α` 固定。预定义平衡敏感性按两个版本相对固定行为先验的较小验证增益选型，沿用同一动作打分公式。

`assess` 在读取 `hold.npz` 前验证命令行给入的指纹、重新计算完整验证决策，并核对登记的 TRAIN 验证成员。随后核对 1,280 留出场景，按 22 个源录制成簇共同重采样，保留固定四种子等权。主指标为已选动作的 v1.1 PDMS 与 v2.2 原生 `noEC` 分数等权均值。结果保留各版和各 seed 的差值、共同区间及扩展门槛。通过须同时满足平均增益至少 0.35 点、配对 95% 区间下界大于零、两版分别至少 −0.10 点。JSON 原生分与比率用 `[0,1]` 口径，扩展门槛用 0–100 点。

共同默认动作使用每个固定 seed 的 `direct` 配方的纯 `argmax(logprior)`。共同原生 oracle 只估同菜单余量。方法、对照、纯先验和 oracle 都在两版上用同一个物理动作，保留动作哈希、换动作比例和配对成绩。默认原生参考诊断使用 `(λ,u)=(1,5 m)`。物理分项报告原始与过滤后门、零门／满门率、`D`、`G×D`、原始门控米数，以及 `R>10 m` 的版内和两版共同子群。原始门是所含安全指标的积，单独碰撞率和越界率需要对应分项。参考诊断固定已选动作，以未参与曲线拟合的 `λ=.65,1.6` 搭配 `u=2,5,10 m` 替换归一化核，同一次执行的其余原生分项保持固定。

`check` 使用人工生成的两个互斥录制集合，故意改变验证字节和冻结指纹，确认程序在读取留出前拒绝失配，同时核对门与阈值等号的公式。该检查不使用真实模型输出。 [分析程序](../src/opportunity_results.py) · [登记契约](opportunity-pilot-contract.md) · [机会阈值诊断](opportunity-joint-addendum.md)
