# 两次评分预算下的路由验收

路由器在当前场景的导航指令、历史运动和贪心驾驶文本上预测 `PDMS(IL) − PDMS(RL)`。预测为负时选 RL，其余选 IL。所有学习方法使用相同的直方图梯度提升回归器和阈值。每个抽样面板独立拟合一个模型，在完整 TUNE 覆盖上评价；八次重复用于衡量结果稳定性。

## 输入

读取 `results/feedback/{calibration,acquisition,validation}/labels.npz`。三组按完整行程隔离，且 token 互斥。基础键为 `token`、`session`、`features`、`delta` 和 `arms`。`arms` 依次为 IL、RL 各三次动作种子的平均 PDMS，单位为 0–100。`delta` 通过两列真实均分之差校验。TUNE 只用当前场景特征生成决策文件，随后才读真实 `arms` 计算成绩。

默认使用 acquisition 的 `draw_joint`、`draw_independent`、`draw_independent_cv`、`draw_marginal_is`、`draw_geom_cv`、`draw_risk_rank` 和 `draw_same_seed`。若来源提供 `draw_covariance_ot` 或 `draw_geom_active`，也使用相同预算跑八次。每个稀疏模型只用同一份 calibration 全标签和对应的一个 TRAIN acquisition 面板，每 acquisition 场景两次评分。

对照包括恒选 IL、恒选 RL、仅用 calibration 全标签训练的路由器和用 calibration 与 acquisition 完整标签训练的路由器。若输入含预先计算的 `proxy_delta`，则额外按固定符号规则评估其直接路由。

## 固定模型与指标

`HistGradientBoostingRegressor` 使用平方误差、75 轮、学习率 0.10、每树至多 15 个叶节点、每叶至少 80 样本、L2 正则为 1.0，禁用早停，随机种子为 20261121。全部模型使用同样的训练配置，验证侧没有阈值或面板选择。

每个模型在全体 TUNE 场景按选择的头取其真实平均 PDMS。八面板方法把八次各自部署结果取均值，并保留逐面板 PDMS、选择 IL 的比例以及八个 PDMS 的标准差。最佳单头指全体 TUNE 上均值较高的恒选对照。比较包含与最佳单头的差、与校准路由器的差，以及主方法相对各同预算基线的差。

95% 区间通过固定种子重采样完整 TUNE 行程 4,000 次，重采样后仍按场景计权。各方法和各面板共用重采样行程，最佳单头在各次重采样内重新计算。区间刻画留出场景的行程抽样波动。八面板训练标签造成的波动单独报告。

## 全量 TUNE 结果

两个源设计分别为原版 v0 和感知几何版 v1。两版共享同样的 41,258 个 calibration 场景、44,555 个 acquisition 场景和 55 维部署输入。每个稀疏面板使用 247,548 次已有校准评分和 89,110 次 acquisition 评分。每个面板的路由器均在同一批 17,475 个 TUNE 场景、32 段行程上验收。

| TUNE 方案 | v0 PDMS | v1 PDMS |
| --- | ---: | ---: |
| 恒选 IL | 93.2539 | 93.2539 |
| 恒选 RL | 94.7042 | 94.7042 |
| 仅校准集训练 | 94.6476 | 94.6476 |
| 全标签训练 | 94.7054 | 94.7054 |
| 独立抽样 | 94.7038 | 94.7038 |
| 独立抽样加控制变量 | 94.7041 | 94.7057 |
| 同种子 | 94.7048 | 94.7048 |
| 联合配对及抽样 | 94.7005 | 94.7059 |

v0 联合设计相对恒选 RL 的差为 −0.00368 个百分点，95% 行程聚类区间 [−0.01256, +0.00537]；v1 的差为 +0.00175，区间 [−0.00536, +0.01077]。v1 相对独立控制变量的增益为 +0.00021，区间 [−0.00390, +0.00414]。全标签训练相对恒选 RL 的差为 +0.00121，区间 [−0.01001, +0.01644]。这些验收未显示可确认的路由收益。[v0 全量指标](../results/routing-pilot/metrics.json) · [v1 全量指标](../results/routing-scene/metrics.json)

通过保存的逐面板决策重新计算了两版的全部 PDMS。恒选、仅校准、完整标签、原始独立和同种子对照的逐场景决策在两版完全一致。

## 复核

~~~bash
cd /mnt/workspace/ICML2027-Research/1130-idea-pilot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
python -B src/routing_pilot.py
python -B src/routing_pilot.py --feedback results/feedback-scene --output results/routing-scene
~~~

各版本输出 `metrics.json` 和 `decisions.npz`。`predictions/` 保存每个模型的验证预测及输入摘要，可在中断后复用。决策 0 对应 IL，1 对应 RL。

合成冒烟覆盖了八次独立拟合、固定路由对照、行程 bootstrap 和预测缓存复跑。故意放入异常形状的验证稀疏标签，程序完成评估时未使用该字段。合成样本只用于验证程序路径。
