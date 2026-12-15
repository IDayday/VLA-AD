# 同场原生候选排序外部验证

让各方法从同一个观测生成的同一组原生轨迹中选一条。候选是实际 Qwen-Drive 1.0-4B RL 解码结果，逐条用 NAVSIM v1.1 官方 PDMS 重评。每个场景只生成一次贪心驾驶文本，动作种子产生计划差别。该设计的单位是同世界候选选择，区别于先前双世界视觉时间输入或物理减速动作菜单。

## 探索与外部输入

- 探索复用已实跑 NAVTEST 的 128 场景和 44 个日期车辆行程，使用同一世界的 `rl_greedy` 分支各 32 条候选。CPU 入口默认只读 `[128,32,8,3]` 轨迹、覆盖和种子。标注只有在显式请求时解包。若用此面板调参，训练、校准和比较均按完整行程分组。
- 外部验证从官方 TUNE 冻结 **160 个真实场景**。公开盐 `icml27-navsim-native-ranking-tune-v1` 分别为日期车辆行程、日志和锚点做 SHA-256 排序，再按行程轮转，每个日志最多一个锚点，原始 `scene_token` 唯一。保留全部 32 个 TUNE 行程，与前述 NAVTEST 44 个行程没有交叠。选择只读取原始帧和官方输入／缓存绑定，未查看分数。2,560 个候选种子由 token 和位置预定。 [冻结外部清单](../results/navsim-native-bank/tune-inputs.json)

## 方法固定与公平比较

1. 首种子取冻结顺序第 0 条。每场做一次真实历史模型预处理、一次贪心解码和一次原生 K=16 动作专家前向，保留拍摄时间、缓存和每个实际噪声哈希。所有方法共用这一候选集。
2. 几何 medoid 按候选间八个 2 Hz 时刻的平均平面距离排序。轻量运动基线结合当前纵向速度、当前加速度和过去 0.5 秒速度差，形成直线几何参考，到达零速后保持停止。平局取冻结次序。决策时刻之后的自车轨迹不进入任何排序输入。
3. 学生使用现有 HUGSIM 开发域训练的 `all/dev.joblib`。`four`、`free`、`active_access`、`active_expanded`、`complete` 和 `random0`–`random7` 共用 ExtraTrees 风险预测器的结构和输入。源端 `complete` 为 119 场景的 6,458 条不同训练标签，`four` 为 476 条。它们在 TUNE 使用与源端相同的 17 点、4 Hz 航向修正 iLQR 跟踪特征，以及真实前视图的静态 12 维特征和单世界速度估计。对候选按 `(1−预测接触风险)×实际跟踪距离` 排序。速度支持取估计值 ±1.5 m/s 和中心，权重 0.2、0.6、0.2，截断到 0–30 m/s。TUNE 不用于拟合或定阈值。
4. 主终点是在完整固定 160 场景上，`complete_front` 相对 medoid 的官方 PDMS 成对差。前者仅在检测到中央车辆且按车宽估计间距为 3.75–35.0 m 时使用学生，其他场景选 medoid。另报所有学生无保护全域版本、同源 `four`、随机预算对照、首种子、轻量基线及同一候选集的 oracle。区间以完整行程为聚类单位作 4,000 次 Bootstrap。 [预注册](../results/navsim-native-bank/preregistration.json)

静态与速度的 CPU 输入已完成 160/160，52 场属于中央前车域。两条日志使用原生时间戳补偿，其中 `44ec84bb8a3b5671` 在四个模型槽内复用一张现有图，实际有三张不同曝光。所有候选复用同一张量，场景仍计入分母。

## 实测结果

32 个新行程的 160 个场景、2,560 条原生候选全部通过输入、轨迹、排序和官方分项验收。表中 PDMS 为 0–100，差值单位为分，区间按完整行程聚类。

| 方法 | PDMS | 相对 medoid 平均差及 95% 区间 |
| --- | ---: | ---: |
| 原生首种子 | 94.5304 | −0.0117 [−0.0432, +0.0209] |
| 几何 medoid | 94.5421 | — |
| 速度和加速度几何基线 | 94.5167 | −0.0254 [−0.0702, +0.0207] |
| `complete_front`（主比较） | 94.5793 | +0.0372 [+0.0133, +0.0626] |
| `four_front` | 94.5808 | +0.0387 [+0.0166, +0.0643] |
| 随机训练预算对照的 8 个 `*_front` 方法平均 | 94.5802 | +0.0381 [+0.0159, +0.0629] |
| `complete_all` | 94.7090 | +0.1669 [+0.1204, +0.2074] |
| 随机训练预算对照的 8 个 `*_all` 方法平均 | 94.7178 | +0.1757 [+0.1269, +0.2217] |
| 同候选池评分 oracle | 94.7609 | +0.2188 [+0.1757, +0.2589] |

`complete_front` 在 52 个前车域场景中全部改选，相对 medoid 有 20 场更高、22 场相同、10 场更低。相对 `four_front` 差值为 −0.00151 [−0.00863, +0.00422]，相对随机预算对照平均为 −0.00087 [−0.00649, +0.00352]。该候选池未显示证书扩展训练带来的额外排序收益。

官方进度在 99 场的候选间变化。责任碰撞和 TTC 在每个场景内的 16 条候选间完全一致，可行驶区域和舒适度在所有候选中均为 1。`complete_front`、`four_front` 和 `complete_all` 相对 medoid 的分差均来自进度。单场责任碰撞分量全为 0.5，两场 TTC 分量全为 0。这批候选提供的安全对照只到场景级，无法用它核验候选间碰撞排序。

DSW 单卡 698 秒完成全部推理，单场推理中位数 3.65 秒，动作批中位数 1.23 秒，PyTorch 峰值 11.71 GiB。CPU 单场独立官方评分中位数 0.612 秒，16 条轨迹的跟踪和排序中位数 9.73 秒。 [效果汇总](../results/navsim-native-bank/summary.json) · [验收与散列](../results/navsim-native-bank/acceptance.json) · [官方分项数据](../results/navsim-native-bank/official-components.npz)

## 可复核接口

`navsim_native_bank.py` 提供冻结清单、已有探索矩阵读入、共同形状和种子核验以及几何共识成本。将来新推理在 `results/navsim-native-bank/predictions/<token>.json` 写 `manifest_sha256`、`token` 和 `actions`。每条动作包含 `head=rl`、`candidate_index`、`action_seed`、`expert_noise_sha256`、原生 `[50,3]` 与送评 `[8,3]` 轨迹。逐场生成过程同时保留实际图像/自车预处理摘要、驾驶文本和时间开销。

`navsim_native_bank_score.py score` 逐场调用当前 `V1Scorer`，一次打开该场 metric cache，对每个候选分别调用官方单候选评估。`pack` 从同一批回执导出 `[160,16,8,3]` 送评轨迹、`[160,16,50,3]` 原生轨迹、`[160,16]` 的 0–1 PDMS 和有效掩码。分母固定，缺失用 NaN。`choose` 在 CPU 只打开动作和感知回执，将全部场景的选择哈希锁定后，`eval` 才读取目标分数。`audit` 复核每条轨迹的种子和实际噪声哈希与官方回执一一对应，另将总分、责任碰撞、可行驶区域、进度、TTC、舒适度、行驶方向整理为 `[160,16,7]` 的 0–1 矩阵。

```bash
cd /mnt/workspace/ICML2027-Research/1130-idea-pilot
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/navsim_native_bank.py freeze
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/navsim_native_bank.py exploration-check
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/navsim_native_bank_perception.py
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/navsim_native_bank_rank.py preregister

# 单卡交接后运行，两个 CPU 跟随程序可与推理并行。
CUDA_VISIBLE_DEVICES="${TUNE_DEVICE:?先设置已授权设备号}" \
  bash src/qwen_run.sh src/navsim_native_bank_infer.py
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/navsim_native_bank_rank.py choose --workers 4 --follow
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/navsim_native_bank_score.py score results/navsim-native-bank/predictions --follow

# 选择及官方评分都完成后运行。
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/navsim_native_bank_score.py pack results/navsim-native-bank/predictions
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/navsim_native_bank_eval.py
CUDA_VISIBLE_DEVICES='' bash src/qwen_run.sh src/navsim_native_bank_audit.py
```
