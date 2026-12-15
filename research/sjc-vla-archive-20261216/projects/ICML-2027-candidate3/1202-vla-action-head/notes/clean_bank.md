# TRAIN 专家词表及原生反事实监督

从冻结 TRAIN 的 85,813 条真实专家轨迹拟合 1,024 个动作。覆盖 130 个源录制会话。聚类仅用 8 个 0.5 秒物理位置与周期化航向，周期航向分量按 3 米加权。固定种子 `20261202`，用每个聚类中最近质心的真实专家动作作为词表动作。候选数组保留其源 TRAIN token、初始纵向速度/加速度和路线指令。原始日志中 8 个抽检动作与拟合输入逐位相同。TRAIN 内分派到 medoid 后的 XY ADE P50、P95、P99 为 0.254、0.691、0.980 米。 [词表验收](../evidence/clean_bank/BANK.json) · [原始专家轨迹核对](../evidence/clean_bank/raw-expert-parity.json)

统一使用原生 8×0.5 秒后轴自车命令评分。每个场景从 1,024 条动作选 64 条。前 40 条依据场景当前 `(vx, ax, route command)` 与词表动作的观测条件计算距离，其余 24 条以 token 哈希从未选中的动作均匀抽取。速度、加速度尺度分别为 2.0 m/s 和 1.5 m/s²，每单位指令 L1 差加 2.0。该选择在独立于原生评分的候选表生成过程中完成。40+24 规则可用于只读当前运动与路线的部署侧。无场景未来目标参与其候选子集选择。

`cache/clean_bank/BANK.npz` 包含 `poses[1024,8,3]`、`expert_token[1024]`、`observed_state[1024,6]`、`cluster_count[1024]` 和 `interval=0.5`。`TRAIN-candidates.npz` 按 token 索引全 85,813 个 TRAIN 场景，`TUNE-candidates.npz` 对应冻结的开发面板 1,577 个场景。二者均为 `[N,64]` 候选索引且每场景互异。首个标签批次中的 4,000 TRAIN token 以源录制分层、会话内哈希固定选取，覆盖全 130 个 TRAIN 源录制。TUNE 直接继承上一阶段完整日志开发面板。

固定 64 动作用于采集监督和固定菜单对照。正式部署可评价全部 1,024 条动作，或仅筛出观测状态最相近的 40 条。模型无需输入场景 token。`aux[16]` 是纵向速度，`aux[18]` 是纵向加速度，`aux[12:16]` 是左、直、右、停止四维指令。部署用 `deploy_ids(aux)`，输出 40 个动作下标，切到全库用 `poses`。`candidate_ids(aux, tokens)` 只给需要重放数据采集顺序的受控实验，用 token 固定 24 条探索动作。实际导出的 TUNE 1,577 组传感器 `aux` 逐行重现了采集表的前 40 条部署候选。TUNE 的固定 64 条保留整库最近专家动作的 69.1%，其近邻 GT XY ADE P50/P95 为 0.362/1.020 米。整库对应 0.306/0.797 米。GT 几何仅用作后验覆盖核对。 [实际 TUNE 接口核对](../evidence/clean_bank/tune-aux-parity.json) · [候选覆盖](../evidence/clean_bank/expert-geometry-coverage.json)

`clean_bank_score.py` 在每场景批量跟踪参考和所有候选，使用当前原生 scorer 取 raw centerline progress、raw constraint gates 及其他分项。用每候选自己的参考/候选分母精确重算 singleton。v2.2 的 progress 使用未遮蔽分子并按原生阈值裁切，随后应用同版 human penalty filter。v1.1 采用自己的 masked numerator 语义。v2.2 `score_no_ec` 适用于同场景训练监督，正式选择仍须逐政策计算相邻 EC。

DSW CPU 对两个协议分别保存 20 场景×64 候选的标签，在每场景抽三条和独立原生评分逐项核对，共 60 条/协议，最大绝对误差均为 0。v2.2 追踪评分 17.82 worker-s、读取缓存 3.08 worker-s。v1.1 相应为 9.40 和 3.10 worker-s。基于这个小样本，5,577 场景两版追踪和缓存读取估计为 9,316 worker-s，独立验算另计。单节点真实吞吐以任务结束时的回执为准。 [v2.2 CPU 验收](../cache/clean_bank/v2-pilot/complete.json) · [v1.1 CPU 验收](../cache/clean_bank/v1-pilot/complete.json)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B src/clean_bank.py
python3 -B src/clean_bank_score.py --panel cache/clean_bank/TRAIN-pilot.json \
  --version v2.2 --workers 3 --block 4 --verify 3 --output cache/clean_bank/independent-pilot
```

可在每个标签目录用 NumPy mmap 读取 `token.npy[N]`、`candidate_ids.npy[N,64]` 及 `metrics.npy[N,64,M]`。`complete.json` 给出分项名称、完整覆盖、文件哈希和原生抽检误差。所有 score 和分项保留 float64。v2.2 每动作 8 分项加 `score_no_ec`，v1.1 六分项加 `score`。对上游特征连接时按 `token` 验重对齐，`candidate_ids` 指向 `BANK.npz` 的同号命令。

```python
from clean_bank_api import CleanActionBank, CleanLabels

actions = CleanActionBank()
ids = actions.deploy_ids(aux)  # [B, 24] observed aux -> [B, 40] candidate indices
commands = actions.poses[ids]  # [B, 40, 8, 3]; commands for a single prediction stay at 0.5 s

labels = CleanLabels("cache/clean_bank/v2.2-TRAIN-4k", verify_hashes=True)
ids, metrics = labels[train_token]  # [64] action IDs and [64, 9] labels
goal = metrics[:, labels.metric_names.index("score_no_ec")]
```

首批 DLC 任务 `c3-1202-clean-bank-labels-v1` 在已绑定节点使用 0 GPU、28 CPU、48 GiB，24 个 worker，优先级 10。两版各生成 `TRAIN-4k` 的 256,000 和 `TUNE-dev` 的 100,928 条候选监督，逐场景抽一条独立调用，最大分项误差均为 0。v2.2 两面板分别用时 205.4、80.9 秒，v1.1 分别为 98.4、39.6 秒。块有自己的封存输入、完整回执和 SHA，失败可对同一输出续跑。 [队列提交回执](../evidence/c3-1202-clean-bank-labels-v1-submission.json) · [完整首批验收](../evidence/clean_bank/first-wave-acceptance.json)

20k 扩展沿用同一会话分层顺序。前 4,000 条逐条保留，后续 16,000 条与前缀无重合。两版用同一候选表及同一原生评分程序，仅补评新场景。合并验证词表、候选文件、评分代码和采样口径哈希相同。`v2.2-TRAIN-20k` 和 `v1.1-TRAIN-20k` 均完成，分别含 1,280,000 条动作监督和 20,000 条独立抽检，最大差均为 0，原 4,000 条逐位不变。新增 16,000 个场景各耗时 458.0 和 212.2 秒。 [20k 面板身份](../evidence/clean_bank/expanded-panel.json) · [20k 真实 CPU 验收](../evidence/clean_bank/20k-acceptance.json)

## 全量 TRAIN 与独立 TUNE 确认面板

冻结的 TRAIN 85,813 个场景中，原 20,000 个仍是会话分层顺序的前缀。新增 65,813 个拆成 16,454、16,453、16,453、16,453 四个分片。每个分片独立保存两版原生监督，每场景抽一条单独调用原生评分器验证。合并恢复 `TRAIN-full.json` 的 token 顺序，并逐值验证既有 20,000 个场景的标签复用与新分片的对齐。完整结果的加载目录是 `cache/clean_bank/{v2.2,v1.1}-TRAIN-full`。 [成员与数据身份](../evidence/clean_bank/full-expansion-plan.json)

`cache/clean_bank/TUNE-confirmation/panel.json` 单独绑定冻结的 15,859 个确认场景。26 个源录制与开发面板的 6 个源录制互斥。64 个采集动作沿用词表与原始日志当帧的速度、加速度、路线指令和固定探索。标签封存在 `cache/clean_bank/TUNE-confirmation/{v2.2,v1.1}`，用于冻结后的确认实验。 [原确认面板](../evidence/native/tune-panels/confirmation.json) · [开发面板](../evidence/native/tune-panels/dev.json)

队列评分每个分片申请 0 GPU、64 CPU、140 GiB、56 worker，优先级 12。每 32 场景保存封存输入和数据块哈希。同名分片使用相同参数接续，已验收的块与完成的协议直接复用。合并任务等待四个分片的验收文件，确认面板独立领取。以下为进入已绑定任务环境后的程序入口。

```bash
python3 -B src/clean_bank_full.py prepare
python3 -B src/clean_bank_full.py score TRAIN-add-01 --workers 56
python3 -B src/clean_bank_full.py score TUNE-confirmation --workers 56
python3 -B src/clean_bank_full.py combine
```

短 CPU 回填在 64 核正式分片暂无法领取时填充同一个 TRAIN 分片的未完成块。它按相同 panel 锁与版本 `run.lock` 排斥并行写入，重复验收已存在块，仅写原生格式的 block 和回执。v1.1、v2.2 的 seal 都与正式入口逐字节一致。首个 v2.2 回填用 20 CPU、16 worker，在 83.6 秒完成 32 块／1,024 场景，独立原生逐动作复核最大误差为 0。正式分片领取时沿用这些块和原有依赖。 [回填源码](../src/clean_bank_backfill.py) · [实际吞吐与复用](../evidence/clean_bank/backfill-01-v22-p01.json)

正式第 01 片的 token、动作 ID 和 float64 分项与原回填分块逐位核对，v2.2 复用 3,584 场景，v1.1 复用 2,816 场景。两版最终都覆盖本片 16,454 场景，每场景独立单条原生核对最大误差为 0。 [正式成品复用验收](../evidence/clean_bank/backfill-01-formal-reuse.json)
