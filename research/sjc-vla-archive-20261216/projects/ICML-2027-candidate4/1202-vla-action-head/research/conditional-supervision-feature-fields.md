# 盲侧 TUNE 面板字段与复核

正式分析以同一目录下三份面板和 `SEALED.json` 为输入。封存以目录级原子发布，要求 `status=sealed`、`mode=full`、`split=TUNE`，并核对合同、各面板及读取源的字节 SHA-256。主面板和 64 项敏感性保持原 512 场景的同一顺序，公开面板沿用完整 TUNE 观测语料顺序。三个面板均含 32 个源录制，连接键为完整 token。任何场景缺失、重复或所属源录制改变都会中止。 [锁定合同](conditional-supervision-contract.md) · [导出器](../src/conditional_supervision_features.py)

| 面板 | 样本数 | 每场候选 | 回报来源 |
|---|---:|---:|---|
| `native48` | 512 | 48 | 自建 256 库，原生 v1 score 与 v2 score_no_ec 等权，32 个状态相容项和 16 个全局覆盖项 |
| `native64` | 512 | 64 | 同一场景和分数，含额外 16 个原登记状态相容项 |
| `public48` | 17,475 | 48 | 已有 8,192 库，DA-WAM v1 发布标量与 DriveSuprim v2 分项代理等权，32 个状态相容项和 16 个全局项 |

## 分析字段

- `tokens`、`sessions`、`logs` 保留完整键。 `frames`、`source_indices`、`corpus_rows` 分别记录帧、源索引和 TUNE 观测语料行。 `source_rows` 是本面板的静态回报源行。
- `C` 是同场最大回报减去实际困难距离回归损失在最小值 (10^{-5}) 内的候选中最高回报。 `g` 是严格 `C > 0.05` 的布尔数组。回报及 `C` 均以原 0–1 尺度存储。
- `X` 的列由 `feature_names` 给出，依次为最大值、均值、范围、总体标准差、严格零回报比例、距最大回报不超过 0.05 的比例、10 个等宽回报分箱的自然对数熵、不同回报级数、当前速度、左转直行右转停止四个 one-hot 指令，以及三个热启动头最近合格动作的 φ 距离均值。`C` 和 `g` 单独存储。当前速度是横纵速度的欧氏范数，单位 m/s。停止列在该 TUNE 语料恒零。
- `warm_phi_distance` 的三列遵循原 `reversal-s1`、`reversal-s2`、`reversal-s3` 顺序。对每条既有热启动轨迹，计算与 `q >= qmax - 0.05` 的候选中最近的未平方 φ 距离。两臂三种子的原始 init 权重路径与这三个起点逐一核对，逐场预测和来源回执及权重 SHA 写入封存。
- `aux` 是既有 24 维因果状态，`command` 和 `command_key` 保留原单热向量及其位编码。

## 动作来源与复算字段

- `candidate_ids` 是本面板所属库内的动作 ID，`candidate_poses` 是对应的 8×3 轨迹。原生面板的 `candidate_source_slots` 是原 64 菜单位置。公开面板用此字段记录原近邻顺位（来源 0）或固定全局顺位（来源 1）。`menu_origin` 分别记录状态相容 0、全局 1、原生 64 敏感性的额外状态相容 4。
- `returns_v1`、`returns_v2` 和 `q` 与动作 ID 原顺序一致。原生分保留 float64，公开分使用既有 FP32 代理。 `hard_regression_losses` 是在每个候选中心的 FP32 实际目标，`hard_pair_positions` 是按原 FP32 TopK 选中的 16 个边在本行候选中的位置。 `near_min_loss_mask` 和 `qualified_return_mask` 分别记录最小损失容差和高分门的成员。
- 公开局部池使用原 `eligible_actions` 的 256 个当前状态近邻。先以 `SHA256(ASCII("270643:<token>"))` 首 8 字节大端整数作为该 token 的 PCG64 种，从 256 顺位均匀无放回取 32 个。全库用同一 PCG64 全局种 270643 排序，去掉已取的 32 个 ID 后取前 16 个。近邻查询和随机数只使用可见状态、库轨迹、token 和锁定种子。公开 v2 代理使用已有的 `NC × DAC × DDC × TLC × (5 EP + 5 TTC + 2 LK + 2 HC) / 14`。
- `SEALED.json` 的 `audit.opened_input_paths` 由实际文件打开事件记录。白名单包括研究合同/初始化配置、TUNE 状态与录制键、静态库和分数、三个原始热启动来源。当前状态文件以逐帧相等核对 512 场景的双来源交集。正式封存逐字节验证全部 137 个公开 v2 TUNE 标签块和公开 v1 TUNE 标签源。CPU 门核验触及的 v2 块及实际读取的 v1 FP16 标量摘要。

## 四场 CPU 工程门

预登记母面板首四行，来自四个录制。按 48、64、48 三种菜单逐候选调用现有 `level_objective`，合计 640 个真实中心，损失绝对差均为 0。独立从 NPZ 的回报及损失重算 `C` 和 `g`，验证三份面板与四行 token，重算回执所列 45 份来源及输出字节 SHA。四线程导出用时 1.58 秒。正式全量的资源由四 GB 公开源的磁盘校验主导。 [技术回执](../runtime/conditional-supervision-features-smoke/SEALED.json)

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' \
  python -B src/conditional_supervision_features.py --mode full --threads 4 --batch-size 64
```

按 token 读取一个样本时，可只打开所需字段。

```python
with np.load(path, allow_pickle=False) as panel:
    row, = np.flatnonzero(panel["tokens"] == token)
    record = dict(C=float(panel["C"][row]), g=bool(panel["g"][row]),
                  X=dict(zip(panel["feature_names"], panel["X"][row])),
                  candidate_ids=panel["candidate_ids"][row])
```
