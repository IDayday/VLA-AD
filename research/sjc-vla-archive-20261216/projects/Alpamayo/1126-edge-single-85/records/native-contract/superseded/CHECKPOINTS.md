# 单轨迹策略存档

[当前推荐指针及切换历史](ACTIVE.json)决定本任务的默认策略。每次启动推理会先核验文件 SHA-256。每条轨迹记录版本、存档 SHA-256、输入清单 SHA-256、种子和实际候选数。每个版本的配置、源码和输入位于只读目录，后续结果放到独立的 records 目录。档案和结果分别保留。

| 版本 | 父版本 | 本次改动 | 存档与科学证据 |
| --- | --- | --- | --- |
| v000-wide | 上轮已验收基线 | Edge 单候选，前向合成 120° 广角 | [配置](checkpoints/v000-wide/policy/config.json) · [完整校验单](checkpoints/v000-wide/CHECKPOINT.json) · [全量 77.36 / 75.70](records/v000-reference/full-statistics.json) · [四例回退重放](records/v000-wide/rollback.json) |
| v001-brown-front | v000-wide | 仅将前向重投影改为按源相机五参数畸变模型采样 | [配置](checkpoints/v001-brown-front/policy/config.json) · [源码变更和哈希](checkpoints/v001-brown-front/CHECKPOINT.json) · [运行记录](records/v001-brown-front/) |
| v002-brown-cross | v001-brown-front | 用标准输入中的 L1/R1 等相邻相机重建左右交叉广角 | [配置](checkpoints/v002-brown-cross/policy/config.json) · [源码变更和哈希](checkpoints/v002-brown-cross/CHECKPOINT.json) · [运行记录](records/v002-brown-cross/) |

## 回退和复现

在本任务包目录执行。只运行一个旧版本时直接指定版本；要切换本任务的默认策略，用 activate。切换只写入指针与历史，已保存的版本、成绩和轨迹均可继续复查。

```bash
python3 -B code/checkpoint.py verify v000-wide
python3 -B code/checkpoint.py activate v000-wide --reason '回退到已验收前广角基线'
CUDA_VISIBLE_DEVICES=0 python3 -B code/checkpoint.py run active checkpoints/v000-wide/manifests/smoke.json work/manual-v000
```

基础权重为共享只读资产，各版本存档保存实际权重分片的 SHA-256、上游 revision 与软件环境。运行时仍需相同的 PPU 环境与基础权重。任何后续权重适配必须另存增量参数或新权重并登记 SHA-256，不覆盖基础权重。新增实验版本从指定父版本冻结并登记；失败、退化或被否决的版本也保留。不同版本使用不同输出目录，带版本身份的旧结果不会被误复用。

[全部版本和最新验收状态](VERSIONS.md)自动扫描已冻结档案，包含从任意旧版本派生的分支。用 `python3 -B code/index.py` 刷新。每次冻结后将本次修改、数据清单和快照写入相应记录；推广或回退均需在 ACTIVE.json 的历史中留下理由。

[逐文件和父版本完整性核查](records/archive-audit.json) 保存了每个已冻结版本的根哈希和文件数。可用 `python3 -B code/audit_archives.py` 对所有版本重新核验。v007 与 v008 的部署目录均内置完整训练参数，v008 只改动相机取图和配置。

## 当前已验收版本

`v010-original-visual` 已通过完整 NAVTEST 与真实 16 卡端到端核验。可直接指定 `v008-original-residual` 运行旧校准器，也可用 `activate v008-original-residual` 切换本任务默认值。[最终回退演练](records/final-rollback-replay.json) 逐点核对了显式运行此前版本和通过 active 运行最终版本的结果。[v016 独立存档](checkpoints/v016-visual-axles/CHECKPOINT.json)，在用户指定的全量补测中得到 86.43 / 86.64；[与 v010 的同场景配对](records/v016-visual-axles/fulltest/VS_V010.json) 包含逐种子对照和会话级置信区间。所有配置使用各自的父版本和 SHA-256，不会因推荐版本变化而覆盖。
