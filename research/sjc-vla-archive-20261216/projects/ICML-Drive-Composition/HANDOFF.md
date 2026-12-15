# 研究交付与复核入口

研究目录为 `/mnt/workspace/ICML-Drive-Composition/1202-factorial-policy`。本项目处理自动驾驶视觉语言动作模型的轨迹决策优化，改变同一条预测路线上的加减速和四秒行程，并分别测量整条计划跟踪与反复闭环驾驶造成的运动变化。

[中文研究报告](doc/work-output/1202-factorial-policy/index.html) · [匿名论文及附录](1202-factorial-policy/delivery/manuscript.pdf) · [便携复现包](1202-factorial-policy/delivery/anonymous-replication.zip) · [内部盲审历史](1202-factorial-policy/review/HISTORY.md)

## 实验证据

- 两家公开规划器均完成 12,146 个 NAVTEST 观测的配对决策再评分。Qwen 另有录制会话完全不相交的 TUNE 17,475 个观测，以及官方 NAVHARD 两阶段 225 组、5,912 个观测。两家模型的原生轨迹与便携评分器保存在[复现目录](1202-factorial-policy/delivery/replication/README.md)。
- 对 HUGSIM 的 12 个面板已完成 1,422/1,422 个回合，共 85,412 次闭环决策。48 个变更配置来自原 81 个重建，16 个同设备配置用于关闭控制器墙钟时限和补齐行程×节奏四格。这些实验各有明确的比较对象和样本范围。[闭环集中验收](1202-factorial-policy/results/hug/README.md)
- 官方风格主文八页，包含影响声明、AI 披露以及完整技术附录。第一个冻结稿（20 页）和首读意见逐字保留，修订稿（22 页）对应独立直接读稿历史。所有盲审意见与版本指纹以[台账](1202-factorial-policy/review/ledger.json)为准。[针对审读的处理](1202-factorial-policy/review/responses.md)
- 本项目一共提交 63 项 DLC 计算任务（48 项 CPU、15 项 16 PPU），全部完成，68 份科学回执完成哈希核对。科研占用 76.707 PPU·小时。独占时段内可归属的分钟监控覆盖 94.91%，按卡时加权的活动利用率为 46.79%。节点依原授权保留。[逐任务台账与监控口径](1202-factorial-policy/notes/infra-audit.md)

## 验证

从任务包运行 `OPENBLAS_NUM_THREADS=1 python -B src/verify_replication.py` 验证便携数据与统计，`python -B src/audit_main_claims.py` 核对正文数字。整稿定本是 `review/packets/<hash-prefix>/submission.pdf`；`delivery/manuscript.pdf` 复制自读稿时的实际文件。算法、数据接收和盲审三项依据分列保存。[作者侧自查](1202-factorial-policy/notes/self-check.md) · [会议投稿事项](1202-factorial-policy/notes/venue.md)

指定内审流程已于北京时间 07:12 完成。初读 4/6；修订稿的两名独立直接首次读稿均为 4/6，三人置信度均为 4/5。论文交付文件、冻结稿和复现包中的 PDF 指纹相同。[最终交付机器验收](1202-factorial-policy/delivery/verified-final.json)
