# 全量 G2 评分头正式验收

两组均使用各自 B 冻结的同一模型，正式 NAVTEST 覆盖 12,146 场，NavHard 覆盖 225 组、5,912 个无损键。

| B 提名 | PDMS | ePDMS（含跨帧舒适度） | NavHard |
| --- | ---: | ---: | ---: |
| nativeS-softS-l0 | 93.72356 | 91.30251 | 39.88254 |
| six-components-l0 | 93.82224 | 91.49278 | 40.88048 |

两组均通过预登记的 93 / 90.7 双门。全量监督使用同一 72,075 个 A 场景，两协议各有 4,612,800 个固定槽原生分。Aux NavHard 首次 44-worker 进程池异常已保留原回执，后续按相同样本和预测签名降并发重试。

[正式总回执](../runtime/edge-scale-support/official-closeout.json) · [Base NAVTEST](../runtime/edge-scale-support/evaluation/base/TEST/pair-complete.json) · [Aux NAVTEST](../runtime/edge-scale-support/evaluation/aux/TEST/pair-complete.json) · [Aux NavHard 重试定义](../runtime/edge-scale-support/evaluation/aux/NAVHARD/retry-24-dispatch.json)

Base 和 Aux 的本次正式评测链已完成。教师自身候选上的全量对照训练仍在排队，08:28 UTC 核对时仍缺 `full-native/v1-complete.json`。Aux NavHard 的 24-worker 重试已通过，公共后置任务仅核对该回执后正常退出。 [教师对照训练定义](../records/edge-cluster/tasks/c4-edge-1204-scale-critics-teacher.json) · [Aux NavHard 正式回执](../runtime/edge-scale-support/evaluation/aux/NAVHARD/navhard-verified.json)
