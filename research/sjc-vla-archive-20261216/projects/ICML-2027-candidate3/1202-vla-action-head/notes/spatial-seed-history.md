# 三个独立空间种子的复验入口

[协议](spatial-seed-history-contract.md)已冻结。DSW 四个不同真实日志的三种子当前、上一接口共 24 次逐批核对，原 K64、传入原 argmax 的分值、赢家均逐位相同。当前和上一图像各四次，共享 8 次编码。两版原生评分完整接收 15 个策略。样例来自四个不同日志，在线臂在这里均为分支根，工程报告对缺少真实邻接的 EC 保留空值。[DSW 证据](../evidence/spatial-seed-history-dsw-v1.json)

真 16 卡 TRAIN128 已完成推理与 768 次同批形核对，256 次共享图像编码，31.40 秒，峰值 8.54 GB。该人口有 6 条合法在线边，开发 1,577 有 1,285 条。[TRAIN128 观察收据](../evidence/spatial-seed-history-train-audit-inference-v1.json) 开发 1,577 已登记。开发任务只依赖完成含真实数据的 TRAIN 工程门，强度始终固定。两版原生评测后各自生成各种子的分值及录制聚簇区间。[TRAIN128 提交](../evidence/c3-1202-spatial-seed-history-train-audit-infer-v1-submission.json) · [开发提交](../evidence/c3-1202-spatial-seed-history-tune-dev-infer-v1-submission.json) · [包含正式三个面板的登记](../evidence/spatial-seed-history-registration-v1.json)

正式三个面板的提交命令已登记，当前没有提交它们。后续授权续跑时在任务根目录执行下行。全量推理依赖开发冻结评测，NAVTEST 和 NavHard 原生评分另依赖确认覆盖。每个正式面板保持三个种子和相同 15 个策略，NavHard 仅核对 225 个原生响应式双阶段组后交独立开封。

```bash
python -B src/spatial_seed_history_queue.py submit-formal
```
