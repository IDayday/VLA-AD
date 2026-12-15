# WorldEngine 设施搭建

团队入口为 [使用说明](/mnt/data/WorldEngine/README.md) 和 [发布清单](/mnt/data/WorldEngine/manifests/publication.json)。首版只使用暂停前完整校验的 28 个文件，公网后续传输及定时限速见 [下载记录](NOTES.md#恢复下载和定时限速)。需要现成场景时，优先查询已安装清单。

```bash
export WE=/mnt/data/WorldEngine
export WE_WORK="$PWD/we-work"
"$WE/bin/we" inventory navtest
"$WE/bin/we" inventory navtrain --subset train --limit 2 --manifest "$WE_WORK/manifest.txt"
```

[正式报告](../doc/work-output/1215-worldengine/report.html) · [范围](PLAN.md) · [执行与恢复记录](NOTES.md) · [起点去重](receipts/existing-coverage.json) · [正式路径验收](receipts/team-test.json) · [原始日志评分比对](receipts/team-original-scores.json) · [新分片驾驶](receipts/part009-live.json)

备查入口包括 [首版清单](receipts/initial-existing.json)、[发布回执](receipts/released.json)、[主目录状态](receipts/monitor.json)、[按分片的读回记录](receipts/scenes/)。本目录可运行 `python3 -B code/report.py` 刷新正式报告。新增资产时先读执行记录，再按实际批准范围处理。
