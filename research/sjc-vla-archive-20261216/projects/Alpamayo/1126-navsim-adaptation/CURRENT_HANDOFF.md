# NAVSIM 适配与配对验收

- 范围见 [PLAN.md](PLAN.md)。第一批推理和评分代码只读。所有模型权重冻结。正式章节在[研究报告](../doc/work-output/1126-navsim-adaptation/report.html)。
- [原版重放](work/archive-parity.json)、[入口重放](work/entry-parity.json)、[逐场景时钟审计](work/observations.csv)、[按导航方向与 ReCogDrive 对账](work/reference_by_command.json)可独立复核。
- 公共队列组为 `navadapt1126`。每模型按 TUNE 预选一个标准输入候选并在固定 NAVTEST 留出复验。真实 nuPlan 10 Hz 使用单独的 TUNE 可对齐日志。路线措辞为单独的验证。排队、领取、执行、推理完成和评分验收分别见[进度](work/progress.json)、各运行的 INFERRED.json 与 ACCEPTED.json。
- 由 `code/watch.py` 监控第一组选择与验证，`code/finish.py` 汇入独立路线实验，只有取得所需回执后才发布 `work/final.json` 与 `work/policy.json`。若公共 watch 因其他旧节点失联而预警，当前任务可按上述组和实际 JobId 查询。重复启动监督前先核查进程与已有回执。
- `run_policy.sh MODEL MANIFEST OUTPUT --policy accepted` 运行最终选定的标准输入策略。MANIFEST 格式见 `work/smoke.json`，OUTPUT 应为任务包内独立输出目录。固定实验种子可通过 `--seeds` 传入。每个 token 返回一组八个本车坐标位姿；每个种子独立出一条轨迹。

## 验收结论

Edge 合成前广角已完成 NAVTEST 全部 12,146 个场景、三个种子的 v1.1 与 v2.2 正式验收，结果为 77.36 / 75.70。原版为 70.47 / 69.37。真实评分与全量重放的 96 个留出主 token 在两版均逐值一致。[全量统计](work/full/statistics.json)

1.5 标准输入沿用第一批设置。选定的额外 nuPlan 实拍 10 Hz 协议在 NAVTEST 96 个日志、三种子上得到 77.17 / 75.54，对应原版 65.47 / 63.77。当前三路前摄在两臂逐字节相同；TUNE 的 59 个独立日志亦支持改善。[测试侧 v1](work/frequency/holdout/1.5/dense-v1.json) · [测试侧 v2](work/frequency/holdout/1.5/dense-v2.json) · [原始帧来源](work/frequency/raw-test/coverage.json)

全量成绩按 [full_analysis.py](code/full_analysis.py) 复查。仅当有新的授权任务时重新提交。历史提交使用的生产入口快照保存在 `work/frozen-route-entry/`，当前入口额外支持按输入身份接续和写入项目内调用方的任务目录。
