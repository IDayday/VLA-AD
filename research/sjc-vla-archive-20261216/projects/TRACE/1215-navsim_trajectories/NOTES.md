# 发布记录

## 范围与核验

下载清单为 [expected.json](receipts/expected.json)。Google Drive 原件核对[文件元数据](receipts/clover.json)中的字节数、SHA-256 和 MD5。DriveSTA 固定 [Hugging Face 仓库 revision](receipts/hf.json)，校验 SHA256SUMS 的 Git blob ID，其他文件按 SHA256SUMS 核对。共有 16 个真实轨迹分片、一个不可拆分的共享元数据包和 24 份发布说明或原始清单。作者共用的索引中保留 SimScale 引用。

- [清单检查](code/inventory.py)交叉核对每个分片、场景 token、原始路径和成员数。统计为 [inventory.json](receipts/inventory.json)，其中 source_files 和 source_bytes 仅含外部清单列出的成员及直接下载的原件。
- [临时目录解包](code/stage.py)校验整个压缩包及成员。原包中自带的清单另行保留和计数，与对应外部清单逐条核对。解压后每个文件均从团队盘读回核对。
- [发布与复核](code/publish.py)只在所有分片完成后发布，正式路径再次逐文件读取。正式数量以 [验收记录](receipts/ACCEPTANCE.json) 为准，包括包内清单，不计本地 README。复核时在本任务包运行 `python -B code/publish.py verify`，只读团队盘并将结果写到本任务包。
- 依据 [PLAN.md](PLAN.md)，不读取 PKL 内部记录，不推断 CLOVER 覆盖率，不检查轨迹质量。

## 传输与恢复

1. 传输中曾出现 curl 28 和 92。已核对下载进程归属并停止本任务首版传输，保留已收字节。[断点续传](code/download.py)校验 Content-Range，重连时从已有字节继续。DriveSTA 的部分区间通过工作区已配置的 hf-mirror 获取，所有文件均使用固定上游版本校验。日志见 [首次传输](logs/download.log)、[镜像传输](logs/mirror.log)和[续传](logs/resume.log)。
2. 外部成员清单没有列出压缩包内的清单文件。首版解包在处理[共享元数据清单](logs/stage-first.log)和[轨迹分片清单](logs/stage-nav-first.log)时安全停止。核查原包后支持两种固定位置的原始清单，校验其内容，复用此前已验证的成员。最终记录见[解包日志](logs/stage.log)与 [completed](receipts/completed/)。
3. 团队挂载测试中 renameat2 的 RENAME_NOREPLACE 参数返回 EINVAL。改用独占创建目标空目录、核对归属并在同一挂载内重命名。已用临时目录验证新路径发布、同名拒绝和 inode 保持。发布不改动其他资产。

## 交付

- [团队盘入口](/mnt/data/navsim/trajectories/README.md) · [项目报告](../doc/work-output/1215-navsim_trajectories/report.html)
- [发布记录](receipts/published.json) · [全量回读](logs/verify.log) · [任务包副本清理](receipts/cleanup.json)。保留小型原始发布清单、代码和验收记录。
