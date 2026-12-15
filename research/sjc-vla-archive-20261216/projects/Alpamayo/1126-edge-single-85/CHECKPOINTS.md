# 原生输入适配的版本与回退

[全部版本](VERSIONS.md) · [当前默认与切换历史](ACTIVE.json) · [验收口径](records/native-contract/CONTRACT.json)

从 v018 起，版本仅改变输入构造，使用原生 2 Edge 的文本生成和动作采样。每次改动另建只读目录，包含推理及输入代码、配置、清单、父版本和文件哈希。用 `python3 -B code/checkpoint.py verify 版本` 核验，或用 `run 版本` 独立重放。默认策略可用 `activate 版本 --reason 原因` 切换。v000–v017 原始档案和所有运行记录保留，旧实验完整说明见[历史资料](records/native-contract/superseded/)。

并发、预取和输入复用属于执行配置。运行身份见[执行代码哈希](records/native-contract/execution/RUNTIME.json)，原串行入口仍包含在每个只读策略版本中。可用同场景、同种子直接比较[推理对照](records/native-contract/execution/PERFORMANCE.json)和[官方评分复核](records/native-contract/execution/PIPELINE-VALIDATED.json)。
