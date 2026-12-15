# NAVTEST 锁箱的前置场景上下文

冻结清单 `inputs/qwen-navtest-lockbox.json` 固定 128 个不同场景 token；单进程 `python -B src/build_lockbox_context.py --follow` 对 `results/qwen-navtest-lockbox/predictions/<shard>/<index>-<token>.json` 中已原子发布的推理回执增量提取，128/128 完成后退出。不读取分数文件，也不将动作输出、未来、评分或结果标签放进特征。每次更新覆盖 `inputs/lockbox-context.json`，其 token 到 `{navigation_onehot, reasoning, history_2hz}` 的值可直接传给 `src/feedback_data.py::context_features`。原始字段口径与 `notes/features.md` 一致；模型训练或预测仅使用 value，token 用于对齐。

脚本仅在新回执存在时采用其 `il_greedy` 的前置 reasoning；检查两头共享 greedy 文本和 token IDs、冻结 manifest 哈希、场景键、当前和之前历史帧、导航 one-hot 和图像时间。旧 SDK 2.0 baseline 的相同 token、IL 主种子 greedy 仅用于逐场景比对文本、生成 token 序列和输入哈希；若存在差异依然采用新回执文本，差异记在 `results/qwen-navtest-lockbox/context-audit.json`，旧文本索引 `results/qwen-navtest-lockbox/legacy-greedy-audit.json`。前者也记录缺失和错误，不暴露结果分数。新回执 JSON 也包含动作数据，但代码未读取或使用动作字段。

尚未全部完成时，文件只包含已处理样本；必须核对 audit 的 `contexts == 128` 且 errors 为空。新预测按 16 场景一分片产出，脚本可随时重启，已提取场景不会重复处理。进度见 `results/qwen-navtest-lockbox/context-build.log`；已有输出与冻结 manifest 身份不一致时会停止，避免混表。

## 完整性验收（2026-12-01 UTC）

128/128 固定 token 全部存在，无提取错误；直接调用 `context_features` 得到 `(128,55)` 全有限矩阵。与旧正式推理的同 token 主种子逐条对比：128/128 的 reasoning、generated_token_ids 和 processed_input_sha256 分别一致；输出仍来自本次新 greedy。每条均通过当前/历史帧与导航校验。只核验输入与文本，未打开锁箱评分。
