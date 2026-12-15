# 第三阶段复核入口

从 Qwen-Drive 项目根目录运行。任务目录为 `1127-batch2-rl-v1-text-correction/phase3`，入口以冻结的 RL 权重、v1.1 评分配置和单候选协议执行。基础预测及分项只读引用。

1. 用上级任务的 `code/prepare.py --below70` 创建独立候选清单、原三种子 trace 索引和 8 份审阅清单。用本目录 `code/history.py` 重新判定已有三种子完整的文本。
2. 用项目 `1125-qwen_drive_integration/code/run_model.sh` 运行 `code/materials.py`，重放三种子基线并验证实车与 PDM 动作参考。`code/reference_search.py` 对参考不足的场景尝试有界的时间重采样和侧移。参考使用评测设施仅限离线教师。原图、导航及模型可见证据由每场景 ready.json 索引。
3. `CUDA_VISIBLE_DEVICES=0`、`QWEN_DRIVE_RUN_CACHE=<本阶段 work/runtime 绝对路径>` 下以项目运行入口启动 `code/worker.py`。消息目录在 `work/incoming/`，请求与三种子推理和评分在 `work/jobs/<token>/<版本>/`。每次具体任务原子写入。服务空闲且 `work/stop` 存在时退出。
4. 见 [审阅手册](REVIEW.md)。`code/inspect_case.py TOKEN` 展示原文、官方分项与参考轨迹。`code/jobs.py TOKEN K PROPOSAL.json` 提交人工确认有证据支持的文本。`code/library.py` 建立同类已通过案例索引，附 TOKEN 后只查询。`code/transfer.py` 提供相同日志邻近时刻的候选经验，复用前仍要检查本场景事实。`code/shorten.py` 为当前部分有效稿测试不改变驾驶意图的简洁等义表达，所有入选稿均需满足原动作验收。
5. `code/live.py` 增量读取服务输出跟踪已评分进度。`code/summary.py` 按实际文件查覆盖。`code/report.py` 校验全部目标、专审与最终文本复核，产出正式统计和阶段章节。运行 `code/verify.py` 从三份原始评分表重建清单，逐次重算新稿验收、核对入选 token 和动作噪声，最后用上级任务的 `code/publish.py` 合并到正式 HTML 报告。

直接提取表征时，可读取 `work/replay-index.json` 的 `turns`，其中保存原文和校正整轮的文本、封口 token 序列、结束后缀及动作 anchor。`positions` 给出从 0 起算的完整输入序列位置，包含末内容 token、结束符和结束换行。筛选 `length_and_anchor_matched` 且 `three_seeds_70` 可取得三个种子都达标的等长、同句数、同锚点配对。该索引只含重放所需数据。

`work/accepted-pairs.json` 保存每个有效场景的校正目录和原始 trace 引用。`v1` 的逐种子文件以 seed 开头，`v2` 与 `v3` 的 inference.json 的 runs 字段以 seed 为键。每个原始引用可用 file + line + sample_id 取回当时的原始 token 与轨迹。后续使用句数相同、内容 token 数相同且动作 anchor 相同的配对时，筛选 matched_for_intervention=true。

定向复验的前测结果保存在 `work/followup/before/`。两组场景清单、原图风险对象投影、逐稿提案和独立复核均由 `work/followup/` 索引。`code/response_magnitudes.py` 基于前测候选计算固定噪声改文与保留原文换噪声的轨迹差。`code/followup.py` 核对两组各案预算、输入、噪声和通过稿的独立结论，再按步骤 5 发布累计结果。
