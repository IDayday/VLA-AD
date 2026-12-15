# 选择动作头的前置场景特征

数据由 `python -B src/build_scene_features.py` 生成到 `results/features/scene_features.sqlite3`。仅使用一个 CPU 进程；重复执行跳过已完成分片，已有样本按 token 保持唯一，之后新增预测分片可追加；已完成分片应视为不可变，若原文件被覆盖或在原分片内追加，脚本不会自动检测，需另建新分片或新库。生成期保留 SQLite WAL，完成后使用只读连接查询。

## 口径与用法

`features` 表中的 `feature_json` 是唯一允许的模型输入白名单：

- `navigation_onehot` 为当前帧公开导航 [left, straight, right, unknown]；并非未来路况或标签。
- `reasoning` 是 batch1 Qwen 共用 VLM、动作头执行前 greedy 生成的文本。
- `history_2hz` 是当前及之前 4 个实测帧：各帧相对当前时刻秒数、相对当前自车朝向的前向/左向位置和 yaw、原始 ego_dynamic_state 的前/侧速度与加速度。时间间隔以实际时间戳为准；这不是重建的 10Hz 插值序列。

数据库中的 token、log_name、frame_index 和 session **仅用于关联、去重、审计和按行程分割**，严禁输入模型；split 是评估角色而非特征。训练提取时只读取 `feature_json`，并显式排除 token、log/session、frame_index、split 和 audit。没有结果标签、评分、未来、任一动作预测轨迹或旧方法输出。输入日志的 JSON 行含动作轨迹，但代码只访问预先列出的输入、reasoning、共享输入哈希、模型和种子进行一致性检查；不提取轨迹字段。原始 pickle 含整段 log，但仅索引 `[frame_index-3:frame_index+1]` 的当前与历史帧白名单字段。

TRAIN/TUNE 来自 `ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json` 的 indices；脚本验证每个完整 session 不跨两个集合。DATA 文件还包含 TEST 索引和位置，但脚本只遍历 TRAIN/TUNE，未读取 TEST 评分。测试集合留作独立评估。

导航可见性的代码证据：`Qwen-Drive/1126-batch1-baseline/code/nav_input.py` 从当前帧 `driving_command` 读取，检查 4 维 one-hot，作为 `driving_scene` 输入；固定的 NAVSIM v2 官方源码 `ReCogDrive/1102-navsim_v2_epdms_evaluation/vendor/navsim_v2/navsim/common/dataclasses.py` 在 `AgentInput` 的 `EgoStatus` 中提供 `driving_command`，构建 agent 输入时从历史帧读取。代码逐样本验证记录命令与当前帧一致且 one-hot，不把未知方向强行改成直行。真实部署仍须确保同样的导航指令可用。

## 检查与局限

同场景比对两个头、三个种子的 reasoning、完整视觉提示路径与时间戳、历史索引、导航提示及 `processed_input_sha256`；发现不一致即记入 failures，不静默挑选。`audit_json.complete_six` 标记六种组合是否齐全，`n_records` 记实际条数。校验原始四帧 token、时间顺序及相机时间不晚于决策时刻。不同本体字段一致不证明图片文件逐字节复核或跨软件环境永远一致；文本是否能独立支持选择动作头仍需训练和独立测试。记录结果的标注和可部署特征应分开保存与按 token 连接。

5 个实际分片小样本：320 个场景、0 失败；全量统计应以完整运行结束后本文件补充的数据库验收结果为准。源路径和现有设置见 `src/build_scene_features.py`，运行日志 `results/features/build.log`。SQLite 含 `staged`（中间审计）、`shards`（完成回执）、`features`、`failures`；默认保留中间记录以支持增量和核验。

## 全量验收（2026-12-01 UTC）

完整处理 1,614 个分片：TRAIN **85,813 / 85,813**，TUNE **17,475 / 17,475**，总计 **103,288 / 103,288**，失败 0；每个场景均具备六条模型/种子记录，且前置输入和文本一致。两个集合没有 session 重叠。全部记录特征字段匹配白名单，四帧运动数值有限。导航分布：左 25,966、直行 65,494、右 11,828、未知 0；常规时序 103,044、时序缺口 244。数据库约 654 MB，含审计暂存，不等于纯模型特征体积。机器可读验收为 `results/features/acceptance.json`。

复核入口：`python -B -c "import sqlite3; c=sqlite3.connect('file:results/features/scene_features.sqlite3?mode=ro',uri=True); print(c.execute('select split,count(*) from features group by split').fetchall())"`。读取模型输入示例：`SELECT feature_json FROM features WHERE split='TRAIN'`；仅依靠 SQL 条件选择，不能把整个数据库行交给模型。
