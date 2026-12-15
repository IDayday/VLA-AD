# 两个独立 Qwen 学生家族的正式冻结与评测

原生十二图学生和额外教师前视学生使用两个独立输出根。每个家族先发布完整的、不可覆盖的 freeze，再生成 TEST 与 NAVHARD 预测。选择、评分和统计都在各自家族内进行。

| 家族 | 头数与正式总步数 | 代表规则 | 主比较 |
| --- | --- | --- | --- |
| 原生十二图 | 四目标×两种子，末步 26,000 | 各目标独立按完整 TUNE ePDMS、PDMS 降序及种子升序 | 预定 rank 为主，single、return、distill 都保留 |
| 额外教师前视 | 静态/v1 教师×三目标×三种子，末步 26,000 | 每臂固定种子 270781，未使用 TUNE | `v1-rank-s1` 对 `v1-single-s1`、`static-rank-s1`，其余同预算基线也全部评分 |

原生方面，校验 17,475 条 TUNE 双协议评分、训练原预测 SHA、逐场原生分与官方汇总一致性，最后将八头都放入冻结目录。额外教师方面，只接受由真实 TRAIN512 资格门解锁的 v1 正式训练、原前视 Qwen 权重身份、完整 TRAIN teacher 轨迹散列和十八个末步 SHA。额外分支无需运行 DrivoR 教师作 TEST 推理，也不开启 TUNE 数据入口。每份 freeze 记录末步策略类别、checkpoint 原始及复制身份、资源来源、配方、表示和共同场景/动作曝光哈希。 [执行入口](../src/qwen_isolated_final.py)

## 依赖和 DLC 命令

从任务包执行。以下为用户调度的命令，当前未提交。

| 阶段 | 原生十二图家族 | 额外教师家族 |
| --- | --- | --- |
| CPU freeze | `c4-1202-qwen-native-tune` | `c4-1202-extra-students` |
| GPU 单计划推理 | 本家族 freeze + `c4-1202-qwen-native-test-corpus` | 本家族 freeze + `c4-1202-qwen-corpus` |
| CPU 正式评分 | 本家族对应 TEST 或 NAVHARD 推理回执 | 本家族对应 TEST 或 NAVHARD 推理回执 |
| CPU 成对汇总 | 本家族三份独立官方评分回执 | 本家族三份独立官方评分回执 |

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/usr/local/bin/python
family=native  # 改成 extra 单独调度另一家

"$PY" -B src/qwen_isolated_final.py freeze --family "$family"

"$PY" -B src/qwen_isolated_final.py infer --family "$family" --split TEST --devices 16
"$PY" -B src/qwen_isolated_final.py infer --family "$family" --split NAVHARD --devices 16

"$PY" -B src/qwen_isolated_final.py score --family "$family" --protocol v1 --workers 32
"$PY" -B src/qwen_isolated_final.py score --family "$family" --protocol v2 --workers 32
"$PY" -B src/qwen_isolated_final.py score --family "$family" --protocol navhard --workers 32

"$PY" -B src/qwen_isolated_final_report.py --family "$family"
```

三个 scorer 命令必须作为不同的 Python 进程运行。额外学生训练目录若有不同命名，可在该 CPU freeze 加 `--training` 和 `--training-binding` 指向实际正式产物，默认是 `runtime/extra_teacher_full_students` 和 `runtime/extra_teacher_full_inputs/input-binding.json`。产物根分别是 `runtime/qwen_native_final_v1` 与 `runtime/extra_teacher_final_v1`。每个阶段以独立目录原子发布，最终报告分别在各自 `report/complete.json`，逐单位配对向量在三份 NPZ 中。

## 协议与工程健康

每家族的 TEST 只使用其观察语料和 12,146 个完整 token，NavHard 验证 5,912 条、225 个完整两阶段组。原生观察语料要求 48 个真视觉槽、四个零且被 mask 的槽和 12 个保留文本槽。额外教师只用冻结前视观察语料。两者都校验上游表示配方、文件 SHA、设备数、无 GT 的观察目录与精确 token。共享的官方索引仅解码当前 TEST 或 NAVHARD 子表，送给原 scorer 的副本只含该子表。正式评分保持 `score_policies` 的单例验证与原生评测聚合，采用 `qwen_final_score` 的 17 字符无损 writer，逐模型校验输入轨迹、权重及回执。

报告保存所有方法的所有种子与固定代表分数。对主臂与每个基线分别报告代表对比、每个相同训练种子的配对和配对种子平均，并按源录制重抽估计区间。NavHard 另保留阶段分值与资格分母，并按完整官方两阶段组重抽。固定训练种子与评测单位是不同的变化来源。 [成对统计入口](../src/qwen_isolated_final_report.py)

CPU 小门对两家族分别用一个真实 TRAIN 工程观察验证单轨形状，以一个 17 字符候选检查同一无损 writer。独立复核还验证官方 225 组身份、两种代表规则及成对统计输出结构。这些健康检查未执行任何测试评分。正式输入未齐时，冻结及后续入口保持阻塞。
