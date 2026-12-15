# 原生十二图 SFT 直接规划交付

历史正式预测可核对 12,146 个 TEST 键、5,912 个 NavHard 键与共同的 367 个查询。其 SDK20 及前一版本的运行绑定均为 `reasoning_planning`，逐场记录有原生 50×3 和 `[4:40:5]` 得到的 8×3。两版都无与本合同相同的可复用正式 direct 预测。历史模式与权重的结果保持原身份。 [历史只读核对](qwen-expert-historical-audit.json) · [已锁合同](../research/qwen-native-expert-baseline.md)

DSW 验证六个不同 TRAIN 日志。每场十二图时序、文本 token、视觉张量和历史状态与学生原生 processor 逐位一致。发行 `generate_trajectory` 与可分离预处理的发行 `plan_from_inputs` 对完整50×3逐位一致。固定种子 20261122、一次采样、10 步、BF16/SDPA。专家权重 SHA-256 `dcf5989ed292799e77f539b21e5d8b701566676c1c5d13038135e97f96e2d7b4`，共享VLM SHA-256 `b9de4bf448f57485fdaa45c60b1eea8e41a4b6ae82ec0cee8855a1e0301caccc`。暖态端到端 P50/P90 2.34/2.52 秒，约0.422场/卡秒，峰值 allocated/reserved 为 12.78/14.02 GiB，初始化约36秒。小门不使用任何正式分数。 [DSW 回执](qwen-expert-dsw-train.json)

## DLC 命令与配对

输入根 `runtime/qwen_expert_native_v1` 已准备，绑定 17,691 个唯一查询和 18,058 个协议键。两协议的 367 个重用查询已按完整原场、日志、帧、历史及相机加载定义核对。16卡每卡一进程，任务内以64查询为一块动态领取，已通过 SHA 的块在同一根续跑时直接使用。按小样本吞吐与70–90%多卡效率估计推理约0.81–1.04小时，另计任务启动、共享盘竞争及原生计分。推理建议16 PPU、48–64 vCPU、192 GiB主机内存。计分为独立CPU任务，每个协议默认32 workers。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/usr/local/bin/python

"$PY" -B src/qwen_expert_pack.py launch
"$PY" -B src/qwen_expert_pack.py merge

"$PY" -B src/qwen_expert_score.py score --protocol v1 --workers 32
"$PY" -B src/qwen_expert_score.py score --protocol v2 --workers 32
"$PY" -B src/qwen_expert_score.py score --protocol navhard --workers 32

"$PY" -B src/qwen_expert_score.py pair
```

推理前如需在一个新根重建输入，执行 `qwen_expert_pack.py prepare --root <新根>`，各命令共享同根。正式评分继承本项目原生单例验证，NavHard 保留全部 225 个组和 5,462 个 17 字符键。配对阶段依赖前述三个专家分及 `runtime/qwen_native_final_v1` 的冻结、推理和三份原生成绩。配对在出表之前要求两端所有 18,058 个协议场景的 prompt ID 字节 SHA 与十二个实际视觉 grid 一致。输出八头全部种子、每目标原冻结代表、与单个固定专家种子的学生减专家差值，以及按源录制和完整 NavHard 两阶段组的配对区间。仅专家分支重新执行官方评分，学生已有同协议分可复用。

正式资源未提交。配对结论针对同一观测来源上的已发行 SFT 专家与既有静态监督学生，形态差异见合同。 [推理入口](../src/qwen_expert_pack.py) · [计分与配对](../src/qwen_expert_score.py)
