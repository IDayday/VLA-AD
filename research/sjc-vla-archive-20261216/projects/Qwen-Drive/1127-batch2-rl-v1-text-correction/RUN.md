# 第 2 批运行与复核

从任务包目录运行。推理复用第 1 批记录的输入、原 token 和动作噪声校验方式，CPU 评分依附同一冻结的 NAVSIM v1.1 设施。

```bash
python -B code/prepare.py
export QWEN_DRIVE_RUN_CACHE="$PWD/work/runtime"
../1125-qwen_drive_integration/code/run_model.sh code/evidence.py
CUDA_VISIBLE_DEVICES=0 ../1125-qwen_drive_integration/code/run_model.sh code/pipeline.py serve
```

由 [REVIEW](REVIEW.md) 的命令提交及查询校正。每个 `work/requests/<token>/<attempt>/` 保存请求、各已运行种子的推理和评分回执及最终判定。单一调度进程按可用槽位分发推理与评分，工作进程处理具体请求，回执原子落盘。重启时扫描已知请求和各阶段回执，恢复待运行阶段。服务停止时先按实际进程身份确认 PID，由主进程结束本批工作进程。

```bash
python -B code/status.py
python -B code/freeze_review.py
python -B code/publish.py
```

[候选清单](work/population.json) · [真实原文重放](work/initial-parity.json) · [校正后自动补种子冒烟](work/requests/06134a04fac25952/smoke-gate/decision.json)

正式验收后，`work/accepted-pairs.json` 按 token 保存原预测位置、校正 token 所在推理回执及同种子评分路径。后续表征重放按这些引用重建相同输入，再确定 assistant 末端位置。
