# LoRA 最终权重的原图 TUNE 评测

该入口按 17,475 个固定 NAVSIM TUNE token 重新跑完整原图模型。策略读取当前 `CAM_F0` 和已观测四帧状态。每个样本从同一发布 VLM 进行右 padding 的 2,800 token 前向，实时产生 64×1536 BF16 池化槽，经最终连续头直接生成 `[8,3]` 自车后轴轨迹。评测只读取观测。正学习率的 LoRA 和零学习率头对照都执行自己的完整最终权重。可额外登记冻结的强连续头，重新用原图和未适配的 RawVLM 前向。[入口](../src/lora_vlm_eval.py) · [在线模型](../src/lora_vlm_eval_model.py)

训练身份来自 `complete.json` 和其中绑定的最后一轮权重、最后一轮回执。对照核对每轮实际的 16 rank 参数一致证明、初始动作头、平行训练配方、曝光 SHA、每轮图像与更新数。两臂配方只允许 LoRA 学习率不同。另在实际 checkpoint 检查 LoRA B 矩阵是否全零，核对零学习率臂确实保留冻结视觉表征。推理过程中按 token 记录实际 BF16 图像像素张量、完整 prompt token、attention mask、RoPE 位置和 24 维辅助状态的共同 SHA256。两个臂独立写回结果，配对门需要全部观察摘要逐项一致。

## 完整 TUNE 与 CPU 官方评测

以下命令在任务目录执行。17,475 个 token 已与官方 TUNE 评分清单全量核对，两个正式训练臂及可选强头已写入共用 profile。16 卡运行时才读取原图。两个 launch 可顺序共用同一节点，也可分别由各自 16 卡节点运行。强基线的 launch 仅在登记该臂时运行。每臂、每 rank、每分块均有独立签名或回执；失败可从已提交块接续。默认使用每卡一个完整模型进程，两个进程的可选配置需独立 profile 和实测。

```bash
ROOT=runtime/lora_vlm_eval_full_tune
if [[ ! -f "$ROOT/profile.json" ]]; then
  src/lora_vlm_eval.sh prepare --root "$ROOT" --split TUNE --gpus 16 \
    --arm adapted=runtime/lora_vlm_clean_adapter \
    --arm head=runtime/lora_vlm_clean_head \
    --baseline initial=runs/raw-mechanism-v1/reversal-s1/weights.pt
fi

src/lora_vlm_eval.sh launch --root "$ROOT" --arm adapted
src/lora_vlm_eval.sh launch --root "$ROOT" --arm head
src/lora_vlm_eval.sh launch --root "$ROOT" --arm initial
src/lora_vlm_eval.sh compare --root "$ROOT"

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B src/lora_vlm_eval_score.py \
  --root "$ROOT" --protocol v1 --workers 24
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B src/lora_vlm_eval_score.py \
  --root "$ROOT" --protocol v2 --workers 24
```

只评测两训练臂时，可跳过 `initial` 的 launch，并在 compare 加 `--arm adapted --arm head`。每臂发布 `TUNE-plans.json` 和 `complete.json`，结构与现有 multi-policy scorer 相容。CPU 入口先核对配对证据和预测 SHA，再把同一组模型同时交给原生评测，以同一场景 cache 评估全部臂。两种评分各读同一份预测，用独立路径，可在 CPU 节点并行。正式完成后，v1 输出完整 PDMS，v2 在全量回放中聚合 ePDMS。需要另行冻结 TEST 或 NavHard 时，使用独立根目录、显式 `--split TEST|NAVHARD --allow-frozen-test`。NavHard 观测入口保留完整两阶段组并单独用 `--protocol navhard`。[评分接口](../src/lora_vlm_eval_score.py)

初步单卡工程门的已适配模型热步 2.61 图/秒，峰值保留显存 5.52 GiB。按 16×2.61 理想吞吐，完整 TUNE 每臂约 7.0 分钟。如只实现理想吞吐的 65%–85%，约 8.2–10.7 分钟/臂。估计使用四个真实场景，热步不含加载整个原始日志 pkl、节点冷加载、调度长尾与 CPU 评分，正式复核应读实际分片计时。

## 工程验收

最终第 2 轮的零学习率臂与独立未适配 RawVLM 加同一头的参考，在四个来自不同原始日志的固定 TUNE 场景上，BF16 池化槽和完整 FP32 单轨均逐字节全等，最大 XY / yaw 差为 0 m / 0 rad。同一组观测上，已更新 LoRA 与同一已训练头采用冻结 RawVLM 的参考相比，四场视觉槽 RMS 为 0.02099–0.02283，四条轨迹都有变化，最大单轨 waypoint 平面差 `0.02013 m` 和航向差 `0.002387 rad`。每场输入像素、提示和状态 SHA 均相同。零学习率臂与更新臂热步均约 2.61 图/秒/卡。各模型逐次完整加载并单独运行。[零学习率核对](../runtime/lora_vlm_eval_head_gate/complete.json) · [已更新 LoRA 核对](../runtime/lora_vlm_eval_adapter_gate/complete.json)

四场另经两分片写出与合并，更新臂轨迹文件和完整模型独立工程门的 SHA 相同。两版多策略原生 CPU scorer 各复核两个单例场景，最大分项误差均为 0。工程面板用于接口和数值对照。正式 TUNE 已冻结为 137 块，完整 16 卡启动和正式成绩等待决定。[验收回执](../records/lora_vlm_eval_acceptance.json) · [正式冻结 profile](../runtime/lora_vlm_eval_full_tune/profile.json) · [源码 SHA](../records/lora_vlm_eval_source.sha256)
