# 全量真实图像 LoRA 的训练和验收

每臂读取同一份已签 TRAIN 菜单，逐个通过原始目录的 offset 恢复当前前视图和四帧状态。四臂只排列每个真实场景一次，标签与教师动作位置按已签菜单提供。两种损失沿用原单轨动作头和权重，调整 VLM 与动作头控制通过相同 adapter 路径执行。两臂只在 LoRA 学习率上有差异。每次加载前验证原 actor、公开权重、菜单、目录、实现及运行时。 [登记合同](online-levels-scaling.md) · [训练入口](../src/online_levels_train.py)

## 有效曝光与恢复

正式每批 16 卡各两张，2,681 个满批和 21 张尾批。尾批十卡各两张、一卡一张、五卡零张。每张空卡再用同批第一张合法图像走一次相同前向，以零权重进入梯度同步。这五次物理前向单独计数。每个 rank 用 `world × local_valid / global_valid` 乘本地均值，DDP 自动平均后得到全局实际图像均值。所有卡完成同一梯度裁剪和 AdamW 更新。

每 256 个已完成的更新原子保存模型、AdamW 和所有 rank RNG 状态，并校验 replica 字节 SHA。恢复从最近完整状态继续进入相同顺序的绝对步号和学习率。恢复可能重做中断前尚未封存的物理计算，最终记录只计已提交的有效曝光。第 100 步达到峰值，第 2,682 步使用峰值的 0.12。最后模型按现有 LoRA 的 `profile.json`、`epoch-0001/{weights,receipt}`、`complete.json` 发布，供 `lora_vlm_eval_model.bind_run` 绑定。rank 与 single 分别配对。s2/s3 必须绑定实际通过的 seed-1 全量 TUNE 门。

## 真实和合成工程门

DSW 四臂都在同样的目录行 0、28604、57209、85812 上完成两次更新。四臂起始 A 位级一致，B 均为零。两条动作头控制的 A/B 保持其原始字节，两条 joint 的 B 各有 212,992 个非零项，四个动作头都确有更新。各臂采样峰值 8.639 GiB。两个 rank 臂的图像吞吐为 1.28 和 1.32 张/秒/卡。两个 single 臂的小门为 1.32 和 0.80 张/秒/卡。16 卡正式耗时需按实际同步与存储测量。 [四臂真数据回执](../runtime/lora_vlm_online_levels_gate/paired-s1.json)

CPU 上用真实 16 进程 Gloo 分别核对 32 与 21 张的等秩、单层梯度，四个组合对直接全局梯度最大偏差 1.49×10⁻⁸，五个空 rank 的本地梯度为零。恢复夹具验证 AdamW、CPU RNG 和一次后续更新位级一致，篡改优化器后拒绝恢复。设备 RNG 在 CPU 夹具中替身验证接口。 [梯度和恢复回执](../records/online-levels-cpu-gate.json)

16 卡真实小门从完整原菜单按目录位置均匀固定 53 张，两个同损失臂分别只跑 32 加 21 两步。每个物理 rank 保存两步实际读取的 token、原图路径、目录行、菜单摘要和 dummy 权重。验收同步绑定节点 ID、16 个不同 PPU UUID/总线、每步 replica SHA、计时和峰值显存，并记录同损失第一步头在两进程的差异。结果使用独立工程根。CPU 已核对真实 53 个原目录身份和两步路由。 [固定 53 场](../runtime/lora_vlm_online_levels_16gate/selection.json) · [签名清单](../records/online-levels-engineering.sha256)

## 命令

建议 16 PPU、80–96 vCPU、256 GiB 主存。真实双臂小门预留 10–15 分钟，含两次冷载；正式每臂先预留两小时，根据 DLC 真实计时修正。正式四臂同用以下入口。

```bash
# 两个工程臂在同一个已接入节点顺序运行
python -B src/node.py run bash src/online_levels_16gate.sh both

# 通过真实16卡门后，各正式臂单独调度
python -B src/node.py run bash src/online_levels_run.sh full joint-rank 1
python -B src/node.py run bash src/online_levels_run.sh full head-rank 1
python -B src/node.py run bash src/online_levels_run.sh full joint-single 1
python -B src/node.py run bash src/online_levels_run.sh full head-single 1

# 权重封存后复核四臂相同初始化、标签曝光和头控制
python -B src/online_levels_train.py check-pairs --stage full --seed 1
```

同一冻结命令可续跑原正式臂，任务需使用相同目录、源码、训练环境与 16 卡。真实双臂门的通过文件为 `runtime/lora_vlm_online_levels_16gate/complete.json`。 [正式运行包装](../src/online_levels_run.sh) · [16 卡门包装](../src/online_levels_16gate.sh)
