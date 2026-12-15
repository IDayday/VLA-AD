# 原图 VLM LoRA 可选分支

该分支从已在 NAVSIM 训练的 1536 维连续动作头初始化。公开 ReCogDrive-2B 使用原有前视预处理、四帧因果自车提示和右 padding 2,800 token。末层 64×1536 BF16 池化槽、布尔 mask 和显式 24 维状态进入同一连续头。默认在 Qwen2 第 27 层的 q、v 线性投影加 rank 8、α=8 的 LoRA。也可通过配方选择最后两层及 o 投影。基础 Qwen2、视觉编码器和 InternVL 视觉映射保持冻结；仅低秩矩阵和新连续头有梯度。公开 IL 的动作投影或扩散权重与该分支无关。训练时每次从当前原始 RGB 前向，梯度经有效图像槽回到 LoRA。部署通过 `DrivingPolicy(checkpoint, device, scratch).from_case(case)` 从当前原图与历史一次生成一条八步轨迹。[模型与部署入口](../src/lora_vlm.py) · [原始表征口径](raw_vlm.md)

## 四图真实工程门

PPU-ZW810E 上用两个不同采集行程的场景对，共 4 张真实 TRAIN 图像。关闭 LoRA 时，64×1536 表征、mask 和自车状态与冻结 RawVLM 逐元素相同。零初始化启用 LoRA 时表征仍逐元素相同。第一次反向只有 LoRA 的 B 矩阵有非零梯度，后续 A/B 均为非零；创建的梯度严格限于 38,912 个 LoRA 参数与连续头。4 次更新后，四个场景的视觉槽 RMS 变化为 0.431–0.460。同帧翻转的视觉槽 RMS 为 0.820。关闭已更新适配器可精确恢复基线，新建模型、从 checkpoint 载入后表征和轨迹逐元素全等。工程门使用五更新接线权重、较大的工程学习率，验证链路及数值响应。[真实冒烟](../runtime/lora_vlm_gate/complete.json)

同一四图单卡正式入口完成一轮 within 目标训练，写出 2 个未参与训练的 TUNE 图像的单轨预测，TUNE GT 仅在预测结束后计算 ADE。该小样本功能门的学习数值不作驾驶成绩。单卡热步约 2.37 图/秒，峰值保留显存约 6.86 GiB。整个两步 CLI 轮次含初步开销，约 1.15 图/秒。[CLI 回执](../runtime/lora_vlm_cli_gate/epoch-0001/receipt.json)

## 4,096 场景 clean 训练入口

输入使用 2,048 个不同行程的固定 TRAIN 配对、每对共同 64 条真实原生双协议打分动作，以及独立的 TUNE 留出面板。窗口由同一随机排列截取，256、1,024 和 4,096 场景分别用 128、512、2,048 对。数据准备按源日志排序、单次打开每个已选日志，从本地可信原始数据抽出当前帧文件路径、因果历史和训练专家 GT。4096 个场景涉及 808 个不同原始 pkl，按文件长度加总约 9.12 GiB。准备完成后每次训练步只读 JPEG 和已冻结历史。各目标共用场景、动作、全局训练顺序和同一个前缀开发面板。训练使用的标签严格来自本任务 clean TRAIN，两版原生八步标签的来源、方向和动作 ID 都与现有冻结协议相同。[数据准备](../src/lora_vlm_data.py) · [clean 标签协议](clean_actor.md)

| 模式 | 目标 |
| --- | --- |
| `bc` | 已有原始专家 GT |
| `distill` | 固定比例的 BC 与逐场真实训练菜单教师 |
| `within` | 同一绝对监督，附加翻转富集的固定共享动作边的普通场内距离差 |
| `matched` | 同一绝对监督和同一动作边，使用原连续头跨场目标替换相应份额的场内项 |

每个更新由 16 个进程各读一个完整场景对，按全局排列分片，使用 DDP/NCCL 同步底层梯度。初始权重、公共 VLM SHA256、窗口数据、运行时和入口源文件都在 profile 冻结。各臂从相同配方生成相同 exposure SHA。每轮结束收集 16 个设备上适配器和头的参数哈希，任何差异都阻止发布。每轮原子保存接续权重、优化器、预测和损失。训练结束可用相同 profile 从最后完整一轮接续。DLC 16 卡首次验收需确认 NCCL 与实时 I/O，当前证据为 DSW 单卡。

```bash
# One CPU preparation per window. Run this 4,096-scene preparation on a CPU pool worker.
src/lora_vlm.sh prepare --output runtime/lora_vlm_data4096 --train-pairs 2048 --dev-scenes 32

# Edit the variable to the frozen trained raw-1536 actor chosen on NAVSIM development.
src/lora_vlm.sh freeze --data runtime/lora_vlm_data4096 --root runtime/lora_vlm_clean4096_matched \
  --actor "$FROZEN_HEAD" --recipe config/lora-vlm-window.json --mode matched --gpus 16
src/lora_vlm.sh launch --root runtime/lora_vlm_clean4096_matched
```

另外三个目标只需换模式和各自的输出根目录。默认使用 2 轮、每卡每步一对、单节点 16 PPU。profile 拒绝五更新接线权重进入 16 卡模式。冷加载分 4 个设备一组，限制同时读取底座及主机页缓存的压力。[运行入口](../src/lora_vlm.sh) · [固定配方](../config/lora-vlm-window.json)

| 每轮实际 TRAIN 图像 | 16 卡热步理想用时 | 按理想吞吐 65%–85% 的敏感性估计 |
| ---: | ---: | ---: |
| 256 | 6.7 秒 | 7.9–10.4 秒 |
| 1,024 | 27.0 秒 | 31.7–41.5 秒 |
| 4,096 | 1.8 分钟 | 2.1–2.8 分钟 |
| 85,813 | 37.7 分钟 | 44.3–58.0 分钟 |

估算以四图热步实测的 2.37 图/秒/卡为基数。表中效率假设尚未测量，冷启动、源日志准备、标签重算、DEV 预测、读图长尾和节点排队分别计时。4,096 场景配方共两轮。真实 16 卡作业需要记录含 I/O 的每轮时钟、峰值显存和参数同步证明。

## 全量 85,813 场景的扩展

全量源身份为固定 NAVSIM TRAIN 的 85,813 个 token，按原始 pkl 排序后只读每个训练日志一次。现有清单包含 1,008 个日志、130 个会话，源 pkl 合计 10.19 GiB。全量目录入口能写入带 byte offset 的 token→原图文件路径/因果历史，另外保存 TRAIN 专家 GT 和 24 维状态。原始 RGB 仍在每步读取。保留构造 prompt 的原始历史字段，避免从四舍五入的状态反推文本。四行 CPU 工程门验证了随机读取记录可精确恢复状态，且两版公开稠密标签都可用原动作 ID 实读 TRAIN。[目录入口](../src/lora_vlm_catalog.py) · [目录与标签抽查](../runtime/lora_vlm_catalog_gate/complete.json) · [稠密标签证据](../records/score-external-alignment.json)

```bash
python -B src/lora_vlm_catalog.py --plan-only
# Once on a CPU pool worker for the expanded experiment:
python -B src/lora_vlm_catalog.py --root runtime/lora_vlm_catalog_train
```

训练菜单有两条独立证据路径。

- **本任务原生双协议。** 用完整 TRAIN 的专家轨迹拟合 TRAIN-only 动作库。按速度、命令、短历史运动匹配不同日志和 session，固定共享 64 动作。对每个 TRAIN token 逐轨跑两版官方八步评分，保留候选参考时域和完整标签。64 个动作乘 85,813 场景约为 549.2 万条/协议，标签计算独立列账。当前 clean 标签覆盖固定 4,096 场，不能外推为其余场景的分数。
- **公开稠密监督。** `results/drivesuprim-pack` 与 `results/dawam-v1-pack/TRAIN.npy` 已同索引覆盖完整 TRAIN。仅打开 TRAIN 分区及相应行，按 token 和相同的发布整数动作 ID 读取。配对菜单由 TRAIN 动作几何与因果状态先定，再顺序扫描原标签块，仅物化成对所需的 64 列。同一个动作 ID 在两种发布资产中有相同原始 40×10 Hz 轨迹；部署监督取 `[:,4::5]` 的 8 点。保留来源协议，DriveSuprim 的原生稠密标签不能当作八点重采样后重新执行的本任务 clean 标签。切分与属性核对见正本。[公开索引和协议](scoring.md)

每轮完整覆盖需要把 85,813 场显式调度为 42,906 对及 1 个单场尾项。先做跨日志、跨 session 的无放回匹配，同等状态邻域不足的配对共同降级到绝对监督并单独报告。尾更新是 10 个完整对加 1 个单场，共 21 个有效图像。所有 rank 一起参与反向，单场只用绝对监督，空闲 rank 贡献零梯度；按全局有效图像数归一化，曝光去重后断言恰好为 85,813。该尾批支持及全量成对标签生成仍需接入，现有 4,096 入口继续要求固定窗口可整除全局批量。这一扩展计划无正式运行。

如果原图训练开销高，可精确缓存进入第一个可训练块前的 BF16 残差张量、序列位置和 mask，再从该块回传。必须验证 off/zero 和部署回读、以及固定前缀重放的一致性。只读已经池化的最终 64 槽，仅能训练头，无法更新 VLM 的 q/v/o。
