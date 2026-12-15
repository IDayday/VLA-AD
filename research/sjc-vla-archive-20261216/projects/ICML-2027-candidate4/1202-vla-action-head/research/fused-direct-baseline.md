# 原始 VLM 指令槽的单轨融合基线

连续动作头保留原 52 个图像槽和 24 维显式状态，增加一个交叉注意力残差，让八个轨迹时间查询额外读取同一次 VLM 前向的 12 个池化指令槽。残差乘可学习的 `tanh(gate)`，初始 gate 严格为 0。旧权重严格载入，其余参数只属于新增分支。推理一次从同一观测输出八个自车位姿 `[x前, y左, yaw]`，全程只下发一条连续轨迹。用户可在配方里设置 `init: null` 从头训练同一个架构。[融合模型和 from_features](../src/fused_direct.py)

| 对照 | 残差分支的输入 |
| --- | --- |
| `language` | 原顺序的 12 个合法非图像槽 |
| `image_only` | 只用前 52 个图像槽，把有效位置池化到 12 个组，同样训练投影和交叉注意力 |
| `masked` | 屏蔽全部 12 个槽，维持旧的 52 槽功能路径和相同模块参数数 |
| `shuffled` | 对同一场景的非图像槽按内容做可复现重排，再添加位置编码，跨样本读取始终关闭 |

四臂参数数相同。主动图像对照可以检查新增可训练容量本身带来的收益，屏蔽对照验证功能退化行为。乱序对照仍保留原语言内容和槽内上下文，它检验显式槽位顺序的作用。四臂的推理接口只用同一场景的缓存观测、掩码和合法状态。

## 指令槽的输入审计

公开 InternVL 使用固定 system 模板，拼接当前前视图像标记、最近四个已观测位姿、导航命令和输出格式要求。模板用 `append_message(assistant, None)` 构造空助手轮，以 assistant 角色标记结束。固定系统文字提到四秒预测、控制器和通用评分目标；真实未来位姿、仿真结果和生成答案都没有进入 prompt。冻结原始 VLM 一次调用 decoder 读取最后层状态，没有自回归生成。非图像池化把有效序列的非视觉位置按序分段，保留最后一个有效 token，因此包含指令、角色标记，以及能因果读取前置图像的文本隐藏状态。[原始 decoder 和池化](../src/raw_vlm.py) · [提示和标签各自入口](../src/features_online.py)

DSW 在两张真正 TRAIN 原图上解码实际 token，确认结尾为 `<|im_start|>assistant\n`。分别注入改变的 `gt`、`future_trajectory` 和假助手答案后，像素、输入 token、mask、位置和显式状态逐元素不变。训练专家轨迹独立存储并只用于训练监督。[真实输入和梯度回执](../runtime/fused_direct_dsw_final_gate/complete.json)

## 同预算配方和部署

训练入口复用 `Corpus.sample`、原始连续训练的普通逐场偏好损失和 `level_train.step`，训练标签、动作 ID 顺序、学习率日程、更新次数及剪裁口径都沿用对应配置。原始目标的正式配方使用每端事实自车状态，避免把配对平均状态与保留原自车文字的输入混合。含配对平均状态的旧原始目标仍由 DSW 冒烟覆盖，作为重用编码在不同辅助状态下的工程检验。候选只参与训练监督，部署无需备选动作或历史规划。每个公式和种子的四臂签发第一批完整监督摘要及全程采样场景行号和动作 ID 摘要。网格验收要求四臂完全相同。[训练入口](../src/fused_direct_train.py) · [网格](../src/fused_direct_grid.py)

正式配置为两个目标 × 两个训练种子 × 四种融合方式，共 16 个试验，每卡一个独立试验。每试验 4,200 更新，每步 40 对，共 336,000 个训练场景曝光。使用已冻结的完整 85,813 TRAIN 和 17,475 TUNE 右 padding raw1536 缓存。默认从相同的已训练宽 192、深 2 的 52 槽连续头 warm start。TUNE 只导出每 token 一条预测，供已用的多策略 CPU 评分器读取。[正式配置](../config/fused-direct-grid16.json)

```bash
# DSW first uses the bounded real-data recipe.
src/fused_direct.sh gate --recipe config/fused-direct-smoke.json \
  --out runtime/fused_direct_dsw_final_gate
src/fused_direct.sh grid --grid config/fused-direct-smoke.json \
  --out runtime/fused_direct_grid_gate --devices 1

# On an allocated 16-card node.
src/fused_direct.sh grid --grid config/fused-direct-grid16.json \
  --out runtime/fused_direct_grid16 --devices 16
```

单独训练可使用 `src/fused_direct.sh train --recipe ... --trial ... --out ...`。部署用 `from fused_direct import DrivingPolicy`，构造 `DrivingPolicy(checkpoint, device)` 后调用 `from_features(z, mask, aux)`。脚本使用新 checkpoint 架构标记，原连续 actor 权重和运行入口保持独立。

## 实际验收

DSW 在正式 192 宽旧权重与真实 TRAIN 特征上核对了四个融合臂。每个臂含 1,729,347 个参数，零 gate 时轨迹与旧头逐字节相同。语言、图像容量和乱序臂首步 gate 获得梯度，第二步交叉注意力有非零梯度。屏蔽臂保持零。对当前样本语言槽取反，更新后的语言和乱序臂输出发生变化，纯图像和屏蔽臂轨迹逐字节相同。保存并重新部署后四臂单轨逐字节相同。CPU 另外通过了事实状态原始损失的梯度检查及同种子从头初始化。完整 TRAIN 和 TUNE 的 mask 共 103,288 行，12 个非图像槽都有效。

两类目标、共八个真实 DSW 短训练已完成。每试验五次更新，各 40 次场景曝光，首完整监督与整个采样顺序摘要一致。正式 16 卡配置已静态复核，尚未提交。该工程验收未衡量正式开发集驾驶分数。[总回执](../records/fused_direct_acceptance.json) · [DSW 配对曝光](../runtime/fused_direct_grid_gate/matched-exposure.json) · [正式入口 SHA256](../records/fused_direct_source.sha256)
