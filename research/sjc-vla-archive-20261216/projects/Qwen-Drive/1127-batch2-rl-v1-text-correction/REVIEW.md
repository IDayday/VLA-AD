# 场景复核与校正

从任务包目录执行。每个复核者读取自己的 `work/assignments/N.json`，只为这 29 个 token 写结果。每个 token 的复核资料位于 `work/evidence/<token>/`：

- 用图像工具查看 `camera-0.jpg` 到 `camera-3.jpg`，分别为从早到晚四个时刻，每个时刻从左到右显示左、前、右相机。需要放大时，`scene.json` 的 `input.camera_paths` 给出原图。
- `scene.json` 含主种子完整 `assistant_text`、处理后自车历史（x 前，y 左，米）、速度、加速度、实际导航和所有轨迹，`trajectory.png` 对照提交参考和实际跟踪。蓝线是评分器插值后的提交参考，红线是实际用于正式评分的模拟器跟踪轨迹，按 0.5 s 标点。
- `submitted_reference_metrics` 只用于定位跟踪问题，是用同一评分缓存直接评价未经过跟踪器的参考状态，对照 `metrics` 与两种事件时间。只有确定提交轨迹合理，同时跟踪造成零分事件，才判 C。参考诊断不能单独证明提交正确。注意区分原文中可验证的主张、导航命令与推理置信度、动作头提交和跟踪器轨迹。
- 每个场景写 `work/reviews/N/<token>.json`。包含 `token`、`label`（A1/A2/B/C/D）、`evidence`（简短具体说明图像时刻及可见物、原意图、导航或轨迹证据、首个事件时间）、`attempts`（按顺序记录提交过的编号和结果）、`selected_attempt`（通过的编号或 null）。未通过时可写 `outcome` 为部分改善、无效、恶化或待排查。使用原始基线确定归因，候选动作结果可补充因果证据。
- A1/A2 写完整校正 assistant 到 `work/reviews/N/<token>-1.txt`，保留原换行和特殊标志。只用可见信息做最小改动。避免让编辑器额外添加末尾换行。调用下列命令，队列会立即启动动作头，按主种子结果自动触发另外两个种子的配对。队列提供可复查的推理 token、噪声摘要、轨迹、各分项、轨迹图和验收结论。

```bash
python -B code/pipeline.py submit <token> 1 work/reviews/N/<token>-1.txt
python -B code/pipeline.py wait <token> 1 --timeout 50
```

- `wait` 返回 PENDING 时继续审阅其他场景，然后回看。每次结果位于 `work/requests/<token>/<attempt>/`。状态 `accepted` 即配对有效。部分改善、无效或恶化时，根据动作结果与可见证据更新，最多九个不同版本，校正冒烟也占用版本额度。若服务返回 `error`，将错误告诉主智能体并继续其他场景。
- B/C/D 保存证据和空尝试列表。每个 A 类保存校正及动作验收结果。保持记录及时落盘，完成全部 token 后向主智能体回报计数及未决事项。工作仅限分类、文本校正和动作验收。

## 二次复核交接

冻结初审后，`work/audit/initial.json` 保留原始分类与证据。原审记录保留在原目录，修订用单独 JSON 作为最终判定，字段沿用逐场景初审格式。

- 抽检者读取 `work/audit/sample.json`。每个 token 检查四时刻三相机、导航、自车历史、原文、提交与模拟轨迹。对于 A 类一并检查校正文是否有证据、是否保持原意及其动作回执。逐条写到 `work/audit/spot/<token>.json`，含 `token`、`verdict`（agree、change 或 uncertain）、`proposed_label`、`evidence`，指出应该保留或复查的校正。抽检者保留意见，后续按实际证据处理分歧。
- 疑难复核者读取 `work/audit/d-cases.json`，以相同输入深入复核 D 类场景。额外查阅评测状态或地图时区分评测取证和校正文可用信息。继续判 D 时明确疑难点和缺证，改判 A1/A2 时完成相应动作验收。逐条写到 `work/adjudication/d/<token>.json`。
