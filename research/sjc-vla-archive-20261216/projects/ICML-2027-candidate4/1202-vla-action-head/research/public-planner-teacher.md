# 公开 DrivoR 教师资格和 TRAIN 轨迹导出

**当前项目的完整 17,475 场 TUNE 无法作为这两份公开教师的独立开发集。** 项目和作者的 103,288 场属于同一套 NAVSIM 场景，但按录制的划分不同。项目 TUNE 有 13,034 场来自作者训练录制。其余 4,441 场来自作者验证录制，v2 发布快照的保存依据还明确使用了这部分录制所属的作者验证集。能够独立验收的是从项目 TRAIN 原生输入导出教师轨迹的工程链路。[逐 token 和逐录制交叉表证据](../records/public-planner-teacher-split-crosswalk-v2.json) · [作者源码版本](https://github.com/valeoai/DrivoR/tree/f02665403df799c1b4ddd8b0d34e073f0555c13a)

## 权重身份

| 权重 | 字节 | SHA-256 | 训练来源 |
| --- | ---: | --- | --- |
| 本地两份 `drivor_Nav1_25epochs.pth` | 305,523,131 | `e1a678f201e4f1ab93d117caad42782cd7ead293bdced2b5f80212bc92426ae3` | 作者默认 v1。第 25 个 epoch 结束时共有 40,325 步，每轮 1,613 个 batch。作者全量训练入口包含 train 和 val。按公开配方全局 batch 64 及步数支持归为约 103k Trainval 版本。 |
| 作者 v1 `drivor_Nav1_train_only_85k_25epochs.ckpt` | 305,525,829 | `0c4d66b0022826972571ab5c7519c6b1b6f49d3257accd7f66bb119d14b3f89d` | 作者发布明确标注 train only 85k。实际保存的 Lightning epoch 是 23（零起点）、31,896 步，每轮 1,329 batch。作者训练记录的实验名也标有 `85k`。 |
| 作者 v2 `drivor_Nav2_10epochs.pth` | 305,522,875 | `6d909158ce4dbb3baf80775c9925b271868915ee9dcec6946c0dd9e57ebddc66` | 作者将此权重与 10 epoch 的 NAVSIM-v2 配方对应。训练代码将 `navtrain` 和 `train_logs` 相交。实际保存的 Lightning epoch 是 9、13,290 步，每轮 1,329 batch。 |

两份新增文件通过指定师兄线路下载，总计 **611,048,704 字节**，大小和 SHA 均与 GitHub 资产一致。作者发布没有随权重另附实际逐 token 梯度日志。训练来源的核对依赖发布身份、作者配方和权重自带的步数与回调记录。现有团队 104 块、103,288 场提案导出的 Hydra 快照指向默认 v1 文件名，且没有 85k 权重散列证明。该导出不能用于这次严格对照。[权重验收和源配置记录](../records/public-planner-teacher-audit.json) · [作者发布资产](https://github.com/valeoai/DrivoR/releases/expanded_assets/model_weights) · [作者训练与推理配方](https://github.com/valeoai/DrivoR/blob/f02665403df799c1b4ddd8b0d34e073f0555c13a/README.md)

## 逐 token 和录制归属

按作者 `navtrain.yaml` 的 103,288 个 token、1,192 个日志，与代码使用的 `train_logs`、`val_logs` 相交。双方 token 总集合完全相等，录制键和原始日志文件名逐项匹配。作者梯度集合共 85,109 场、101 个录制，作者验证集合共 18,179 场、61 个录制，录制零重叠。

| 项目集合 | 作者 train 场景／日志／录制 | 作者 val 场景／日志／录制 |
| --- | ---: | ---: |
| TRAIN | 72,075／845／85 | 13,738／163／45 |
| TUNE | 13,034／133／16 | 4,441／51／16 |

4,441 场所在的 16 个录制与作者梯度集零交集，不过两份发布文件都保留了以 `val/score_epoch` 最大值管理最佳模型的回调状态。v2 的发布 epoch/step 对应 `best-epoch=9-step=13290.ckpt`。v1 的发布 epoch/step 对应普通周期保存 `epoch=23-step=31896.ckpt`，其历史最佳回调记录 `best-epoch=21-step=29238.ckpt`。v1 无公开发布选择记录，无法证实发布时未参考验证集。因此 4,441 场只能记为独立于公开模型梯度，不能作为未被现有教师接触的验证集。严格比较可使用在项目 TRAIN 重新训练的教师，或另预注册与公开教师的梯度和验证录制均无交集的开发数据并重新对齐被比较的各臂。本次只读项目 TUNE 的三个身份数组。[逐 token 归属 NPZ](../runtime/public_planner_teacher/author-project-token-crosswalk.npz) · [录制和回调证据](../records/public-planner-teacher-split-crosswalk-v2.json)

## 原生轨迹工程门

用作者正式 DrivoR 源码提交 `f02665403df799c1b4ddd8b0d34e073f0555c13a`。来自项目 TRAIN 的 6 场在冻结清单各处等距抽取，分别接入两版权重。每场读取当前帧前、后、左、右四个原生图像，及当前和此前 3 帧的自车状态和导航指令。模型按作者设置使用当前状态，官方特征构造仍保留输入历史格式。模型的 64 条内部轨迹由作者原生得分选最高项。v1/v2 分数组合权重为 `(1,1,0,5,5,2)` 和 `(10,13,6,14,15,2)`，依次用于 NC、DAC、DDC、TTC、EP、comfort。导出面向学生的字段只有 token、全局索引和原生 top-1 轨迹。教师有四视角，前视学生的蒸馏对照须归因于这一不同信息条件。

在 DSW PPU-ZW810E 上，严格加载 467 个权重键。作者 `AgentLightningModule.predict_step`、任务 wrapper 和生产导出入口在每版 6 条 `8×3` 轨迹上逐坐标最大差均为 0。轨迹为当前自车局部坐标，横纵向单位为米、航向用弧度，从当前后 0.5 s 至 4 s。选轨使用模型自身预测分，等分取第一个索引。检查未使用未来帧、真分、地图指标缓存或 GT，未训练师生模型或读取 TEST／外域评分。技术回执保存原始相机 SHA、历史帧 token、版本、选中索引和原轨迹，可独立复核。[真实原生对照](../records/public-planner-teacher-dsw-v2.json) · [v1 生产路径](../records/public-planner-teacher-export-v1.json) · [v2 生产路径](../records/public-planner-teacher-export-v2.json)

## 可复用的 TRAIN-only 全量导出

本轮未提交。默认验证用 `smoke` 或 `smoke-check`。批量入口需要显式 `--full-train`，持久化每个原清单块；无权跨过 TRAIN、开发选择或测试。每个 shard 核验原 token、原索引、输入清单 SHA、原生 checkpoint 和文件散列，输出 FP32 `plan[N,8,3]`。最终汇总须收齐 85,813 条严格无重无漏的轨迹。每个产物保留 `project_tune_independence=false` 及审计 SHA，便于另一项预注册研究复用同样的轨迹导出。因此当前比较不应消费这些产物作为合格独立教师。

在任务包目录，按 DLC 实际设备映射给 16 张卡各一个 rank。以下是单节点演示，两个老师分别执行，已有完整分片可原地继续。不给既有冻结任务添加依赖。

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
version=v1  # v2 使用另一个输出目录
output="runtime/public_planner_teacher/TRAIN-${version}"
proof=records/public-planner-teacher-audit.json
mkdir -p "$output/logs"
pids=()
for rank in {0..15}; do
  CUDA_VISIBLE_DEVICES="$rank" python -B src/public_planner_teacher_export.py worker \
    --version "$version" --full-train --audit "$proof" --out "$output" \
    --rank "$rank" --world-size 16 >"$output/logs/rank-${rank}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
test "$failed" -eq 0
python -B src/public_planner_teacher_export.py finalize --version "$version" \
  --audit "$proof" --out "$output"
```

单卡 6 场生产路径的后五场 P50 约 0.38／0.41 s（v1／v2），P90 约 0.46／0.50 s。以 16 卡均分，单版本计算加相机解码估约 **34–45 分钟**，两版依次约 **70–90 分钟**，另计共享 I/O、卡尾和重试。工程样本的四张图合计平均 0.91 MB，推得每版约 78 GB 共有盘读量。单进程测得的 Torch 峰值已分配显存约 0.50 GB。全量四相机文件覆盖和多卡吞吐尚需独立验收。[生产导出入口](../src/public_planner_teacher_export.py)
