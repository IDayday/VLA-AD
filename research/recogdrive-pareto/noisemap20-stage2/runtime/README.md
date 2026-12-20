# 训练调度和过程检查

同一台 16 卡节点保留原两套正式分布式训练。评测或独立的辅助进程通过 [single_device.sh](single_device.sh) 按设备加互斥锁，长时任务只在偶数设备登记，后续短任务若遇到占用，可共用相邻奇数设备的互斥锁。不同方法在相同帧使用相同样本顺序，与任务完成的先后无关。并进的进程数不等于内核同时执行数。四卡 GRPO 的小规模数值和实测吞吐见[工程报告](../formal-plan/README.md)。

过程记录保留了两项需要处理的异常。

- 替换了共享文件系统上的调度脚本后，已有等待进程碰到失效文件句柄。原有 SFT 继续训练。恢复相关评测入口，按缺失分片与文件摘要复查后继续。第 100 轮全部 7 组和高分组都已评分。当前运行期间保持已被调用的文件不变。
- 第 110 轮，全量组的临时权重文件在另一组结束前已被正常轮替。原配对程序依赖这份临时文件，因而无法完成。评分实际使用的是长期保留的完整检查点，两侧都还在。对非旧里程碑，使用 [paired_archive.py](paired_archive.py) 逐侧核验唯一保留记录、权重摘要、步数和评分索引，再按原公式配对。仍有临时副本时额外比较所有 562 个张量。缺失的一侧在 `frozen` 栏使用空值，`transient_compared` 为假。没有从较好轮次替代缺失点。原 100、150、200 轮继续使用已有核验。

[同轮对照](timeline.json) 中原始值在 0 到 1 范围内，类别数除外。每个检查点与对应的另一组按来源日志配对。各轮使用相同验证折，不能按轮数增加样本量。按第 100 轮起每 10 轮评测并留存。运行 `python -IB timeline.py timeline.json` 复查公开汇总。需要重新读取中间轮次时，在[正式环境](../../noisemap19-sft-results/REPRODUCE.md)导出 P1、QROOT 和 P。只对已评分且尚未配对的中间轮次运行。

```bash
export PYTHONPATH="$P/noisemap20-high-d0/code:$P/noisemap20-high-d0-e5/code:$P/noisemap19-sft-results/code:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES="" python -B paired_archive.py 110 "$QROOT/matched"
python -IB timeline.py /tmp/paired-report.json --src "$QROOT/matched" --end 110
```

## 补录后续轮次

[按轮次展开的配对表](../sft/RESULTS.md)由同一评测协议继续汇总。早期报告中的进度为当时记录。后续复核使用新目录，100、110、120、150 和 200 从已有匹配记录读取，其他轮次使用本目录配对程序。临时权重可用性反映复核当时的文件状态。固定权重摘要以 archive 字段为准。私有结果不入库。

```bash
export PYTHONPATH="$P/noisemap20-high-d0/code:$P/noisemap20-high-d0-e5/code:$P/noisemap19-sft-results/code:$PYTHONPATH"
mkdir -p "$scratch/pairs"
for e in 100 110 120 150 200; do
  ln -s "$QROOT/matched/$e" "$scratch/pairs/$e"
done
for e in 130 140 160 170 180 190; do
  CUDA_VISIBLE_DEVICES="" python -B paired_archive.py "$e" "$scratch/pairs"
done
python -IB timeline.py "$scratch/timeline.json" --src "$scratch/pairs" --end 200
```

## 追加种子的运行交接

在首批 200 轮训练结束阶段更换一台训练节点，另一台保持原样。原节点 D10-19 完成 133,000 步。排队的 D10-71 由新节点从头启动。其余三组在完整轮次后接续。两端训练依赖保持一致，采用 16 张同类型计算卡，延续既有四个八进程作业布局。逐组检查原有写入已停止、完整检查点和优化器状态可读、新端文件 SHA-256 相符后启动。新端重建 103,288 条缓存，核验顺序摘要，等距抽取 17 帧与原特征逐位一致。

| 任务 | 已完成轮次 | 接续前更新步 | 恢复后首次记录的训练步 |
|---|---:|---:|---:|
| B-71 | 5 | 3,325 | 3,400 |
| D10-37 | 5 | 3,325 | 3,400 |
| D0-71 | 6 | 3,990 | 4,000 |

首次记录间隔来自每 100 步打印一次的设置。第 5 轮的 D0-71 在文件保存期间时间戳发生变化，当时未终止训练，后改为在第 6 轮对两份文件分别计算摘要再切换。训练日志的 ready 事件发生在状态载入完成前，复核采用实际更新记录。三组首条恢复记录的学习率均与断点一致，且损失有限。未验证跨机器逐步浮点结果完全一致。

[恢复摘要](restart.json) · [私有恢复记录复核代码](../sft/code/check_resume.py)。程序的两个位置参数为私有训练目录和本次交接备份目录。仅公开恢复证据，不含机器身份、原始日志或实时作业控制命令。
