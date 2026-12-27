# 原生意图与跨帧缓存诊断运行记录

按 [SERVER_CODEX.md](../noisemap29-native-intent/SERVER_CODEX.md) 运行。分支为 `research/recogdrive-experiments`，两份脚本均来自 `842816025240bc6f3a0c26e15d34cf161ab7490c`，未修改。以下文件为标准输出原文。

## 输入和范围

- [native.json](native.json) 使用 `fc35ede` 对应的 D0-200 评分与原生路由归档，以及 P1 的划分和标签。48 键编号为 715200–715247，使用 384 帧归档中的后 256 帧、13 条开发日志。按脚本使用前 32 键筛查，后 16 键取均值，日志等权，配对重抽 10,000 次。
- [ties.json](ties.json) 使用 `ef8f8cc` 对应的 [oracle26](../oracle26/REPRODUCE.md) 跨帧缓存、gridstart18 片段清单、pdmscut20 V1 评分、navtrain8_v1 与 P1 标签。完整库含 103,288 帧、6,361,295 条轨迹。按 train 与 val 分列，精确 V1 最高分并列，每块 24 个片段，随机对照沿用默认 5 次。

仅在本地 CPU 读取现有缓存。未启动训练、轨迹生成或模拟器，未操作强化学习作业。未上传私有输入。历史开发归档仅供诊断。

## 命令

运行环境为 Python 3.10.13、NumPy 1.26.4。各变量指向原有归档，输出使用独立临时目录。两条命令的标准错误分别记录。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$G/research/recogdrive-pareto/noisemap29-native-intent"
out=$(mktemp -d)
nice -n 10 python -B native.py --p1 "$P1" --new "$NEW" \
  > "$out/native.json" 2> "$out/native.err"
nice -n 10 python -B ties.py --p1 "$P1" --nav8 "$NAV8" \
  --oracle "$DATA26/oracle26/private" \
  --manifest "$DATA26/gridstart18/manifest.json" \
  --v1 "$DATA26/pdmscut20/private/v1.npy" \
  > "$out/ties.json" 2> "$out/ties.err"
```

## 运行状态

| 命令 | 开始 UTC | 结束 UTC | 退出码 | 标准错误字节 | 汇总字节 |
|---|---|---|---:|---:|---:|
| native.py | 2026-12-27T04:44:58Z | 2026-12-27T04:44:59Z | 0 | 0 | 65540 |
| ties.py | 2026-12-27T04:44:59Z | 2026-12-27T04:46:22Z | 0 | 0 | 8036 |

两项均完成，无缺项。已校验 JSON 完整性、范围和任务书指定的 oracle26 参考值。

## 原始汇总 SHA-256

```text
0454ad8ed92bc10d0a1ad3499721fb8516a4a938a65faa4c172729e69a6119cb  native.json
a1dd76e85cc7616d5bfe506fd8fc6559b09544e163caa7ae52b64800add3978c  ties.json
```
