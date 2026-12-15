# 12 月 4 日 DLC 接入记录

`dlch36bkb1sl1c3u` 和 `dlc1y655hnd6ohva` 均通过云端配置回读、实际容器身份检查、公共计算池绑定及每台 16 卡探测。两台的镜像均为 `sjc-alpamayo`，容器实际运行 Python 3.12.3、PyTorch 2.11.0、CUDA ABI 13.0。各有 16 张 PPU-ZW810E，每卡 95.625 GiB 显存，队列可分配 175 核和 1757 GiB 内存，容器 `/dev/shm` 为 64 GiB。探测执行每卡 FP32 张量运算并核对结果。

| JobId | 验收任务 | 公共队列实际退出 |
| --- | --- | --- |
| `dlch36bkb1sl1c3u` | `c4-edge-1204-probe-dlch36bkb1sl1c3u` | `COMPLETE`，2026-12-04 03:40:10 UTC |
| `dlc1y655hnd6ohva` | `c4-edge-1204-probe-dlc1y655hnd6ohva` | `COMPLETE`，2026-12-04 03:40:10 UTC |

`*.cloud.json` 保存实际 JobId 的云配置。`*.preflight.json`、`*.binding.json` 和 `*.admission.json` 对应计算池预检、绑定和领取回执。`*.isolation.json` 记录真实容器只看到自己的 JobId 标记。`*.probe.json` 记录容器名、实际挂载、解释器、设备与逐卡运算结果。`*.queue-audit.json` 保存 03:43 UTC 在两个容器执行的准入复核，当时旧项目组 24 项和其他公共任务组 86 项均不具备在这两台节点领取的条件。

## 提交新任务

在 `1202-vla-action-head` 下使用新版入口。省略 `--job` 可由两台中的任意一台领取。纯 CPU 任务使用 `--gpus 0`。每个 `--after` 提供一个必须先 `COMPLETE` 的公共任务 ID，`--code` 为额外依赖的项目相对源码路径。队列会锁定任务脚本和容器身份检查脚本的 SHA-256。

```bash
python3 -B src/edge_cluster/submit.py <任务ID> \
  --job dlc1y655hnd6ohva --gpus 16 --cpus 96 --mem-gb 480 --priority 10 \
  -- '{python}' -B src/<科研脚本>.py <参数>
```

准入依赖 `/dev/shm/icml-candidate4-1202-edge-20261204/` 下的容器本地标记。首次通过限定 hostname 的直连在各目标 Pod 创建其 JobId 标记，成功的 16 卡队列程序再创建 `admitted`。公共池的 `--require-path` 同时适用于 GPU 与 CPU 任务。新任务运行前再次核对 hostname 与标记内容。容器重建会清空这些标记，需要对新 Pod 重新核对运行环境和计算池绑定，并使用唯一验收任务 ID。公共池优先级和资源规则继续生效。

桥接诊断记录为默认桥服务配置不兼容，独立 CPFS 路径也无法创建 Unix socket。此次有界直连通过 DSW 本地临时目录完成，连接只指向上述两台 DLC 的主容器。

## 旧任务阻塞

旧任务共 261 项，231 项 `COMPLETE`、6 项 `FAILED`、24 项仍在等待依赖。24 项都追溯到 `c4-1202-qwen-native-train-observations`，继续要求旧版容器标记。该任务在 `accepted()` 两次查询之间发现 `TRAIN/chunk00021` 目录，rank 18 抛出 `Unexpected non-atomic block`。事后该块的完整回执归 rank 21，十个数组的 SHA-256 都与回执吻合。并发发布恰好落在两次查询之间符合已看到的证据。

本地落盘核查为 TRAIN 计划 671 块、85,813 场，存在 32 块、4,096 场的身份匹配回执。TUNE 计划 137 块、17,475 场，已有完整回执为 0。旧任务仍差 776 块、99,192 场。原申请为 96 核、480 GiB 内存、单台 16 卡，每卡 2 个特征进程。旧门测暖态 15.49 场/秒，对应剩余样本约 1.78 小时的暖态推理预算，实际还取决于初始化、共享盘与写入。逐任务和逐拆分记录分别见 `legacy-task-audit.json` 和 `legacy-native-features.json`。
