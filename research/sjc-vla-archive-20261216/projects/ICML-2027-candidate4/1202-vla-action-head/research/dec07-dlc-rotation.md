# 12 月 7 日 DLC 交接

> **已按委托人最新指示于北京时间 12 月 6 日 23:10 停用。** 项目的 DSW 换机、接入和后续自动排单均已停止。下文保留此前方案及已产生的证据。[关停回执](../records/dlc-rotation-dec07/closed-by-user.json)。

按北京时间执行。新节点为 dlcxixhcbhkobgqd、dlc11yqzgrwk2fdt、dlcjguzuzzb9f98u。旧节点为 dlch36bkb1sl1c3u 和 dlc1y655hnd6ohva。12 月 6 日 20:51 这五个 JobId 的云端身份、工作区 245760、地域 cn-wulanchabu 和每台 16 卡均已核对。

| 已经进入 Running 的新节点数 | 应累计退出的旧节点数 |
| ---: | ---: |
| 0 | 0 |
| 1 | 0 |
| 2 | 1 |
| 3 | 2 |

12 月 7 日 08:00 首次结算。08:00 至最后一台旧机到期，任何新接入都按表重新结算。以各 JobId 首次云端运行时间计数，同一台仅计一次。环境准备及自检属于接入准备阶段。自然退出计入累计退出数，正在停止的作业预占一个退出名额。08:00 以前可使用所有已验收新节点做本项目的计算。

云端给定的 4,320 分钟运行上限和两台旧节点现有计算池绑定均指向北京时间 12 月 7 日 06:10:50（h36）和 09:08:55（1y）。自然到期的认定以实际云端终态为据。举例而言，若 h36 已自然终止、08:00 已到两台新机，保留 1y。若第三台在 08:24 接入且 1y 仍运行，查验落盘后随即释放 1y。

旧节点计划在预计到期或首次结算中较早的时点前 3 小时分别停止领取新任务，给在途闭环足够的落盘时间。只对具体旧节点执行 drain。共享盘交接保存任务身份、实现及依赖、未领队列清单、逐场科学回执、原始日志路径、内容大小和 SHA-256。自然到期与主动释放在记录中分开标注。主动释放要求本机已排空、无未结领取、填充进程已停、实验落盘以及两台旧机的最新云端状态均已核实。StopJob 的请求和实际终态分别入档。

DSW 常驻进程独立于对话。私有 tmux 使用本机共享内存套接字，所有可复核记录持久化在项目共享盘。公共监控读数每隔约 45 秒复核一次，07:58 起缩至约 15 秒。新节点的实际科研准入另查同一工作区和挂载、公共 worker 以及 16 张物理卡的运算结果。

- [云端原始核验摘录](../records/dlc-rotation-dec07/initial-cloud.json)
- [后台监控启动及真实只读接口验收](../records/dlc-rotation-dec07/guardian-launch.json)
- [最新轮替决策](../records/dlc-rotation-dec07/state.json) · [逐事件记录](../records/dlc-rotation-dec07/events.jsonl)
- [两台旧机共享盘交接](../records/dlc-rotation-dec07/handoffs) · [三台新机准入回执](../records/dlc-rotation-dec07/admission)
- [公共监控本轮读数](../runtime/dlc-rotation-dec07/public-monitor.json) · [离线边界回归](../records/dlc-rotation-dec07/offline-regression.txt)

硬 B 的 NavSafe 工程批和两组 132 场可以交给先接入的新节点。接续时，公共任务目录的原子占用排除新旧节点双写。旧节点交接程序会分别核对保留的转交标记、原始任务字节、签名回执和实际新 JobId，读取一致后可识别已移交的排队任务。若旧云作业意外终止时仍有本项目任务在途，先保存已完成场景、原领取与终态证据，再将已结束的进程登记为中断。科学完成以独立的原生结果为准。[接入、转交与科学运行](edge-external-dec07-dlc-intake.md) · [13 项回归与后台升级](../records/dlc-rotation-dec07/guardian-transfer-upgrade.json)
