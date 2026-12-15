# 第二个 DLC 的自动准入

入口只接受已授权的 `dlch36bkb1sl1c3u`，期望 worker `dlch36bkb1sl1c3u-master-0`。`--once` 留一次只读快照。`--watch` 每 15 秒直接调用公共 `dlc-job-monitor` 的 GetJob，并校验 JobId 和实际工作空间。绑定与任务提交只在 GetJob 状态为 `Running` 后可能触发。

```bash
cd /mnt/workspace/ICML-2027-candidate4/1202-vla-action-head
/mnt/workspace/mihomo/status.sh >/dev/null 2>&1 && python -B src/admit_second_dlc.py --once
/mnt/workspace/mihomo/status.sh >/dev/null 2>&1 && python -B src/admit_second_dlc.py --watch
```

公开 worker 的 `HELLO`、`BOOT` 和 ≤50 秒 `LIVE` 必须来自同一进程身份与会话，具有公共池的共享盘 ID、176 个有效 CPU、1758 GiB 原始内存及 16 张 `PPU-ZW810E`。已有其他领取、项目外的绑定冲突、旧 worker 身份或 drained 状态会使接续等待。现有匹配的 BOUND 直接沿用。进程重启以相同硬件指纹和现有任务/领取回执继续。若容器更新导致指纹变化，仅在能回读本入口先前创建的绑定时更新对应绑定。

公共 `submit` 接口支持本机文件可读检查和 worker 标签，未暴露主机名选择。第二节点首次检查时还未出现预检目录，未发现可验证的容器专属路径。入口以当前共享池目录和绑定逐个验证调度上限，连已有新鲜预检但仍未绑定的等容量 worker 也作为竞争者。无竞争者时才调用 `pool bind --job-id dlch36bkb1sl1c3u --node dlch36bkb1sl1c3u-master-0 --reserve-cpus 1 --reserve-mem-gb .25`，并登记 16 卡、2 CPU、1757.75 GiB 的独占准入。第一节点绑定上限 1757.5 GiB；运行中任务释放资源也不会改变该上限。队列会在实际 worker 检查四个既有项目或数据路径的可读性。

任务发布时先回读完整定义、命令和源码 SHA。许可随复核短期续签。队列本身只比较许可状态字符串，因而其他操作者之后改变调度集合时，容量快照没有原子保障。执行器另核主机名、公共 pool 注入的节点名、本次容器身份、绑定和许可时间，验证通过才执行既有 `src/node.py admit`。出现错误宿主的领取、来源冲突或身份不明的回执时停在等待状态。只有身份确认且返回 `FAILED` 的本项目进程可再尝试一次。对瞬时 CPFS 读写故障按公共重试策略处理。

`records/dlc-second-admission/OBSERVED.json` 保存只读快照，`STATE.json` 保存托管进度及最后阶段。完成判据为同一目标的独占领取、成功进程回执及 `records/admitted-dlch36bkb1sl1c3u.json` 三者一致。`PERMIT.json` 和 `BINDING.json` 仅供本入口恢复。验证运行 `python -B src/admit_second_dlc_test.py`，用合成 worker、绑定、云状态和本项目临时队列，提交分支实际调用公共 CLI 并回读其生成的 immutable task。真实验证覆盖已排队状态，运行、绑定、领取与验收留待节点到达后核查。
