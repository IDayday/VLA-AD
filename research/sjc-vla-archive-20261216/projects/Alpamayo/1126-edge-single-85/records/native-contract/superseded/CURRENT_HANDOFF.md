# Edge 单轨迹适配验收交接

**完整 NAVTEST 已达成双 85。** 默认策略 `v010-original-visual` 使用标准四帧和单轨迹，v1.1 PDMS 为 **85.5843**，v2.2 单阶段 ePDMS 为 **85.8409**。两个协议共用每场景每种子的唯一一条轨迹，三个固定种子的六项成绩均超过 85。

[中文报告](../doc/work-output/1126-edge-single-85/report.html) · [独立科学验收](records/v010-original-visual/fulltest/ACCEPTED.json) · [全量测试前冻结](records/v010-original-visual/fulltest/FREEZE.json) · [使用与回退](README.md) · [版本索引](VERSIONS.md)

- 完整测试含 12,146 个主场景、136 个日志和 44 个采集会话；v010 的前视特征独立提取，按三个种子复用原 Edge 单样本后由冻结校准器输出；v2 完整计算跨帧舒适度。真实 16 个设备、32 个预定测试日志、三个种子的端到端结果与完整计分轨迹对齐。
- 版本推荐顺序为 v000 → v008 → v010。第二轮完整测试达标后，按用户指令追加 v016 全量补测，得到 86.43 PDMS / 86.64 ePDMS。三个种子均胜过 v010，补测独立归档。[父子版本配对](records/v016-visual-axles/fulltest/VS_V010.json)。第一轮七种几何与噪声方案、后续镜像、视觉、路线、几何损失等分支均有独立档案。
- 两台用户分配的 16 PPU DLC 保留，公开池的项目专用进程只领取 edge85 组任务。接管、云端 JobId、节点身份和并发配置见 [专用节点记录](records/dedicated/)。长期运行状态应重新核对实时心跳。
- [实施日志](records/implementation-journal.md) 保留各阶段发现、旧状态、失败重试和安排；最终结论以 [CLOSEOUT.json](CLOSEOUT.json) 及本页的验收文件为准。
