# NAVSIM v2 补充种子的 CPU 复用

北京时 04:28 登记一个 32 CPU、64 GiB、零 PPU 的任务。目标节点有 175 个可调度 CPU，运行中的 HUGSIM 使用 64 核，下一项就绪 GPU 任务保留 64 核，可用于同级或较低优先级 CPU 任务的余额为 47 核。原种子任务分别申报 64 核。复用任务保持原队列优先级和前置验收。

该任务依次运行原 v2 评分器的 `20261121`、`20261123` 原始分片。原分片路径、评分协议、场景与轨迹哈希保持相同。公共队列每节点只允许一个纯 CPU 任务，原 v2 评分器另外锁定各输出目录。种子分片写入后记录内容哈希，下次原队列任务将核对并复用。早期汇总以软链接读取同一份原始分片，单独存放于 `results/v2/robustness-backfill/results/v2/`。混合种子分析从同一目录读取三个单种子结果，因此原队列的正式汇总及接收回执可独立生成。

云端于 04:26 回读该任务正在运行，最长运行时间 4,320 分钟，绑定有效至 12 月 4 日 17:26:41（北京时间）。 [队列提交回执](../logs/infra/icml-drive-composition-1202-v2-qwen-robust-backfill.submit.json) · [复用入口](../src/infra/backfill_v2.py)

04:37:10 补写任务 COMPLETE，领取至结束 525.07 秒。两个补写种子各验收 12,146 场景和 60,721 次单轨迹调用，原生对角最大误差 1.12×10⁻¹⁶。固定每场景三种子边际样本，跨帧重新组合种子后，时钟贡献变化 +0.00197 ePDMS 分，95% session 聚类区间 [−0.01320, 0.01580]。 [种子 21](../results/v2/robustness-backfill/results/v2/dlc-qwen-test-20261121/acceptance.json) · [种子 23](../results/v2/robustness-backfill/results/v2/dlc-qwen-test-20261123/acceptance.json) · [混合种子验收](../results/v2/robustness-backfill/results/v2/mixed-seeds/acceptance.json)

05:45–05:46，原两个种子任务依原队列完成。每个种子的 190 个原始分片均早于其原任务启动，正式与早期汇总的协议哈希和全部单元格指标一致。原任务实跑 30.70 与 30.54 秒。 [正式种子 21](../results/v2/dlc-qwen-test-20261121/acceptance.json) · [正式种子 23](../results/v2/dlc-qwen-test-20261123/acceptance.json)

05:57 核对原混种任务已完成，正式验收 JSON 与补写阶段的早期验收逐字段一致。 [正式混种验收](../results/v2/mixed-seeds/acceptance.json)
