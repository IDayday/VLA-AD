# 阅稿版 B 的 NavSafe 同卡双流核验

保留正式 B 的两个单流共享队列。对冻结的真实 132+132 场清单，复用此前另一固定 B 在相同场景和节点上的真实耗时做离线排程重放。用先前 32 场、16 卡的真实双流下界 1.126×折算成每卡两回合并发时单回合时长，第一池只省 38 秒，第二池省 583 秒，总计约 10.35 分钟。每回合并发慢至 1.9 倍时，两池合计反而多 3.17 分钟。结果取决于队列尾部，较长的场景在前段争抢同卡资源，尾部余卡无法弥补。估计充分计入原共享池已经拿到的尾部收益。

真实同卡门复用阅稿版 B 原 16 上最短的普通场和最短的编辑场，按已有串行墙钟选取。DSW 两条原生回合分别完成 65 和 40 帧。与已完成的 DLC 单流见证相比，首渲染图像和 f0/f5/f8 的真实因果图像散列、全程动作、LQR 下发记录、物理轨迹和车身状态、原生成功、终止及 DS 均相等。B 原门的图像字节散列覆盖 f0/f5/f8，另有旧 16 卡 32 场门覆盖每次真实渲染。DSW 两条并发墙钟约 408.88 秒，复用的两条分别占用 DLC 合计 670.73 秒。跨节点比较用于记录开销，不代替生产 132 场实测。实际磁盘留了两条原生结果，确切的 DSW 峰值显存未写入，先前 16 卡同引擎异头见证实测峰值 37,227 MiB。

- [阅稿 B 两条真回合与动作](../runtime/edge-external/navsafe/bc-final-b/dsw-b-two-lane-native-v1/accepted.json) · [真实场时长重放](../runtime/edge-external/navsafe/bc-final-b/two-lane-wall-estimate.json)
- [先前 16 卡 32 真回合验证](../runtime/edge-external/navsafe/two-lane-physical-reuse-v2/accepted.json) · [原固定 280 排队签名](../runtime/edge-external/navsafe/bc-final-b/queue.json)
