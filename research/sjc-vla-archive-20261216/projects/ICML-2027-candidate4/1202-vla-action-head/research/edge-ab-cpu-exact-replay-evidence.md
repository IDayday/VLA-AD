# A/B 在线 CPU 精确重放验收

原交付的两套权重与动作规则保持不变。使用与 HUGSIM 和 Waymo 相同的已签动作插件，以单观测、CPU 单线程方式重出 NAVTEST 全部 12,146 个实际命令，再分别运行官方 v1 和 v2。A 的 v1 与 B 的 v2 均保住其负责的门槛。

| 交付角色 | 历史正式 v1 | 在线 CPU v1 | 历史正式 v2 | 在线 CPU v2 |
| --- | ---: | ---: | ---: | ---: |
| A `v1-e25-a33` | 94.474172679 | **94.474174125** | 91.829804269 | 91.829805353 |
| B `bc-mean-joint-a33` | 93.403630154 | 93.403630154 | 92.850917785 | **92.850917784** |

每个角色两版使用同一预测文件，A 的 SHA-256 为 `c30c163d9816d6d57b7190c550ae9f78108195eb03acbf63f885f4a15e449c0a`，B 为 `b6bcc0d3c6fa45a16890a5990398d685311536c5c7ebc2322c716c2d3d6a78d3`。44 个录制和 v2 的 10,040 个有效 EC 位与原正式结果逐项一致。v1 沿用其原生无 EC 协议。按录制配对的正式分差与 95% 区间见原始回执。

| 交付角色 | 最大平面差 | 最大航向差 | 任一路点平面差超过 1 cm | 更换槽位 |
| --- | ---: | ---: | ---: | ---: |
| A | 0.430019 m | 0.000891554 rad | 1 / 12,146 | 1 / 12,146 |
| B | 0.0000115190 m | 0.000000357628 rad | 0 / 12,146 | 0 / 12,146 |

唯一明显变化发生在 token `3d11d1a35e8f500d`。A 保持同一个 v1 分最高槽 53，候选槽 40 相对槽 53 的 margin 从历史 0.0025001168 到 CPU 0.0024999976，跨过固定 .0025 的资格边界。槽 40 到同帧独立参考的距离比原槽 23 小，因此成为实际插值锚点。该场 v1 原生分 0.9487732 → 0.9489500，v2 原生分 0.9615799 → 0.9617125，EC 保持 1。这个边界例表明仅核验少量观测会漏掉个别物理输出变化。

- [CPU 精确重放正式回执](../runtime/edge-target-explore/ab-cpu-exact-replay/accepted.json)
- [冻结的原交付证据](../delivery/edge-g2-ab-transfer/evidence.json)
- [CPU v1 原生计分](../runtime/edge-target-explore/ab-cpu-exact-replay/v1/complete.json) · [CPU v2 原生计分](../runtime/edge-target-explore/ab-cpu-exact-replay/v2/complete.json)
- [A 逐 token 槽位与误差](../runtime/edge-target-explore/ab-cpu-exact-replay/A-by-token.npz) · [B 逐 token 槽位与误差](../runtime/edge-target-explore/ab-cpu-exact-replay/B-by-token.npz)
- [冻结计划](edge-ab-cpu-exact-replay.md) · [真实回放入口](../src/edge_target_explore/ab_cpu_exact_replay.py)
