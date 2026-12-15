# Waymo WOD-E2E 执行记录

## 12 月 4 日 · 正式评测准备与单卡验收

[冻结评测协议](edge-waymo-protocol.md)和[模型、输入、代码冻结回执](../runtime/edge-waymo/freeze.json)绑定论文主头、匹配的原始与教师原生分头、已冻结的六分项头及 G2 原生专家。TFRecord 读回 479 个有效人类评分帧，共 478 个有标签场景。场景 bff795a5e9d1f1eefa247769cccb0175 有两条评分帧。场景 f154a9a535109b972a58a169bbfa1a41 属于发布场景但没有有效评分帧。缺历史的 2dd9daa2312e66da3c0ea477145b70b8-147 有从 t−0.3 秒起的四帧真图像和有效评分标签。更早的相机槽沿用因果首帧填充，保留真实捕获时刻并单列剔除该帧后的 478 帧结果。分类文件中没有 Spotlight。

DSW 单卡 PPU-ZW810E 对完整历史和填充历史各一条真实输入通过验收。四个定制头分别产出 8 个相同候选集合中的位姿，原生专家产出 64 个原始点。两套时间适配的全部 20 点 Protobuf 均成功解码并由冻结官方代码评分。加载同一 SFT 权重时沿用团队已有驱动源码路径处理初次 import 缺项，该失败日志与修复后的正式烟测分别留存。[数据与缺失回执](../runtime/edge-waymo/observations/manifest.json) · [DSW 验收](../runtime/edge-waymo/dsw/accepted.json) · [DSW 日志](../runtime/edge-waymo/dsw/rank-00.log)

正式推理和 CPU 评分以优先级 4 提交到 dlch36bkb1sl1c3u。推理使用同节点 16 卡和 32 CPU，领取前需要 DSW 验收。评分只用 2 CPU，无 GPU 要求，等待正式轨迹完整落盘。作业定义已与公共池逐字比较，代码散列已复算。[推理任务单](../records/edge-cluster/tasks/c4-edge-1204-waymo-validation-gpu.json) · [评分任务单](../records/edge-cluster/tasks/c4-edge-1204-waymo-validation-score.json)

12:28 UTC 两个旧任务均未领取。已确认 HUGSIM 冒烟占满指定节点的 16 张卡，保留旧任务和散列并归档公共定义。正式 Waymo 推理以 −17 重派，排在正在运行的冒烟之后、两条 HUGSIM 正式作业之前。新 CPU 后继保留优先级 4，并要求新推理任务成功且 479 条真实预测回执已发布。[归档和重派回执](../runtime/edge-waymo/priority-redispatch.json)

评分核对独立复算了已有团队 Edge 的 478 条历史预测，逐帧均分和十类分数均与团队验收相符，类别宏平均为 7.9610800485。配对区间对一份相同分数的自比较为 [0, 0]。这两项是本地评分实现校验。

## 12:33 UTC · 五臂正式评测验收

16 张物理 PPU 执行全部 479 帧推理，CPU 验收全部观测、五套轨迹、六套 Protobuf 和评分。两条 DSW 锚点的五套原始轨迹，与正式 DLC 对应 XY 最大偏差均为 0 米。Spotlight 在发布验证集没有评分帧，记 NA。Overall 为十个实际类别等权平均。

| 冻结策略 | 共同 5 秒适配 RFS Overall ↑ | 共同 4 秒 ADE ↓ | 共同 4 秒 FDE ↓ |
| --- | ---: | ---: | ---: |
| 论文主头 native-soft-mix | 6.463264 | 2.2601 m | 5.7000 m |
| 同生成器原始 winner | 6.482608 | 2.2627 m | 5.7930 m |
| 同容量教师轨迹原生分混合 | 6.504802 | 2.2625 m | 5.7301 m |
| 全 A 六分项辅助 | 6.437186 | 2.3211 m | 5.9447 m |
| 同 G2 原生专家 | 8.162983 | 1.6450 m | 4.1097 m |

G2 原生专家直接使用真实预测的前 5 秒时，RFS Overall 为 8.166580。上表统一使用四秒轨迹末半秒速度补齐最后 1 秒。主头减原始 winner 为 −0.01934，95% 场景配对区间 [−0.12465, +0.08518]。减同容量教师为 −0.04154 [−0.11695, +0.02774]，减六分项为 +0.02608 [−0.08539, +0.13301]，减使用相同末速适配的 G2 专家为 −1.69972 [−1.98113, −1.40858]。仅看完整历史的 478 帧，主头为 6.461207，原始 winner 为 6.480044，主头对三个定制对照的区间仍均跨 0。

[正式验收](../runtime/edge-waymo/dlc/accepted.json) · [逐帧分数](../runtime/edge-waymo/dlc/row-scores.json) · [16 卡覆盖及回执](../runtime/edge-waymo/dlc/predictions-complete.json)

已安排独立重算相同的 G2 空间特征、query 和 24 维因果状态。每帧先对照上述正式推理保存的 BF16 散列，保留逐帧匹配证据。强 DrivoR 使用已登记的全 A 权重，捕获完成后只占 CPU。源域 B 冻结新策略复用同一份特征文件。[特征回放任务](../records/edge-cluster/tasks/c4-edge-1204-waymo-feature-replay.json) · [DrivoR 预测任务](../records/edge-cluster/tasks/c4-edge-1204-waymo-drivor-predict.json) · [DrivoR 评分任务](../records/edge-cluster/tasks/c4-edge-1204-waymo-drivor-score.json)

在同一 64 候选集合内，主头相对原始 winner 改选 164/479 帧。改选帧在 4 秒范围的最大平面位移差中位数为 2.180 米；全体逐帧 RFS 为 52 胜、373 平、54 负。主头相对教师同容量混合改选 85 帧，位移差中位数为 1.706 米。源域 B 后续形态按源域预登记：six-components-guard、paired-m00、absolute-m00、drivor-mean 和单个 DrivoR。前四臂在三条已保存的真 G2 特征上通过 CPU 入口检查，学习选择组件的锚点是 drivor-mean。[五臂最终配对任务](../records/edge-cluster/tasks/c4-edge-1204-waymo-extensions-paired.json)

12:45 UTC · 两条真 Waymo 锚点完成独立特征回放。BF16 空间特征和 query 逐位匹配，24 维状态和捕获时刻完全相同。追加五臂在同一份特征上完成 CPU 读出、20 点 Protobuf 解码和官方打分。该两帧只用于工程验收。正式回放等待 release DLC 的 HUGSIM 专家作业释放 16 卡。[特征逐帧验收](../runtime/edge-waymo/extensions/dsw/features-complete.json) · [单 DrivoR 小样](../runtime/edge-waymo/extensions/heads/g2-drivor/dsw/accepted.json) · [守卫读出小样](../runtime/edge-waymo/extensions/heads/six-components-guard/dsw/accepted.json) · [配对学习小样](../runtime/edge-waymo/extensions/heads/paired-m00/dsw/accepted.json) · [绝对值学习小样](../runtime/edge-waymo/extensions/heads/absolute-m00/dsw/accepted.json) · [DrivoR 均值小样](../runtime/edge-waymo/extensions/heads/drivor-mean/dsw/accepted.json)

## 13:16 UTC · 五臂追加全量结果

16 卡 release DLC 由同一冻结 G2 重新生成了 479/479 帧空间特征。独立复核 479 份 261,342,400 字节的归档，所有 BF16 空间特征、query 与原前向散列逐位相同，24 维因果状态全相同。回放结束后 GPU 正常交回公共池。节点同一时段只能领一项纯 CPU 任务，既有 NavHard 占该槽。经许可，DSW 在独立输出目录读取同一批已经验收的 DLC 特征，以 CPU 完成 5×479 条原始轨迹读出和正式评分。公共队列中原签名 CPU 工作仍保留，独立目录隔离写入。[16 卡特征回执](../runtime/edge-waymo/extensions/dlc/features-complete.json) · [逐帧独立核验](../runtime/edge-waymo/extensions/dlc/independent-parity.json) · [五臂统一回执](../runtime/edge-waymo/extensions-dsw-cpu/paired-heads.json)

| 源域冻结追加策略 | 共同 5 秒适配 RFS Overall ↑ | 共同 4 秒 ADE ↓ |
| --- | ---: | ---: |
| 三种子 DrivoR 整轨均值锚点 | 6.7020 | 2.0671 m |
| 独立单种子 G2 DrivoR 直出 | 6.6455 | 2.0664 m |
| absolute-m00 | 6.6207 | 2.1371 m |
| six-components-guard | 6.5586 | 2.2156 m |
| paired-m00 | 6.5266 | 2.1940 m |

DrivoR 整轨均值锚点较论文原主头提高 +0.2388 RFS [0.0231, 0.4530]。均值相对单个 DrivoR 的 +0.0565 [−0.0205, 0.1359] 区间跨 0。paired-m00 较同锚点 −0.1755 [−0.2979, −0.0652]，较 absolute-m00 −0.0941 [−0.1602, −0.0279]。absolute-m00 较同锚点 −0.0813 [−0.1890, 0.0167]，six-components-guard 较同锚点 −0.1435 [−0.3425, 0.0519]。完整历史 478 帧复核保留相同的等级方向与学习选择器结论。原始轨迹对比中，paired 与 absolute 分别在 187、162 帧改变均值锚点，guard 在 163 帧回落至该锚点、316 帧保留六分项。域外有支持的增益集中在强整轨锚点，学到的选择规则在这批验证帧中没有再提升该锚点。

## 2026-12-05 · 目标读出探索的同模型 Waymo 验证

三个已锁定的 NAVTEST 策略调用与 HUGSIM 相同的入口，复用经 16 PPU 检验的 479 帧因果特征。三个策略的模型与读出选择均先于 Waymo 评分。每个四秒输出继续使用相同的末半秒 XY 速度补足最后一秒，评分采用相同的官方 20 点输入。

| 策略 | RFS Overall ↑ | 4 秒 ADE ↓ | 较三头 DrivoR，配对差 [95% CI] | 较同适配原生 G2 专家，配对差 [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| `joint-a50` | 6.7210 | 2.0826 m | +0.0189 [−0.1329, +0.1741] | −1.4420 [−1.7198, −1.1604] |
| `v2-e80-a50` | 6.7507 | 2.0487 m | +0.0487 [−0.0992, +0.1971] | −1.4122 [−1.6941, −1.1288] |
| `v1-e25-a33` | 6.4893 | 2.1894 m | −0.2127 [−0.4002, −0.0256] | −1.6736 [−1.9502, −1.3877] |

三头 DrivoR 为 6.7020，原生 G2 专家共同适配为 8.1630，直接取原生前五秒为 8.1666。前两个策略较历史无门 1/3 的差分别为 +0.0942 [0.0296, 0.1609] 与 +0.1240 [0.0514, 0.1998]。排除需要用首个真实图像补齐早期历史的一帧后，各比较方向相同。公开验证集无 Spotlight 评分帧。[三策略统一官方回执与 NAVTEST 预测摘要](../runtime/edge-target-explore/WOD/accepted.json) · [统一分数表](../results/evening-scorecard/waymo.json)

### 相同三份 BC 权重的直接对照

三 BC 参考的候选混合 `bc-mean-joint-a33` 在相同 479 帧得 6.86094，纯三 BC 均值直出为 7.26177。混合减纯直出 −0.40083，95% 场景配对区间 [−0.61694, −0.19404]。四秒 ADE 分别为 1.97123 和 1.76895 米。完整历史 478 帧的 RFS 差为 −0.40480 [−0.62575, −0.19330]。同一冻结混合头的 NAVTEST v2 为 92.85092，纯 BC 为 89.35291，两个评测的强弱方向相反。[相同三份 BC 权重的 WOD 配对](../runtime/edge-target-explore/anchor-probe/direct-control/WOD/accepted.json) · [混合头的导航身份](../runtime/edge-target-explore/anchor-probe/NAVTEST/v2-ledger.json)
