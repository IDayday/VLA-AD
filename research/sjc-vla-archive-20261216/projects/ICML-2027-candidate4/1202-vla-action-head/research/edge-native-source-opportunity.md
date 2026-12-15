# 原动作专家能否只在源训练时帮助自建动作头

2026-12-04。建议先做 5,120 个已有源 A 场景的教师与投影四格，再做相同源录制中真正偏离日志轨迹后的恢复实验。两条 SimScale 扰动观测已在 CPU 通过本项目原样的 G2 输入处理器。所有策略部署时均只需冻结 VLM 和一个自建动作头。原生专家的 WOD 和 HUGSIM 优势提供研究动机，此次审计只使用源数据估算新增监督量。

## 现成权重、真实标签与隔离

| 核查对象 | 实际可用内容 |
| --- | --- |
| G2 联合 SFT 第四轮 | `/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/runs/g2-through-epoch-006/checkpoint-5268`。权重绑定 SHA-256 为 `e1019667a2986b6c0e5372ef99dd64d196e1a71f1bc09c7522d3ea69904c40cf`。[绑定代码](../src/edge_backbone/sft_contract.py) |
| 按 token 保存的 G2 原生专家轨迹 | 上游 `selection/evaluations/g2/epoch-004` 只有 TUNE 的 seed-20261121，以及 TEST 的三种子。已核 TUNE 分块确有 `token, plan, seed`。这些预测与项目 A 的 token 交集都为 0。项目内三场图像/特征与原生专家的一致性测试也属于 TUNE。本次从上游训练索引、G2 原生预测和本项目 Edge 缓存未找到可复用为 A 专家监督的已生成轨迹。[上游索引](../../../Alpamayo/1127-batch4-edge-navsim-posttraining/selection/index/accepted.json) · [G2 一致性](../runtime/edge_backbone/g2-native-parity.log) |
| 已有的 A 输入与打分 | `runtime/edge_backbone/sft-g2-formal/TRAIN` 有按 token 保存的 132 个空间向量和 query，没有专家采样轨迹或完整 VLM KV。原 G2 特征池化后不足以直接重建扩散专家输入。A 的 64 条当前学生轨迹已有两版本原生分与教师软分，原 DrivoR 监督亦已有。上游 `work/index/*.targets.pkl` 由实车未来位姿制作；属于人类示范，不可标作 G2 输出。[特征定义](edge-backbone-handoff.md) · [仿真标签验收](../runtime/edge-scale-support/packed/complete.json) · [原始监督构造](../../../Alpamayo/1127-batch4-edge-navsim-posttraining/code/prepare.py) |

将 `edge-full-controls/source-v1/token.npy[fit-rows.npy]` 的 72,075 个 A token 与上游 `work/index/TRAIN.json` 逐键比对，70,763 个用于 G2 先前的 SFT；优先 5,120 场中为 5,042。两位教师在此均沿用冻结权重。应用同一 A/B/C 和强基线能解决下游控制问题，上游教师产生的标签仍带有其训练来源印记。G2 的旧模型选择使用过项目 TUNE。原始发布权重的预训练语料未完整披露，源父族核查可以约束本次添加的数据，不能证明原始权重的全部预训练来源。[本项目分录制清单](../runtime/edge-priority-panel/complete.json) · [上游训练索引](../../../Alpamayo/1127-batch4-edge-navsim-posttraining/work/index/summary.json)

按录制前缀 `YYYY.MM.DD.hh.mm.ss_veh-NN` 对齐，A 的 85 个录制与 NAVTEST 全部 44 个、NavHard 原始观测的 34 个、NavSafe 280 场 manifest 中的 43 个均零交集。所有 5,912 个 NavHard 请求 token 与 A 也零交集。NavHard 的合成请求由官方组文件连回原场。新增训练输入只允许位于这 85 个源录制的 NAVTRAIN 或其已追溯的 SimScale 派生；HUGSIM 重建、AlpaSim/NuRec、NavSafe、WOD、NAVTEST 与 NavHard 目录均不进入训练索引。HUGSIM 本地重建来自 nuScenes、Waymo、KITTI-360、PandaSet。[NavHard 来源映射](../runtime/edge_backbone/navhard-observation-index/complete.json) · [NavSafe 280 场目录](../runtime/navsafe_senior_ppu/catalog280.json) · [团队资产索引](../../../团队已有资产索引.md)

## SimScale 的父键、同时间观测与精确输入

只读枚举 `/mnt/data/simscale/dataset/manifests` 下 5 组 reaction recovery 和 5 组 reaction PDM 的 `*hist.json`。从各 JSON 的值列表中按字符串去重，用每个 `16位父token-变体号` 的前 16 位与本项目 A/B/C/TUNE/TEST 取交集。该计数的单位是 manifest 中不同的派生目录，每类分别计；两个类共享同一父 token 和变体号时仍为两个不同数据对象。

| 历史传感器清单 | 总派生 / 父场景 | A 中派生 / 父场景 | B 父场景 | C 父场景 | TUNE 父场景 | NAVTEST 父场景 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| recovery | 147,288 / 44,866 | 103,977 / 31,544 | 2,770 | 2,839 | 7,713 | 0 |
| PDM | 237,372 / 65,026 | 166,072 / 45,488 | 4,070 | 4,266 | 11,202 | 0 |

以下两行来自各类版本 0 的真实 pkl 与真实传感目录。由父 token 在同名原日志定位锚帧，再按第 3 号合成帧时间戳与原日志对齐。两个决策时刻均约在父锚后 4 秒（原日志第 8 个后续帧）。与当时的实车位姿相比，合成自车平面位置确实改变，决策相机 F0 的 JPEG SHA 也不同。原图控制应使用同时间原日志帧，直接用父 token 对应时间会相差 4 秒。

| 项目 | Recovery | PDM |
| --- | --- | --- |
| 源父 token | `0002317e1f755ca1` | `00022b6fc91d554a` |
| `raw_path` | `/mnt/data/simscale/dataset/navsim_logs/synthetic_reaction_recovery_v1.0-0/2021.07.16.21.17.55_veh-26_01392_01488-0002317e1f755ca1-000.pkl` | `/mnt/data/simscale/dataset/navsim_logs/synthetic_reaction_pdm_v1.0-0/2021.10.06.17.43.07_veh-28_00508_00877-00022b6fc91d554a-000.pkl` |
| `sensor_root` | `/mnt/data/simscale/dataset/sensor_blobs/synthetic_reaction_recovery_v1.0-0` | `/mnt/data/simscale/dataset/sensor_blobs/synthetic_reaction_pdm_v1.0-0` |
| `frame_index`、决策帧 `row.token` | 3，`fee45a12ef785f00-000` | 3，`7bcca1a0986a522a-000` |
| 前四帧可见导航 | 各帧均 `[0,1,0,0]`，直行 | 各帧均 `[1,0,0,0]`，左转 |
| 决策时刻与原记录的时间差 | +3,878 微秒 | −96 微秒 |
| 决策时刻平面位置 / 航向偏差 | 4.712 米 / +0.622° | 2.342 米 / −2.592° |

两场各有 12 帧，前四帧均间隔 500,000 微秒。用项目现成的 `SFTFeatures.prepare`、官方 e004 tokenizer/processor/collator、`global_planar` 和 `local_poses` 在 CPU 实际组装两个输入。只读取决策时刻及之前四帧，采用原有四元数和真实标定。两场各得到 `input_ids [1,3244]`、`pixel_values [11568,768]`、`ego_history_xyz [1,1,20,3]`，六个相机槽张数为 3/5/3/3/3/5，相对时间在 −1.5 秒至 0，正式入口的单一 future-start 锚断言通过。使用 e004 的配置和具体权重路径初始化 CPU processor，没有执行 VLM 或专家。28 个每样本七路×四帧的记录条目包含原 prepare 所读的相机字段，原 G2 实际取其中五路，并从 F0 产生前长焦。其余 8 帧仅具备离线目标资格。[prepare 实现](../src/edge_backbone/sft.py) · [原六槽构造](../../../Alpamayo/1127-batch4-edge-navsim-posttraining/code/navsim_data.py)

父键筛选可从项目根按下面的只读逻辑重算。产出正式训练 manifest 时，还应逐条检查来源 pkl 文件名中的录制与真实父 token 的原日志一致，区分父 token、实际决策帧 token、轨迹变体和输入 SHA；检查各视图四帧可读、标签的坐标与时间方向。全清单中的可训练条数尚未逐文件验收。

```python
from pathlib import Path
import json
import numpy as np

source = Path("1202-vla-action-head/runtime/edge-full-controls/source-v1")
tokens = np.load(source / "token.npy")
source_a = set(tokens[np.load(source / "fit-rows.npy")])
manifests = Path("/mnt/data/simscale/dataset/manifests")
for kind in ("recovery", "pdm"):
    children = set()
    for path in manifests.glob(f"*{kind}*/*hist.json"):
        for entries in json.loads(path.read_bytes()).values():
            children.update(entries)
    allowed = {child for child in children if child.split("-")[0] in source_a}
    print(kind, len(allowed), len({child.split("-")[0] for child in allowed}))
```

## 真正独立的本地源

- **nuPlan 新录制。** 在 `/mnt/data/nuplan-full/full_root/splits/trainval` 的 13,319 个 DB 中，先排除本项目 A、B、C、全部 TUNE、NAVTEST、NavHard 原始和 NavSafe 280 个来源的录制，再对已解包 `/mnt/data/nuplan-full/unzip/nuplan-v1.1_train_camera_*` 的目录名取交集。第一步剩 11,816 个 DB、1,202 录制；有对应训练相机目录的只有 **32 个 DB、4 个录制**。样例 `/mnt/data/nuplan-full/full_root/splits/trainval/2021.06.23.20.43.31_veh-16_00016_00216.db` 的图像根为 `/mnt/data/nuplan-full/unzip/nuplan-v1.1_train_camera_19`。通过只读 SQLite 的 image 和 camera 表对齐四个时刻、五路物理相机，20/20 张 JPEG 通过校验。原始 DB 仍需生成和部署一致的导航、ego 历史与后轴转换，4 个新录制可用于少量源外复验，不能支撑大规模新域训练结论。此前未核验对应 G2 教师预测。
- **Bench2Drive CARLA。** `/mnt/data/Bench2drive/Bench2Drive-Base` 有 1,000 个解包路线目录，独立模拟域，与上述五种实车目标来源分开。以本地 `/mnt/data/Bench2drive/infos/b2d_infos_train.pkl` 的实际 TRAIN 路线作为允许表；开头一条为 `Accident_Town03_Route101_Weather23`。实查该路线 196 帧、第 10 帧有六路 RGB、内外参、ego x/y/theta 及导航命令。1,000 是展开目录数量，未计为训练集路线数。需实现 CARLA 坐标转换、导航语义和成像时间适配，原 NAVSIM 真实双协议分不能跨域当作监督。它的工程成本高于已通过 G2 CPU 输入检查的 SimScale。[团队来源索引](../../../团队已有资产索引.md)

## 最省计算的因果对照

1. **实景源 A 四格。** 第一步只在预先确定的 5,120 个 A 场景生成一个固定种子的 G2 原专家动作。另一列教师复用同场已有的 DrivoR 动作。每种教师各训练相同自建单轨头两次：直接拟合教师原轨；或将目标换成源真分合格集合中离该教师最近的整条实际候选。两教师的合格集合、距离函数、并列规则、特征、初始化与更新预算全部相同。另列所有候选中离教师最近的普通投影作为几何量化控制，区分单纯投影和真实收益门的作用。分别估计两个教师各自的投影改进，及“G2 投影改进减 DrivoR 投影改进”的配对交互。若前者仅等于换教师的收益，价值可归于专家蒸馏。若两教师都改善，支持仿真约束本身；若交互也成立，才有证据表明 G2 先验对该约束带来额外价值。实际部署只使用同一个学生结构。
2. **相同源父的恢复。** 封存源 A 父列表，先取录制均衡且合成决策位姿确已改变的 recovery/PDM，分别报告，真实资料不足的类型标缺。最低成本的样本数可从 512 个独立父开始，每父仅一个派生，同步抽同时间的实车观测。三种匹配补充训练为重复原始观测及其 G2 标签、同预算扰动观测及该扰动日志自身的参考未来、同扰动观测及冻结 G2 的动作。这样可拆出观察分布扩充和专家监督两项来源；各臂共享预先固定的 A 主训练。源 B 调整提名，源 C 锁权后评价，所有派生或相邻帧必须随原录制进入同一个角色。新恢复状态上，要先验收基于该状态的新地图、交通与姿态缓存，再考虑“真实双协议改进”；直接沿用源父已缓存收益将给错误位置的行动打分。
3. **成本。** 同 e004 在 16 卡、每卡四进程的历史 TUNE 记录跑完 17,475 场单教师生成及双协议评分用时 497 秒（已有评估图像缓存）。线性参照为 5,120 场约 2.4 分钟，72,075 场约 34 分钟，均未计新增 A 图像准备。项目从原照片读取 G2 特征的 16 卡工程门最快为 13.46 场/秒；按这一速率单做 5,120 场图像与 VLM 约 6.3 分钟，再加专家采样、冷启与 CPU 评分。这些是不同任务的参照，正式预算需用同节点真实小批测量。旧上游 `selection/code/generation.py` 默认向上游写 `frames` 缓存且评估 manifest 只有 TUNE/TEST；本轮应复用项目的只读原照片 prepare，缓存、输出和 token 清单落当前任务包。[历史完整回执](../../../Alpamayo/1127-batch4-edge-navsim-posttraining/selection/evaluations/g2/epoch-004/TUNE/seed-20261121/accepted.json) · [本项目 16 卡门](../runtime/edge_backbone/sft-g2-dlc-gate/gate.json) · [原采样与八点截取](../../../Alpamayo/1127-batch4-edge-navsim-posttraining/selection/code/generation.py)

该方法只用一个决策时刻可见的图像和自车历史；与 candidate3 的跨帧计划复用无关。它检验的是训练时如何将原专家的整轨偏好保留在高源收益候选内，及这种监督能否改进真正扰动状态上的独立学生。学生预测的外域成绩、扰动状态可得双协议回报、完整模拟器的恢复收益都需另行实测，源几何拟合或教师本身的高分无法替代这些结论。
