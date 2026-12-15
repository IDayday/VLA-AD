# Qwen-Drive-1.0-4B 原生三相机四时刻 VLM 可行性

六个独立 TRAIN 日志通过 DSW 真图门。发行的直接规划接口收到每场 4,346–4,349 个 token，其中 4,017 个为图像 token。用裸 VLM 提取的八层 BF16 K/V 与发行 `direct_planning` 的完整条件 VLM 前向逐位一致，RoPE 锚点也逐位一致。此次只验证 VLM 到规划专家的输入边界，未实例化专家，也未打开它的 SFT/RL 权重、预测、未来轨迹或评分。可行性结论限于输入和运行成本。[DSW 主回执](../records/qwen_native_dsw.json) · [发行条件模型复核](../records/qwen_native_reference.json)

## 发行观测与接口

三视角顺序是 F0、L0、R0，每个视角内按过去到现在排列，四个名义时刻为 −1.5、−1、−0.5、0 秒。使用 Qwen-Drive 已有 NAVSIM 完整运行的全输入绑定和原观测预处理。常规时间窗保留四张不同的本视角图像。该预处理对不规则时间窗用原既定的 25 ms 容差匹配已发布的观察帧，必要时复用既有帧；本次 20 个抽样场景均进入常规分支。保留发行 processor 的每视角 153、153、153、880 个图像 token，以及原有语言和控制 token。导航是当前 NAVSIM 发布的 agent 观察字段，原 template 显示四个过去至当前的相对位姿；内部 16 行 10 Hz 状态是由这四个可见状态插值而来。在原 10 Hz 专家接口中，历史与自车状态另有独立张量。本次只捕获条件 VLM 输出，输入图像遵循上一段规定的固定视角和时钟。导航字段的上游构造超出本次验证范围。[发行 processor](../../../Qwen-Drive/1125-qwen_drive_integration/vendor/Qwen-Drive-1.0/src/qwen_drive/scene.py) · [Qwen-Drive 的 NAVSIM 观测实现](../../../Qwen-Drive/1126-batch1-baseline/code/nav_input.py)

原生目标交换接口是每层两份 `[B,S,4,256]` BF16 张量与三轴 RoPE anchor。保留发行配置标注的 3、7、11、15、19、23、27、31 层，按 0 起算；没有层、视角或时间片筛选。完整权重加载只接受 `vlm.model.` 下与裸模型严格相符的 723 个 tensor。完整条件模型参考在相同 VLM 上使用发行版共享 token embedding 的语言输出投影，执行同一个发行 `_prefill` 实现。直接模式 prompt 关闭空 assistant turn，无外部答案字符串。附加一场官方推理模式门使用同 12 张原图，由 VLM 自己生成理由后捕获原生缓存，4,363 个输入 token，最终 4,383 个缓存 token，VLM 2.790 秒。此单点反映工程可运行性，不作推理模式全量耗时预测。[发行缓存与推理入口](../../../Qwen-Drive/1125-qwen_drive_integration/vendor/Qwen-Drive-1.0/src/qwen_drive/modeling_qwen_drive.py) · [条件模型复核](../records/qwen_native_reference.json)

## 全键匹配及相机时钟

Qwen 的纯输入索引与本任务四个冻结 raw 清单按全长字符串逐键相等，文件同时明确的日志、帧号、目录和历史键一致。Raw 元数据文件在本地全路径检查中均存在。所有图像根已挂载，20 个场景的 240 张 RGB 文件实际解码通过，尺寸均为 1920×1080。抽样覆盖四个 split 及 NavHard 的实拍和合成阶段；这个检查没有逐文件扫描全量 1,456,152 个图像引用。合成二阶段的 5,462 个 17 字符键保持原样。[相机明细](../records/qwen_native_assets.json) · [元数据文件覆盖](../records/qwen_native_metadata_coverage.json)

| Split | 任务/原生相同身份 | 元数据文件存在 | 实拍日志有时钟 DB | 解码抽样 |
| --- | ---: | ---: | ---: | ---: |
| TRAIN | 85,813 | 1,008 / 1,008 | 875 / 1,008 | 6 场 / 72 张 |
| TUNE | 17,475 | 184 / 184 | 155 / 184 | 4 场 / 48 张 |
| TEST | 12,146 | 136 / 136 | 136 / 136 | 4 场 / 48 张 |
| NAVHARD | 5,912 | 2,807 / 2,807 | 76 / 76 | 6 场 / 72 张 |

Qwen-Drive 历史纯输入核查覆盖 120,979 个独立查询，按 4,059 份 raw 日志检查了总计 788,924 个相机 JPEG 与评分缓存路径存在性，0 个缺项。历史 259 个查询触发既定时钟异常处理，分属 TRAIN 202、TUNE 42、TEST 15、NAVHARD 2。历史回执未绑定清单哈希，本轮核实查询总数、异常查询键、当前清单和预处理版本，逐图解码可用性仍以本轮抽样为准。[上游输入核对回执](../../../Qwen-Drive/1126-batch1-baseline/work/preflight-final/input-audit.json) · [当前绑定](../records/qwen_native_upstream_audit.json)

标定 optical axis 的相对车体 yaw 实测为 F0 −0.33° 到 +1.91°、L0 +54.64° 到 +56.79°、R0 −55.99° 到 −53.17°，左右遵循车体 x 前、y 左。所有 Qwen 可见帧的发布槽时间都不晚于当前，ego 轨迹在当前局部状态结束。实拍图像另按文件键从 nuPlan 只读数据库核对原相机曝光，在可查的 180 张中有 6 张晚于 LiDAR 参考时刻，+0.673 到 +39.801 ms，均是 benchmark 发布的当前槽，晚幅小于发行规划输出的第一个 100 ms 时间步。该输入因果口径以已发布的同步观测包为准。若以 LiDAR 时间作严格物理截止，这 6 张是正时差，需另定可见性协议。两场实拍抽样缺日志数据库，三场合成 NavHard 无原物理相机时钟。全部 20 场的输入读取均未越过四个发布观察槽。[逐相机曝光、标定和路径](../records/qwen_native_assets.json)

## DSW 预算

使用单张 PPU-ZW810E、BF16、SDPA、PyTorch 2.11，六个 TRAIN 独立日志。载入权重 5.95 秒。下表首场预热单独计算，其余五场统计。读取覆盖日志反序列化及合法观察匹配，图像列包括 12 次 CPU 解码和原始 processor；整链包含 CPU 与 GPU 操作。K/V 等价复核与图像时钟审计为验证开销，未计入设计的提取速度。发行完整条件模型还做带词表的 logits 投影，测试中的暖态 GPU 前向 P50/P90 为 0.960/0.976 秒。裸 K/V 复用同一 VLM 和相同边界，峰值 allocated 9.73 GiB、reserved 10.24 GiB。[逐场运行回执](../records/qwen_native_dsw.json) · [发行条件模型复核](../records/qwen_native_reference.json)

| 阶段 | 暖态 P50（s） | 暖态 P90（s） |
| --- | ---: | ---: |
| 合法观测装载 | 0.037 | 0.276 |
| CPU 原始图像 processor | 0.410 | 0.436 |
| GPU 视觉编码子段 | 0.193 | 0.194 |
| GPU 传输与缓存边界总段 | 0.883 | 0.889 |
| 合法观测至缓存端到端 | 1.321 | 1.579 |

六样本实测提供的是预估。按每卡一个进程、暖态 0.713 场/卡秒、16 卡实现 70–90% 并行效率估算，四 split 共 121,346 行仅提取约 3.3–4.2 小时（约 53–68 卡小时）。TRAIN+TUNE 约 2.8–3.6 小时。该估算未计大规模写盘、共享盘竞争、作业启动和失败重跑。原始八层 K/V 中位每场 142.44 MB，四 split 预计约 17.29 TB 未压缩；先明确后续训练是否需要全部逐 token 缓存，才能定物化方案。若做容量相同的视角可见性消融，比较两臂须共同冻结同一种压缩和单次动作头，分别记录实际 (S) 和训练读盘成本。现有单前视臂仍保有独立的观察/特征定义。

## 复核命令

在本任务包执行，输出文件要求为从未创建的新路径。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/usr/local/bin/python -B src/qwen_native.py assets --output records/qwen_native_assets_recheck.json
/usr/local/bin/python -B src/qwen_native.py train-gpu --output records/qwen_native_dsw_recheck.json
/usr/local/bin/python -B src/qwen_native_reference.py --reasoning --output records/qwen_native_reference_recheck.json
```

模型和来源 SHA 固定在回执中。样本由全量输入任务键独立确定，TRAIN 取六个不同日志；TUNE、TEST 和 NAVHARD 仅执行身份、观察资产和时间检查。当前没有提交 DLC、全量导出或动作头训练。[VLM 接口](../src/qwen_native.py) · [发行复核入口](../src/qwen_native_reference.py) · [文件 SHA-256](../records/qwen_native_source.sha256)
