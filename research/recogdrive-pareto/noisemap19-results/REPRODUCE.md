# 复现与审计

输入任务是 [fcdfd64](https://github.com/IDayday/VLA-AD/commit/fcdfd64320f819195558f9060848a0ed6eba22df)，父提交是 [652817a](https://github.com/IDayday/VLA-AD/commit/652817abea84c2acbe66808f79f47b742a52c5d0)。两者的 Git 祖先关系、上轮文件清单、权重和两份清单摘要已复核。参见[任务书](../noisemap19-followup/SERVER_CODEX.md)、[原始运行环境](../docs/reproduction.md)、[阶段计划](src/plan.json)与[扩展记录](src/extension.json)。新实验在独立目录运行，原代码及历史分片只读。

## 公开核验

从本目录执行下列命令。第一条仅使用 NumPy 和标准库，检查本次文件摘要、原始计数、匿名分组、配对区间、训练预算和零增益结果。第二、三条复算历史基线和测试原四格代码。

```bash
OPENBLAS_NUM_THREADS=1 python -B verify.py
bash ../noisemap19-followup/run.sh audit
bash ../noisemap19-followup/run.sh test
```

## 私有环境

需要受控服务器上的完整 NAVSIM V1、nuPlan、ReCogDrive 源码和训练缓存，沿用原环境的源文件适配，预先设置 `TRAIN_FEATURES`、`METRIC_ROOT`、`IL_CKPT`、`C2_CKPT`、`NUPLAN_MAPS_ROOT`。所有结果表的 F 定义均为 NC、DAC、TTC、舒适性和 DDC 同时达到 0.999999，EP 单列。权重摘要见[清单](../code/noisemap19/weights.sha256)。`BANK_ROOT` 下须有 meta、gridstart18、full19、intentfull17 四套原目录。`NOISE_INPUT` 指向原始私有目录，包含 paired、random、base1、inv2、ctrl1、ctrl2 和 verify。按任务书核验 16 分片及完成标记。`RUN_ROOT` 是单独的全新绝对目录，必须在版本库外，供双节点共享。使用受信任的本地输入。全程离线。运行前确认环境中 Python 3.12、PyTorch 的 CUDA 兼容接口、相同的 16 卡 PPU 资源及原始 navsim、nuplan 和 Shapely 导入。已有运行环境中设置好 PYTHONPATH，地图版本为 nuplan-maps-v1.0。

下面按数据依赖列出复现顺序，命令中的 `job` 调用本轮可移植入口。原服务器使用同一程序加本地设备检查、锁和日志收集。新入口不操作云端资源。CPU 分析可以在连接同一工作盘的环境下运行。模型使用 FP32，禁用 TF32。推理每卡两帧、两路 I/O、四个进程异步评分，抽查前两次和每 256 次，有差异即回退。新训练每节点独立，微批 2，累计 2，全局 64，冻结 C2 规划器，控制头训练不计算在线回报。极小测试用 4 个进程、一卡两帧。P1 事件重放为每节点单个 CPU 主进程，启动 48 个工作进程。多余帧只为填齐推理张量，按原始帧索引去重。新分片写入临时文件再替换，完成的分片按原始场景键检查后跳过。拟合阶段每 16 步保存优化器，仅允许在输入和方法不变时恢复。多次运行请使用新的 RUN_ROOT。失败现场和明细保留在受控目录。

```bash
set -eu
job() { bash src/launch.sh "$@"; }
mkdir -p "$RUN_ROOT"
cp -n src/plan.json src/extension.json "$RUN_ROOT"/
job audit
job smoke
job cpu data19 orig
job cpu extra
job fresh base
job fresh inverse
job cpu data19 extra
job cpu design
job cpu legacy
job cpu coverage
job events smoke 32
job events events 2048
job cpu coverage events
job cpu labels
job factor test 32
job factor full
job factor extra
job cpu readfactor
for cohort in smoke extra
do
  job solve "$cohort"
  job cpu readsolve "$cohort"
  job location "$cohort"
  job cpu readloc "$cohort"
done
job adapt tiny
job exercise tiny check
job cpu calibrate tiny check
job adapt mini
job exercise mini cal
job cpu calibrate mini cal
job adapt study
job exercise study cal
job cpu calibrate study cal
for cohort in test extra
do
  job exercise study "$cohort"
  job cpu calibrate study "$cohort"
done
job parity
job stage train
for cohort in smoke cal test extra
do
  job stage "$cohort"
  job cpu readstage "$cohort"
done
job recheck extra/base1/B extra/inv2/B P2/P2.1/extra P2/P2.2/extra P2/P2.3/extra P2/P2.1/full
job recheck P3/P3.1/study/extra P3/P3.1/study/test
job recheck P2/P2.3/learn/extra P2/P2.3/learn/test
job cpu grouped
job cpu ledger
```

## 运行差异和单位

- 任务书的原版 pilot 在 2 帧检验中因锚点误差退出。Q=4 与原 Q=165 在同精度下最大差超过 0.001。第一次只调整一侧的批量又触发端点一致性检查。最终通过独立入口将两侧固定 D0 的批宽都对齐原来的 165，保留原脚本和全部误差阈值。探针用 5 个锚和 160 个扰动的批宽。候选独立，共用视觉特征。因此额外槽可以重复，计数只取前四个。原生 get_action 和评测路径同随机数对齐，sample_chain 的训练默认值单列。
- 首次 8 帧控制头测试暴露了广播后输出形状错误，首次位置干预测试暴露了返回值解包错误。均已修复并重跑。共享盘执行脚本遇到过文件句柄失效，核查已完成分片后由恢复入口验证完整性。失败结果未计入。
- 2 与 32 帧小试重叠。新 32 帧数值检查也重叠。E4 旧留出集 485 帧曾用于开发。P2 的新增 91 帧由排除两份历史清单所有源日志后余下 217 帧筛出，仅有 4 个日志组。补测结果不用于选择超参数，日志数过少，只给描述性解读。全程未调用 NavTest、NavHard 进行选点、训练或评分，旧 C2 和历史研究的数据暴露仍存在。
- 置信区间用源日志聚类配对重采样 5,000 次，固定种子 20261219。同帧两库、各方向和不同模型始终一起重采样。汇总保持目标或请求对等权。点估计先平均同一请求的重复调用和训练种子。H、S、F 和失败率报告百分比，差值为百分点。JSON 中单次率一般为 0 到 1，smoke 的 metrics 使用百分数。PDMS 按 0 到 100。ADE 与 margin 用米，R 无量纲。区间跨零表示证据不足。探索性分层未做多重检验校正。
- 公开分组只提供匿名序号和组内和。P2 的 H_counts 与 S_counts 依次给出命中次数、配对位置数、至少一次命中数、至少四分之三命中数、目标数。固定确定性解按 16 位置广播，不扩大独立样本数。P2.2 two 合并两起点仅报告前两项。P3 的四格表按远未过、远通过、近未过、近通过排列。预测车道未知计漏检。P3 的 R 和合规主分析使用两目标均通过且编码不同的同库对，语义评价还要求双方旧标签可判且不同。各表中的 single 和 paired 口径不能混用。
- 场景身份、交通体身份、权重、逐条输出、反演初噪、原始日志、运行时连接及平台控制脚本均留在受控环境。训练终点权重摘要在 fit.json。公开脚本不包含账号、节点配置或原始缓存。
