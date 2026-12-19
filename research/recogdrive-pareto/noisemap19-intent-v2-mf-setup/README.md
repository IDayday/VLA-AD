# ManeuverFlow-TF 部署与课题二接口验收

2026-12-19 在一张 ZW810E PPU 上完成。[官方源码](https://github.com/wyh-autonomy/maneuverflow/tree/738ac91138bf033e0a7de312310fd1f1d946478b) 和 [TF 检查点](https://github.com/wyh-autonomy/maneuverflow/blob/738ac91138bf033e0a7de312310fd1f1d946478b/checkpoints/README.md) 通过 Git LFS 完整性检查、SHA-256 和参数键校验，缺失和多余键均为零。上游源码未改动。模型用检查点自带的八类 M-GMP。

本次只做环境与接口验收。未启动全量 NavTest、全折候选搜索、训练缓存构建或模型训练。两帧均来自 NavTrain 开发折，无法据此估计总体质量或比较策略。未占用两个 DLC 的训练资源。

## 验收记录

- 官方 tests 共 116 项通过，27 条警告，273.43 秒。使用 PPU 原生 PyTorch 2.4.0、Python 3.10.13，虚拟环境可读取系统包。上游环境指定 PyTorch 2.4.1、Python 3.9。完整的关键依赖、代码及权重摘要在 [validation.json](validation.json)。
- 官方最终输出用新建 V1 缓存实测 1/1 成功，再用已有缓存实测 3/3 成功，后一次平均 PDMS 为 0.89553。独立启动 smoke.sh 再测 1/1 成功。三次均未跳过或失败，场景可能重叠。随机采样下复跑分数会有差异。
- V1 缓存按原有元数据重建只读路径索引，NavTest 12,146 帧、NavTrain 103,288 帧。逐文件检查路径与大小，只有试跑帧经过实际解码评分。首次训练集导出遇到不完整的相机目录，切换本项目软链接后沿用原两帧从头导出。训练与验证折的日志目录均能匹配，未逐图核验全库。
- 另为后续训练准备了先验。按上游训练划分读 978 份日志、85,109 帧，逐日志提取相对位姿，按全局键排序后调用上游拟合与保存函数。官方训练缓存脚本的 DRY_RUN 校验通过。这份先验与部署模型分开保存。

## 课题二真实生成和评分

执行 [任务书 C](../noisemap19-intent-v2/SERVER_CODEX.md) 的 LIMIT=2 流程。两条来源日志各一帧，每帧每个随机种子请求 8 类各 16 条，共 768 条基础候选。原相机、LiDAR 和自车输入用于生成，Metric Prism 和 ECFR 之前截取基础轨迹。VLA-AD 用独立进程回放轨迹并重判类别。保留所有评分为零的候选。首帧每个种子单独抽 4 条重算，评分和世界坐标与整批计算通过一致性检查。这 12 次重复校验不计入候选池。

| 随机种子 | 有效评分条数 | 其中 PDMS 为零 | 首帧与官方基础输出最大绝对差 | 首帧单条与批量最大绝对差 |
|---|---:|---:|---:|---:|
| 239 | 256 | 143 | 0 | 7.63e-6 |
| 91 | 256 | 144 | 0 | 5.72e-6 |
| 137 | 256 | 144 | 0 | 9.06e-6 |

成功批次导出 65.929 秒，评分 32.570 秒，分析 0.365 秒，包含启动进程与输入读取。768 条均有有限评分，431 条 PDMS 为零。零分是回放结果。不同意图可能与当前场景不兼容，不能把全池平均当作官方策略表现。

## 复核和复用

1. 无私有数据时用 Python 3.10 或更新版本执行 `python -IB verify.py`，核对文件摘要和汇总内部一致性。该步骤不重跑模型。
2. 如需重新部署，按 [安装及权重校验](../noisemap19-intent-v2/MF_SETUP.md) 固定上游提交和检查点。将本目录脚本放在与 ManeuverFlow 源码目录相邻的 ManeuverFlow-workspace 内。实测环境在此创建 venv，复用已支持 PPU 的系统环境及依赖，进入上游后运行 `python -m pip install --no-build-isolation --no-deps -e .`。新平台优先使用上游匹配环境，并将 activate.sh 的激活行换为对应环境。按 [数据结构](https://github.com/wyh-autonomy/maneuverflow/blob/738ac91138bf033e0a7de312310fd1f1d946478b/docs/data.md) 将 dataset 指向包含 maps、navsim_logs、sensor_blobs 的目录。
3. 在工作区用 Bash 执行以下命令。首次重建索引时设置 OLD_METRICS 为已有 V1 缓存的父目录，下面有 metric_cache 与 metric_cache_train 及其 metadata。仅生成先验时才运行 prepare_prior.py，目标必须是新的先验目录。

~~~bash
source ./activate.sh
python index_cache.py
bash smoke.sh
(cd "$MF" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests --disable-warnings -p no:cacheprovider)
# 可选，训练准备
python prepare_prior.py
(cd "$MF" && DRY_RUN=1 bash scripts/training/cache_dataset.sh)
~~~

4. 课题二用两个独立 shell，均进入 [任务目录](../noisemap19-intent-v2/)，设置相同的全新私有 WORK 绝对路径和 LIMIT=2。VLA-AD 环境设置 PILOT82、METRIC_ROOT 及 V1 回放依赖，执行 `bash p2_pipeline.sh tokens cal`。MF 环境加载 activate.sh 后执行 `python -B mf_export.py --repo "$MF" --check-only` 和 `bash p2_pipeline.sh export cal`。本次为减少读取，在私有数据视图只链接预选两帧所属的日志，传感器与地图沿用原目录。回到 VLA-AD 依次运行 `bash p2_pipeline.sh score cal` 和 `bash p2_pipeline.sh analyze cal`。保留独立 WORK，禁止与正式折混用。
5. 有原始私有验收产物和权重时可在本目录运行 `python -IB verify.py --private "$WORK" --checkpoint "$CHECKPOINT"` 复核导出与评分顺序、字段、数量及权重摘要。其他平台可因数值精度导致结果差异。
