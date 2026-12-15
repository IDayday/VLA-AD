# 在 NAVSIM 上运行 Alpamayo

当前原生 2 Edge 单轨迹评测和回退请使用[新版任务入口](../1126-edge-single-85/README.md)。本页保留首轮适配复现方法，旧 Edge 驱动包含超长生成文本的动作标记兼容逻辑。

[正式报告](../doc/work-output/1126-navsim-adaptation/report.html)包含两版成绩、低分分析、外部工作和配对评测。冻结输入与实验口径见 [PLAN.md](PLAN.md)。以下命令从本目录执行，使用真实日志、离线权重与一张 PPU。

## 标准输入

为每个模型运行已通过验证的适配。输入 JSON 是场景对象列表，每个对象含 token、raw_path、sensor_root 和 frame_index。测评所需的 log_name、metric_cache 也保留。输出目录放在 Alpamayo 项目内本次运行的任务包。标准入口按输入身份、策略和种子核验已写轨迹，可接续同一运行。

```bash
CUDA_VISIBLE_DEVICES=0 ./run_policy.sh edge-single work/smoke.json work/example-edge --policy accepted --seeds 20261121
CUDA_VISIBLE_DEVICES=0 ./run_policy.sh 1.5 work/smoke.json work/example-15 --policy accepted --seeds 20261121
```

每个 token 输出一个 JSON。plans 与 seeds 一一对应，每组计划有八个 (x, y, heading)，时间是 0.5 至 4.0 秒，单位为米与弧度。复现第一批原始输入时加 `--policy baseline`；独立指定广角拼接用 `--policy wide`，Edge 时钟修复用 `--policy jitter`。各候选的取舍见报告。

## 扩展输入 · 实拍 10 Hz

使用已验证的 NAVTEST 原始图像清单，也可为自己的官方测试场景从共享盘原始 TAR 中提取对应图。原图路径、曝光时间、SHA-256 与归档偏移保存在同一任务包，未覆盖的日志列入 coverage.json。清单构建需要读取 nuPlan 原始归档，批量准备或评测通过公共计算池执行。

```bash
CUDA_VISIBLE_DEVICES=0 python3 -B run_high_rate.py 1.5 work/frequency/holdout.json work/example-15-10hz --seeds 20261121
python3 -B code/raw_test.py --manifest work/navtest-example.json --output work/custom-test-frames
CUDA_VISIBLE_DEVICES=0 python3 -B run_high_rate.py 1.5 work/custom-test-frames/manifest.json work/custom-15-10hz
```

第二条命令使用一个真实 NAVTEST 日志的示例清单，可以替换成自己的 NAVTEST 场景。若同一日志含多个待评估 token，将一起检查当前图与历史图的完整性，以保留 v2 跨帧配对。NAVTEST 扩展清单按 1.5 的三个物理前摄构建。两模型都可使用含六路模型输入所需时窗的 TUNE 清单 `work/frequency/dev.json`。Edge 的前长焦仍是 F0 裁剪。

## 验收入口

逐组配对使用 [evaluate.py](code/evaluate.py)，最终全量使用 [full.py](code/full.py) 和 [full_analysis.py](code/full_analysis.py)。[工作交接](CURRENT_HANDOFF.md)列出队列与进度入口。全量 v2 在所有轨迹齐全后统一聚合相邻帧舒适度。
