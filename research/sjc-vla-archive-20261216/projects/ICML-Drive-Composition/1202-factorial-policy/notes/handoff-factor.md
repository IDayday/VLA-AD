# 路径与时间律实验交接

**最后核查于 2026-12-02 04:35 北京时间（2026-12-01 20:35 UTC）。** 主结论所需的 Qwen NAVTEST、投影、因果时间集成和 10 Hz 敏感性均已验收。文本限幅的两个独立面板亦已验收。剩余三项补充任务保持现有队列身份，独立 watcher 与在途 DLC 工作继续运行。

## 已验收产出

表中的成绩变化为分数点。报告以场景配对、按 acquisition session 聚类为主要不确定性口径。

| 实验 | 覆盖与结果 | 验收入口 |
|---|---|---|
| 配对 Qwen v1.1 主种子与复核种子 | 20261121、22、23 每个 12,146 个 NAVTEST 场景，每个 157,898 个单候选官方评分。归档原生分项最大误差为零。每场景先跨种子平均后，44 sessions 上，原生 RL−IL +2.586 [2.152, 3.057]，5 秒几何贡献 +1.878 [1.414, 2.365]，时间律 +0.708 [0.563, 0.866]。 | [21](../results/dlc-qwen-test-20261121/acceptance.json) · [22](../results/dlc-qwen-test-20261122/acceptance.json) · [23](../results/dlc-qwen-test-20261123/acceptance.json) |
| Qwen v1.1 试跑 | DLC 的 256 与 2,048 TUNE 均通过归档分项精确复算。后者 172 个 log、26,624 个评分。 | [256](../results/dlc-smoke-qwen-tune/acceptance.json) · [2,048](../results/dlc-qwen-tune-2048-20261122/acceptance.json) |
| 终点保持投影 | NAVTEST 两版分别 12,146，原始轨迹评分最大误差 ≤1.11e−16。LOW−RL 在 v1.1 为 −0.434 [−0.581, −0.277]，v2.2 为 +5.185 [4.961, 5.416]。v2.2 两帧舒适性由 33.24 到 86.81，LOW 对最强 RL 三次控制的差异区间覆盖零。独立 NAVHARD 5,912 场景／225 两阶段组，LOW−RL +1.489 [0.642, 2.512]，LOW−自由 RL 三次 −1.917 [−2.848, −0.727]。v1.1 全 TUNE 17,475 场景，LOW−RL −0.049 [−0.119, 0.026]。 | [v1 TEST](../results/projection/projection-v1-test/acceptance.json) · [v2 TEST](../results/projection/projection-v2-test/acceptance.json) · [NAVHARD](../results/projection/projection-v2-navhard/acceptance.json) · [v1 TUNE](../results/projection/projection-v1-tune/acceptance.json) |
| 因果时间集成 | 两版主种子 NAVTEST 均为 12,146，分别有 2,106、5,881、4,159 个场景可用 0、1、2 条更早计划。v2.2 的位姿集成和固定行程时钟集成相对 RL 分别 +3.443 [3.131, 3.722]、+3.932 [3.710, 4.119]，LOW 分别领先 +1.743、+1.254。在 v1.1 两集成分别较 RL −0.793、−0.116。等权同绝对时刻叠加借鉴 Zhao 等，原方法使用指数时间权重。 | [v1](../results/temporal/temporal-v1-test/acceptance.json) · [v2](../results/temporal/temporal-v2-test/acceptance.json) · [与 LOW 的匹配对照](../results/temporal/comparison-with-projection.json) · [Zhao 等 §IV-A](https://arxiv.org/html/2304.13705#S4.SS1) |
| 原生 10 Hz 敏感性 | 每版 12,146。5 秒双向几何支持 11,568。v1.1 几何 +1.836、时间律 +0.701，v2.2 几何 +1.227、时间律 −4.842。几何相对 2 Hz 五秒扩展的变化分别 +0.022 [−0.017, 0.063]、+0.010 [−0.025, 0.049]，时间律为等量反向变化。 | [v1](../results/dense/dense-v1-test/acceptance.json) · [v2](../results/dense/dense-v2-test/acceptance.json) |
| 公开权重原始 RGB 重放 | DSW 16 个 NAVTEST 场景分属 16 sessions，两套规划权重的 32 条轨迹、处理后输入签名、生成与关闭 token 和初始动作噪声均逐项等于归档。Torch 2.8.0／CUDA ABI 12.9／PPU-ZW810E。两套权重常驻时，预热后中位延迟为预处理 0.512 秒、只运行 RL 2.152 秒、共享前缀双规划权重 2.402 秒，配对增量中位数 0.324 秒。 | [重放验收和逐例文件](../results/replay/public-navtest-16/acceptance.json) |
| 独立文本限幅 | TUNE 17,475，7,600 命中，文本限幅相对未限幅锚定 ePDMS −2.150 [−2.341, −1.928]，NC 无变化，EC −21.201。NAVHARD 5,912／225 组，1,770 命中，文本限幅 −0.582 [−0.923, −0.264]，相对等速箱随机 −0.026 [−0.271, 0.253]，EC −12.579。逐场景 NC 有 7 个变差、0 个变好，其中 5 个由 1 变 0。独立证据支持保留未限幅锚定方案，补充结果在附录独立汇报。 | [冻结规则和词义审计](yield-clock.md) · [TUNE](../results/yield-clock/yield-v2-tune/acceptance.json) · [NAVHARD](../results/yield-clock/yield-v2-navhard/acceptance.json) |

原始输入定位与评分入口见 [配对加载器](../src/inputs_v1.py)、[v1 评分](../src/score_v1.py)、[投影](../src/projection/score_main.py)、[时间集成](../src/temporal/score_temporal.py)、[10 Hz](../src/dense/score_dense.py)、[公开权重重放](../src/replay/navtest_replay.py) 和 [文本限幅评测](../src/yield_clock/score_yield.py)。Alpamayo 1.5／Edge 的 TUNE 各 8 条通过 DSW 官方原始分项精确复算。正式跨模型扩展另由 Edge 路线处理，双模型 5 秒密集支持只适用于 Qwen 缓存。[Alpamayo 冒烟](../results/dsw-smoke-alpa/acceptance.json)

## 保留的 DLC 队列工作

| 任务短名 | 04:35 状态 | 验收目标 |
|---|---|---|
| `projection-v2-tune` | `QUEUED` | [全 TUNE](../results/projection/projection-v2-tune/acceptance.json)，17,475 场景 |
| `yield-v1-test` | `QUEUED` | [探索性 v1 NAVTEST](../results/yield-clock/yield-v1-test/acceptance.json)，12,146 场景 |
| `yield-v2-test` | `QUEUED` | [探索性 v2 NAVTEST](../results/yield-clock/yield-v2-test/acceptance.json)，12,146 场景 |

同一已授权 DLC `dlcapsaa397jh5ti` 在运行 `hug81-clock-a1`。04:34:27 HUGSIM 进度为 178/243，监控估计尚需约 10 分钟。当前 GPU 任务占 64 核，等优先级的下一项 GPU 任务保留 64 核，余下 47 核暂时无法满足这三个 CPU 任务的 56～68 核请求。队列、活动任务和已有 watcher 保持原样。现有 watcher 一直写入 [进度日志](../logs/yield-projection-watch.jsonl)。

恢复后从同一任务包查询原任务，检查成功进程与预定样本分母两项，再读各 `acceptance.json`。已有 watcher 若还在更新，可直接读取日志。需要前台守候时执行以下命令。

```bash
cd /mnt/workspace/ICML-Drive-Composition/1202-factorial-policy
python3 -B src/infra/pool_tasks.py status projection-v2-tune yield-v1-test yield-v2-test
python3 -B src/infra/pool_tasks.py watch --poll-seconds 25 --timeout-seconds 10800 \
  projection-v2-tune yield-v1-test yield-v2-test
```

探索性 NAVTEST 用已冻结规则核对碰撞进入与避免数，并可用 `results/collision-cases/matched.json` 关联部署前发现的九个变化场景。主要独立反证已完成，TUNE 和 NAVHARD 的结论与先前暴露的 TEST 保持各自适用范围。
