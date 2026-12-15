# AlpaSim 875 零样本交接

已接入官方 ReCogDrive-2B-IL 驾驶器及新动作头。两臂使用原 NuRec 26.01 的 875 场景、V5 导航、控制器和官方 Evaluator，正式配对需在当前 SDK 2.0 环境复跑。

| 事项 | 验收 |
| --- | --- |
| 场景与导航 | 875 个 USDZ 尺寸、875 条 V5 路线、875 个原始遮罩 bank 均核对，共约 1.696 TB。[静态核对](../evidence/zero_alpa/static.json) |
| 历史 IL | 875 × 3 共 2,625 回合。Scene Score 0.370531，责任事件距离 0.241505 km，SDK 2.2。[官方评分器归档](../evidence/zero_alpa/static.json) |
| DSW NAVTRAIN | 原 IL 与新头使用的 2800×1536 VLM 隐状态逐元素相同。IL 同种子重放一致。两臂均输出 8 个 0.5 s 间隔位姿。[验收记录](../evidence/zero_alpa/navtrain-driver-fixture.json) |
| 启动配置与模型接口 | 原程序生成了 199 步、单前视、原 Controller 的静态 staging。三类部署接口均在 NAVTRAIN 前缀上验证输出时间轴。[配置验收](../evidence/zero_alpa/staging-fixture.json) · [部署接口验收](../evidence/zero_alpa/deploy-contract-smoke.json) |
| 当前 DLC | 授权节点用 0 GPU/2 CPU 核出 Torch 2.8.0、CUDA ABI 12.9、Python 3.12.3。二进制、权重、导航和数据路径可读。[节点检查](../evidence/zero_alpa/dlc-static.json) |
| 渲染入口 | DSW 单 PPU 可导入同一 SDK 2.0 NuRec 26.10 renderer CLI。其他自有 SDK 2.0 节点已用该覆盖跑完 875 场景，当前节点仍待实景 gate。[DSW CLI](../evidence/zero_alpa/dsw-renderer-help.log) · [历史验收](/mnt/workspace/Qwen-Drive/1126-batch1-baseline/work/sdk20-rerun/accepted/alpasim/acceptance.json) |

| 历史种子 | Scene Score（0–1） | 责任事件距离（km） |
| --- | ---: | ---: |
| 20261121 | 0.367710 | 0.237141 |
| 20261122 | 0.374409 | 0.243734 |
| 20261123 | 0.369473 | 0.243639 |
| 三种子均值 | 0.370531 | 0.241505 |

原协议使用 199 步、100 ms 控制步、2.2 s 记录预热、V5 记录导航和 camera_front_wide_120fov。两臂读取摄像时刻及其之前 1.5 s 的四个位姿、摄像时刻的线速度与加速度以及官方路线命令。决策种子为 session seed 加零基推理序号。动作头接受原配置及封存的 public、transport、clean JSON。40×0.1 s 每五点取一，8×0.5 s 直接提交。原 IL 使用完整 DDIM 和原驾驶器，新头沿用原驾驶器及同一 InternVL 前缀。两臂共用 renderer、物理和 Controller。

DLC 只读检查隐藏 GPU，tiny-cuda-nn 在读取设备 capability 时退出。独立 ldd 缺少 PyTorch 进程内先加载的库。DSW 可见单 PPU 后 renderer CLI 导入通过。正式运行另需当前 DLC 实景原生算子与驾驶闭环验收。原项目的代码、二进制、数据及遮罩均只读。

历史 IL 墙钟中位 112.8 s、P90 129.9 s、最大 269.3 s，累计 84.75 lane 小时。照同等吞吐估两臂 16 路约 10.6 小时，另计启动、I/O、复核与失败重试。正式两臂共 5,250 回合。 [全量布局](../evidence/zero_alpa/layout-16.json)

## 启动

模型冻结后，在任务包根目录运行。第三条需当前同节点、同模型的双臂 gate 通行回执。

```bash
plan="$PWD/cache/zero_alpa-formal/plan.json"
python -B src/zero_alpa_protocol.py freeze --model /absolute/frozen-model.json --output "$plan"

python -B src/zero_alpa_run.py run --runner dsw --scope single --devices 0 \
  --plan "$plan" --output "$PWD/cache/zero_alpa-formal/single"

cards=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
python -B src/zero_alpa_run.py run --runner dlc --scope gate --devices "$cards" \
  --plan "$plan" --output "$PWD/cache/zero_alpa-formal/gate"

python -B src/zero_alpa_run.py run --runner dlc --scope full --devices "$cards" \
  --plan "$plan" --gate "$PWD/cache/zero_alpa-formal/gate/VERIFIED.json" \
  --output "$PWD/cache/zero_alpa-formal/full"
```

验收核查全量 clip、种子、ASL 原始 session seed、RPC 版本及提交轨迹时间戳，并沿用原 Evaluator 汇总。既有实验在字节一致的渲染请求下观察到像素微差，因此保留首帧观测的独立指纹和实际 ASL。当前仅执行静态检查、NAVTRAIN fixture，以及一次授权的 DLC 零 GPU 环境检查。
