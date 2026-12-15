# 第三批第一阶段运行与复核

2026-11-28 在用户指定的 DLC dlcecowzv1nijwr0 完成配对表征采集。DSW 先跑等长和不等长两个样本。DLC 验收以 16 张卡重复这两个对照并逐元素比较。随后 16 个工作进程各绑定一张卡，每卡常驻一份模型，按场景分片，原文、校正文同行。每个位置取最后一个语言 block 的 2560 维残差。推理复用原生闭合回放，三个动作种子的已有回执用于入组。主分析每组用完整成员，按日志留一的结果放在同组附录。节点保持在公共计算池。

| 环节 | 复核入口 |
| --- | --- |
| 第二批源文件、组成员、输入摘要及重放 token | [manifest.json](work/manifest.json) |
| 云端 JobId | [云端查询回执](work/node-check/RESULT.json) |
| DSW 两对验证 | [DSW 回执](work/dsw/acceptance.json) |
| DLC 16 卡一致性 | [逐卡误差](work/gate/acceptance.json) |
| 正式采集 | [156 对及 16 个诊断场景回执](work/formal/acceptance.json) |
| 独立复核 | [32 组直接 SVD 复算与报告验证](work/validation.json) |
| 结果 | [正式 HTML 报告](../doc/work-output/1128-batch3-rl-representation-analysis/index.html) |

制图使用任务包内的 Python 依赖目录，含 scikit-learn 1.6.1、umap-learn 0.5.9.post2、pynndescent 0.5.13 和 matplotlib 3.10.3。实际版本见 [embedding-config.json](work/analysis/embedding-config.json)。从本任务包目录复算 CPU 结果与图表。

~~~bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -B code/analyze.py
PYTHONPATH="$PWD/work/deps" NUMBA_CACHE_DIR="$PWD/work/cache/numba" \
  MPLCONFIGDIR="$PWD/work/cache/matplotlib" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python -B code/figures.py
python -B code/report.py
~~~

全组的前 10 轴、均值差向量和场景成员在 work/analysis/group-各组对数.npz。向量全集、逐场景投影、各组随机抽样与置换清单、绘图坐标均在 work/analysis/。完整层号、正文和末端位置，以及两个回放侧的索引定义见 [PLAN](PLAN.md)。

计算池组名为 qwen1128-b3。第一次公共监控在正式作业运行中收到其他节点的陈旧心跳等全池告警，返回了 ATTENTION_REQUIRED。两个本组队列任务随后均在指定节点正常退出，CPU 分析依据本组的正式采集回执启动。

## 第二阶段 · 第 16–31 层采集与跨层分析

第二阶段仍使用 dlcecowzv1nijwr0，计算池组名为 qwen1128-b3-p2。沿用第一阶段清单、模型环境、token 回放及 16 卡分片。语言 block 的输出在一次回放内同时读取。验收会逐对重核第一阶段第 31 层的主分析与诊断表征，并用同一套代码复算每层的组内统计。跨层比较使用能量、同向率与余弦的配置排序，并检查各筛选路径的效应方向。

[第 16–31 层采集回执](phase2/work/formal/acceptance.json) · [跨层表格](phase2/work/analysis/layer-metrics.tsv) · [跨层细表](phase2/work/analysis/trends.json) · [独立复核](phase2/work/validation.json) · [合并报告](../doc/work-output/1128-batch3-rl-representation-analysis/index.html#phase2)

CPU 复算命令从任务包目录执行。

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B phase2/code/layers.py
OPENBLAS_NUM_THREADS=1 python -B phase2/code/trends.py
PYTHONPATH="$PWD/work/deps" NUMBA_CACHE_DIR="$PWD/work/cache/numba" \
  MPLCONFIGDIR="$PWD/work/cache/matplotlib" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python -B phase2/code/plot_layers.py
python -B phase2/code/publish.py
OPENBLAS_NUM_THREADS=2 python -B phase2/code/validate.py
~~~

合并时取第一阶段原始 HTML 作为底稿，归档在 phase2/work/phase1-report-source.html。底稿的 SHA-256 与第一阶段回执对应，合并后报告的哈希由第二阶段回执记录。

正式报告内嵌两阶段的全部图和 512 个配置的 TSV。下载 index.html 后可直接离线查看。发布脚本使用任务包依赖目录里的 resvg-py 0.2.6 将 SVG 渲染成 2400 像素宽的无损 WebP。原始 SVG 和复核数据在项目工作区。验收会单独复制 HTML，逐张解码内嵌图并检查 TSV。
