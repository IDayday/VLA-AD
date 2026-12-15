# 两规划家族压力板运行入口

冻结清单为 73 个原有重建，16 个开发、57 个确认。确认中 43 个重建没有进入上一轮 1.5 板。原 Qwen 每场的八条动作与六世界原生逐项结果原样复用。每场新增两个 1.5 直接解码样本，仅需新增 12 次原生 HUG 评分，共 876 个新增目标，另计准备、渲染检查与完整几何对照。主目标及 10% 最低实用量级在读取新增模型结果前确定。[预先冻结的科学方案](interface-nuscenes-cross-freeze.md) · [清单](../inputs/nuscenes/cross-hug/roster.json)

HUG 原始三路 RGB 分别是正前、左前和右前。1.5 的第四个前向窄视场由真实正前图按现有 HUG 标定裁取。Qwen 读四次半秒间隔历史；1.5 的四个短时请求在 4 Hz 渲染源中映射至三个不同曝光，其中两个请求落在同一真实时刻。新名单只有 6 个 case ID 与旧补图逐一相符，其他 67 个只补原生 −250 毫秒时刻，连同重绘当前三图做原图逐像素对照。物体脚本、自车状态、导航语义和未来干预对齐，各模型原生输入张量不同。1.5 权重由既有只读挂载封装访问团队的 `/mnt/LLM_weight/nvidia/Alpamayo-1.5-10B`，相机和编码组件复用前次冻结入口。

已用 CPU 对现有已补图的开发样例 `m-6a345838e9a3-middle` 调通 SDK，实际录像时刻为 2.25、2.50、2.50、2.75 秒，四个逻辑视场各四图，自车历史 XYZ 为 1×1×16×3，旋转为 1×1×16×3×3，导航为向左，与 Qwen 采用的同一 HUG 指令一致。该检查没有解码新 1.5 候选。[CPU 输入回执](../results/nuscenes/cross-hug/cpu/m-6a345838e9a3-middle.json)

同时用该 case 之前的、同一历史原生 1.5 轨迹独立走通公共低层控制入口，得到 16×2 控制、17×5 实行状态以及 6×17×7 的对应未来交通框。这里仅复核输入输出与时标，没有把旧轨迹记成本轮新增解码。[公共控制器接口回执](../results/nuscenes/cross-hug/cpu-controller-contract.json)

在有明确单卡授权的工程节点上运行同一开发样例即可验收真实路径。第一个命令会复用已有补帧；要同时验证新增重绘，在开发清单中选 `old_supplement=false` 的固定条目。构建新的双世界补图时沿用已验证的 HUG 引擎复位与像素核对逻辑。下面后两条需要实际加速器，结果由各阶段回执判定。

```bash
bash src/nuscenes/cross_hug.sh render --split development --id m-6a345838e9a3-middle
bash src/nuscenes/cross_hug.sh preflight --split development --id m-6a345838e9a3-middle
bash src/nuscenes/cross_hug.sh infer --split development --id m-6a345838e9a3-middle
bash src/nuscenes/cross_hug.sh evaluate --split development --id m-6a345838e9a3-middle
```

在已授权并显式绑定的公共池 16 卡节点运行以下两种任务，各 rank 复用本卡常驻模型。原 HUG 菜单的穷举文件仅在最后汇总时读取。确认的原生结果打开前，先以全部 16 个开发重建产生固定槽选择回执，再比较 57 个确认。原生标签与全几何不合都保留，不用失败案例补样。

```bash
python -B src/nuscenes/cross_node.py development
python -B src/nuscenes/cross_report.py development
python -B src/nuscenes/cross_node.py confirmation
python -B src/nuscenes/cross_report.py confirmation
```

[补渲染、双模型输入核查、原生两轨与六世界评分程序](../src/nuscenes/cross_hug.py) · [DLC 分片入口](../src/nuscenes/cross_node.py) · [逐重建收益与区间](../src/nuscenes/cross_report.py)
