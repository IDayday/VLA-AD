# NavSafe-∞ 在团队 PPU 配置上的零样本配对评测

2026-12-02 16:12 UTC 在本项目第一条闭环成绩生成前登记。项目负责人确认本阶段使用现有 PPU，并指出 zhangt 的历史运行。该运行在 280 个场景上安排原生 IL、原生 RL 及两个修复对手，1,120 个策略/场景组合中有 1,119 个有效分。对应 IL 基线 280/280、Driving Score 47.683。一个 RL 事件不满足作者计分条件，历史报告保留缺失。这里只复用场景、仿真和原生 IL 入口；两种修复算法及其权重均不进入本项目候选。[最终汇总](</mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation/dlc_deployment/final_results.md>) · [原始配对表](</mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation/dlc_deployment/final_paired_scenes.csv>)

**待评价策略。** 第一骨干冻结等秩头 `primary-s2`、同预算单阈头 `matched-control-s2`、团队入口的公开原生 `il-base`。280 场按团队重复性最高的 S0 设 `eval_seed=0`，每次策略只看当前前视 RGB、四个可见后轴姿态、导航和动力学状态。每个合格场景都按真实动作闭环执行，记录完整8×3物理输出和输入指纹。同一场景两个以上策略的首个非空观测核对像素、运动状态、指令、场景、帧和种子。比较每对策略共有的可计分场景，并报告每臂的总数、因何不可计分、有效驾驶分、成功数、对象可见性未核实数与训练数据零使用声明。不得用历史 IL 的 47.683 代替本项目配对重跑。

**协议。**团队 `ppu_experimental` 渲染、对象编辑、交通控制和原生事件计分沿用原部署，`semi_reactive`、LQR、`execution_mode=controller`、8帧自车重放、10 Hz、每5帧重规划、最多1,200帧/120秒、碰撞终止、完整分辨率，不改基准事件。有利于复核的对照为一条原场景 `0027991369e05ab2` 和一条带编辑的 `0057ce5b81c35a81`，其历史原生IL结果已存在。先验传感器与接口的小门不用于选权重。PPU端不同于作者的NRE 26.04 渲染，论文及报告均指明实际配置；三种冻结模型不接受该外域的梯度、早停、选模或控制器调参。委托路标以大于50并比自身基线提升至少3个绝对点判断，另给相对同预算强对照的差和同场配对区间。当前PPU配置的结论只适用于所测协议。[团队改动说明](</mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation/EXPERIMENTAL_PPU_BEHAVIOR.md>) · [本项目冻结权重](../weights/frozen-primary-v1/models.json)

## 机器冻结与终评编排

固定主臂 `primary-s2`，同预算对照 `matched-control-s2`，原生 IL 只使用历史入口的 Base_only 模式。冻结记录私有 PPU 引擎与事件评分源码、原始配方、280 项场景输入 SHA、实际策略和渲染器 checkpoint SHA，以及两台已登记节点各 16 张 PPU-ZW810E 的资源合同。每次正式运行从既有私有挂载入口调用原始仿真和计分。两台节点各自通过物理卡预检，同卡依次完成一个场景的三臂。记录每个真实策略调用的 8×3 float32 原始轨迹，重算轨迹 SHA，并要求三臂从首次画面到第一个受政策控制帧的像素、历史、当前状态、帧号、事件场景与 S0 逐值一致。

真实多卡门固定 16 个场景，各物理卡一个，包含 8 个编辑和 8 个未编辑场，以及两个指定场景。其记录写入正式根，通过完整源 SHA 与配方验收后自动计入 280。DSW 技术回执中的早期日志用于验证复现，不作为缺少当前版本 8×3 轨迹数据的正式行。主运行把 280 个场景分到八个各 35 场的任务，在编辑和事件类型内交错。两台授权节点可领取不同任务，卡内动态领取未完成场景。合法计分与官方不可计分结果均不可覆盖。只有明确基础设施失败且不存在任何真实终局或官方事件结果的尝试能在同源条件下归档重跑，每臂最多两次。其他未验收结果保留并阻塞正式报告。

在任务包目录运行，用户负责调度。首个 `freeze` 为 CPU 操作。两台正式节点均须已按项目通常方式授权和接入。此处不提交作业。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=/usr/local/bin/python

"$PY" -B src/navsafe_team_final.py freeze \
  --callback-evidence runtime/navsafe_senior_ppu/runs/dsw-primary-002799-v3

# 真实 gate，申请16 PPU，统一回执后再释放八个分片依赖。
"$PY" -B src/node.py run "$PY" -B src/navsafe_team_final.py gate

# 每个 shard 值提交为独立任务，每任务申请16 PPU，两个授权节点并行领取。
"$PY" -B src/node.py run "$PY" -B src/navsafe_team_final.py shard --shard 0
# 同命令替换 --shard 1、2、3、4、5、6、7。

# 八份完整分片齐后，CPU 核验并发布。
"$PY" -B src/navsafe_team_final.py aggregate
# 只核对未解决分母，无正式点值。
"$PY" -B src/navsafe_team_final.py aggregate --diagnostic
```

建议单个 16 卡任务预留约 128–176 vCPU 与至少 192 GiB 主机内存。历史 IL 测得单臂合计 21.65 卡小时。若三臂成本近似，两节点各 16 卡的理想执行合计约 2.0 小时，真实尾部与共享读盘以多卡门回执为准。16 场门与正式任务共享成本和输出。

仅在 280 场、840 个三臂终局齐全、无未解析拒绝时发布正式回执。每臂单列有效计分、官方事件不可计分、拒绝、缺失、成功和未核实对象可见性的分母，以及编辑分层和事件类型。主臂分别与两条基线使用共同可计分场的配对差，提供按源录制成簇与按事件类型分层的重抽区间。`>50` 和对每条基线的 `≥3` 配对提升分别记录。历史 IL 47.683 只作为独立来源说明。 [正式入口](../src/navsafe_team_final.py) · [CPU 工程验收](../records/navsafe_team_final_cpu_gate_v2.json)
