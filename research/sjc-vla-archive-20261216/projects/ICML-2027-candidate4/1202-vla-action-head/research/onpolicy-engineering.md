# 固定策略的一次决策原生反馈面板

主生成头为 `runs/raw-mechanism-v1/reversal-s1/weights.pt`。`ordinary-s2/weights.pt` 仅作 transfer 检验。两头读取本项目的 `runtime/corpus-raw/TRAIN`。每场从相同的原始视觉 token、mask 和自车状态跑一次冻结 `DrivingPolicy.from_features`，在控制层捕获八步各两个 pre-tanh 输出。使用同一设备和 `DirectActor.integrate` 复算中心。误差超过 `1e-6` 时终止。菜单是在该同一观测、历史和动力学状态下提交的独立单次四秒计划。原生评分用同一场缓存，每条候选独立仿真。[菜单与反馈实现](../src/onpolicy_panel.py) · [控制与几何实现](../src/onpolicy_geometry.py)

## 冻结场景与动作

TRAIN 总体 85,813 场、130 个录制 session、1,008 个 log。按指令、速度层和绝对近端偏航率分层，层内固定种子置乱。前 1,008 场每个 log 各一场，覆盖所有录制来源。随后轮转 session 及其 logs，各 log 内轮转尚有样本的运动层。8,192 和 16,384 场是同一个固定排序的两段前缀，可通过 `--start`、`--rows` 切分，直至全量。两头使用同样的排序。分层依据全部来自已观测自车信息和录制身份。16,384 前缀每 session 中位 128 场，最小 54、最大 153。主头预先按 session 留出 `TRAIN_VALID`，它在 16,384 前缀有 1,532 场。备用头的所有行均标 `TRAIN_TRANSFER`。[场景预检](../records/onpolicy-sampler-preflight.json)

用 `u=tanh(raw)` 将控制映射到实际加速度和可调曲率分量。加速度单位为 `1 m/s²`，曲率单位为 `0.025 m⁻¹`。在这两个单位归一后的八步加权控制 RMS 中，三档绝对半径为 `0.5、1、2`，每档取正负两个方向。先尝试物理控制增量，裁到可达 `tanh` 域后用 `atanh` 给原积分器。历史曲率先验仍从同一接收状态计算。输出保留请求半径、实际半径、pre-tanh 控制、八步位置、真实 `φ` 位移、XY RMS、最大航向变化、路程和各类饱和计数。

八条开发轴用平滑 DCT 时间基生成。纵向和曲率分别有常量、早晚相反以及中段回转三类，加上两条斜向。方向在计分之前固定。另用含独立时间分量的混合控制作为留出方向，保留同样三档和双符号。其轴向空间投影残差范数比例为 `0.4933`，可由保存的 basis 精确重放。总菜单 `1+8×3×2+1×3×2+1=56`，两端为中心和 TRAIN 专家轨迹。专家只保留真实八步位姿，其控制不可用标为 NaN，仿真仍出原生反馈。[几何对照](../records/onpolicy-geometry-controls.json)

同场候选按完全相同的 float32 位姿去重，`+0/-0` 统一。保留所有原逻辑槽别名，复用同一原生得分。几何很近但数值不同的候选仍独立评分，尤其保留可能出现在门槛附近的真实差异。估计和公平训练子集单独要求有意义的位移 `φ≥1e-4`，且 XY RMS 至少 `0.02 m` 或最大航向变化至少 `0.005 rad`。只保留每个重复轨迹 ID 的首个槽位。需要正负估计时两侧都须可用。合成停车对照中，56 个逻辑槽有 22 条独立轨迹，35 个槽位与中心精确相同。[停车去重对照](../records/onpolicy-geometry-controls.json)

## 原生标签与同信息比较材料

两版分别输出官方 v1 `score`、v2 单阶段 `score_no_ec` 及各自全部分项。`score` 按场读取缓存，用已验收的 singleton-equivalent 批量评分器。正式默认每场再核验三个在唯一候选序列中均匀取的 singleton，有较少唯一候选时核验全量。`--verify-per-scene 56` 可逐条验证全菜单。实验原始 q 不进入方向、半径、几何掩码、场景身份或分层规则。

`pack` 产出 `panel.npz`，包括 `tokens`、`split`、`index`、`corpus_row`、`control[N,56,8,2]`、`control_targets`、`poses[N,56,8,3]`、`returns_by_protocol[N,56,2]`、两版分项、`returns[N,56]` 的两协议等权平均、`candidate_map` 和遮罩。`same_information_train_mask` 只有主头的 `TRAIN_FIT` 中心和两侧均有效的开发轴命令。它为所有比较器提供相同原生输入。留出组合、专家、`TRAIN_VALID` 和整个 `TRAIN_TRANSFER` 均从该训练掩码排除，保留独立指标。[打包入口](../src/onpolicy_panel.py)

`onpolicy_diagnostics.py` 仅导出材料。它按同一掩码分别提供 v1、v2、两者平均的三种比较目标。黑箱 ES 为正负回报差除以两侧实际半径之和，再沿名义方向平均，得到八步 scaled physical 控制估计。非正交轴和非光滑奖励仍属于该固定有限菜单的估计条件。回报加权蒸馏存 `exp(4·(q−qmax))` 归一权重。最佳真实动作存已仿真的候选槽，`1e-8` 分差内按最早槽位解决同分，因此同分时中心优先。另报每轴跨半径方向一致性、有效和非等分分母、两档幅度差，并单列留出组合及各内部 split。脚本不训练模型。[比较材料入口](../src/onpolicy_diagnostics.py)

## DLC 命令

从任务目录 `1202-vla-action-head` 执行。正式准备命令使用 CPU，DLC 可以并行安排两个独立评分任务，各给 32 个 CPU worker。两个 scorer 可共读一个冻结菜单，各自写新目录。由同一设备的冻结接口核对中心。若研究口径要求 GPU 上 bfloat16 autocast 的中心，使用 `--device cuda` 和独立输出，按记录的计算设备解释结果。

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B src/onpolicy_panel.py prepare --rows 16384 --head reversal-s1 --device cpu \
  --output runtime/onpolicy-reversal-16k

python3 -B src/onpolicy_panel.py score --input runtime/onpolicy-reversal-16k \
  --output runtime/onpolicy-reversal-16k-v1 --protocol v1 --workers 32 --verify-per-scene 3
python3 -B src/onpolicy_panel.py score --input runtime/onpolicy-reversal-16k \
  --output runtime/onpolicy-reversal-16k-v2 --protocol v2 --workers 32 --verify-per-scene 3

python3 -B src/onpolicy_panel.py pack --input runtime/onpolicy-reversal-16k \
  --v1 runtime/onpolicy-reversal-16k-v1 --v2 runtime/onpolicy-reversal-16k-v2 \
  --output runtime/onpolicy-reversal-16k-packed
python3 -B src/onpolicy_diagnostics.py --input runtime/onpolicy-reversal-16k-packed \
  --output records/onpolicy-reversal-16k-diagnostics
```

另以 `--head ordinary-s2` 和独立输出目录生成 transfer 版本。准备时输入的 `--rows` 和 `--start` 与主头一致即可严格对齐。它的 `TRAIN_TRANSFER` 行只导出验证诊断。扩规模时可重用相同输入行序和小清单。各阶段记录输入文件、头和菜单哈希，正式阶段自行绑定作业和输出目录。

## DSW 实测边界

主头以 4 个真实 TRAIN 场景做 CPU 冒烟，中心 4/4 逐元素一致。224 个逻辑槽降为 223 条独立轨迹。v1 和 v2 分别逐条验证全部 223 条，所有分项误差为 0。备用头对齐其中两场，回算 2/2 完全一致，每版核验 112 条候选，全部分项误差为 0。备用头输出的共同训练掩码及蒸馏权重全零，最佳动作训练目标为空。主头两份原生反馈已打包，对齐后可生成共享信息比较材料。以小样本单场批量计算、缓存和三条逐轨校验外推，16,384 场约需 v1 2.6、v2 6.8 CPU 核时。32 核理想计算约 5 与 13 分钟，另计缓存二次读取、启动和共享盘负载。正式结果还需在 DLC 测吞吐。本轮未提交正式作业。[主头打包](../records/onpolicy-smoke-packed/complete.json) · [备用头打包](../records/onpolicy-smoke-transfer-packed/complete.json) · [比较材料](../records/onpolicy-smoke-diagnostics/complete.json)
