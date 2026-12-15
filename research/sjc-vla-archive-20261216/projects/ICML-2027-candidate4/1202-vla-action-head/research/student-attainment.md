# 一次规划中，学生实际上沿教师方向走了多远

这项诊断只使用 `onpolicy-main-16384-packed` 的 **1,532 个 TRAIN_VALID 场景，13 个 recording sessions**。这 13 个完整 session 在优化前留出，与 14,852 条 TRAIN_FIT 全部不相交。冻结原点、教师菜单与每个学生都使用该场景的同一图像 token、mask、自车历史和动力状态。研究对象是学生单次直接输出在同一状态的原生四秒收益。数据不支持推断闭环恢复、同道路录制以外的泛化或部署时在线择优。[研究假设](local-return-contract.md) · [冻结原始面板](../runtime/onpolicy-main-16384-packed/complete.json)

## 学生、教师和反事实

默认两种优化种子的七臂为 `endpoint`、`partial(.5)`、`all_best`、`half_target`、`wrong_half`、`weighted` 和 `native_levels`，另加共同冻结原点 `reversal-s1`。对每个 checkpoint 核对真实优化步数、配置、源码、起点、训练 token 和面板 SHA。教师复用原始动作槽、float32 `q = 0.5*v1 + 0.5*v2`、有效对称正负候选、`1e-7` 并列阈值，以及候选中 φ 到原点最近的 tie-break。TRAIN_FIT 仅用于核对重建是否能复现每个运行回执的选中中心比例及平均选中收益，未重拟合任何头。TRAIN_VALID 只借原始菜单几何重建其同信息可用槽。教师选择用 TRAIN_VALID 的已有原生 q 事后重建。TRAIN_VALID 原训练掩码全为零。

`half_target` 保存原先选中的母端点及真正进入蒸馏的较近动作。`wrong_half` 保留实际训练的异轴选择逻辑，同时另构造等幅诊断异轴。`weighted` 的训练目标是各动作 imitation loss 的软权重期望，无法归结为一个命令。为分析方向，将冻结 softmax 权重作用在物理控制上，复算一个明确标记的控制质心，同时保留名义最佳原生动作。`native_levels` 的点教师是其 imitation 分量，原生分层约束另外施加，不把点教师解释为完整目标。[训练实现](../src/local_return_train.py) · [原始配方](../config/local-return-grid.json)

每个学生跟随 `continuous_policy.DrivingPolicy.from_features` 的实际 CPU 单次执行路径。从控制层单独捕获八步 pre-tanh 控制，以原 `DirectActor.integrate` 对实际轨迹逐值复算。CPU 与原菜单准备设备一致。GPU bfloat16 的部署数值可能有微差，本诊断没有以 GPU 数值替换原点。每场保存初始输出、各学生实际输出、重建点教师、已测同轴半步、精确物理半步、等幅异轴半步、按实际 β 投影的同轴反事实、母端点和名义最佳动作。已测菜单没有 `.25` 单位或加权质心半步时，以 `half_supported_slots=-1` 标出并原生新评精确物理半步。异轴沿训练预定转置方向，以物理控制 RMS 等幅，记录约束裁剪与相对幅度误差。等幅分析要求 2% 内且另报全体。

## 如何否证

在 φ 和物理控制空间分别计算 `d = 教师−中心`、`s = 学生−中心`、`β = (s·d)/(d·d)` 和正交残差 `‖s−βd‖`。φ 沿用 `direct_actor.coordinates`。物理控制先映射 `tanh` 到加速度和可调曲率，分别以 `1 m/s²`、`0.025 m⁻¹` 归一，然后在八步计算 RMS。分别报告 `β≤0`、`(0,.25]`、`(.25,.75]`、`(.75,1.25]`、`>1.25`，及教师位移近零的分母。若学生虽有收益、却未沿教师方向走，或正交偏离超过自身位移的一半，应分别验收，不能以直观半步改善解释结果。若 `β∈[0,1]`，再原生评分一次 `中心+βd`，比较与真实学生的差；超界 β 钳制，仅作标明的对照。

每个场景以同一官方缓存对真实初始输出和真实学生输出**逐条执行 singleton**，两版对每条实际输出的分项都保留。新造反事实走已核验过的 singleton-equivalent 批量链路。四场门逐条核全部反事实。v1 用 `score`，v2 用单阶段 `score_no_ec`，并报告等权平均。重新评出的原点必须与冻结原点的两版 q 一致。按每场实际原生增量验证这些冻结预测：端点、原生半步与端点等权混合、等幅异轴与端点混合、实际输出物理半步、端点增量乘 .5、经验 β 控制分布和经验 β φ 分布。

cross-fit 使用预定种子 `270760` 哈希排序 recording sessions 后五折轮转。每个目标折的相邻折专门校准绝对残差带，剩下三折估计各臂 β 分布后用 `0/.5/1` 三点线性插值。经验 β 小于 0 或大于 1 时钳制并记数，该插值不外推。独立校准折用绝对残差的经验高分位，实际覆盖在保留折检验；相关驾车场景不支持逐行独立的标称保证。预测误差保留 MAE、P90、RMSE、偏差、`Σ|误差|/Σ|真实增量|`、相关和带并列的符号一致率。报告场景、录制与非退化/大正交子组分母，按同一场景跨方法比较教师排序与实际收益。辅助匹配以端点增量差 ≤.05、教师及学生 φ 位移长短比均 ≥.8 为固定阈值。记录按 folding 控制端点收益、教师长度、学生活动长度后的残差相关。学生活动长度是事后量，只用于机制诊断。四场短门中的校准结果无统计解释。

若半步混合在命令层可靠，学生层仍可能完全失败。只有真正保持方向且对真实学生收益具有留出预测力，才支持预期收益解释。有限菜单内的教师优胜、同初态重放中的学生改善和外部泛化需要各自证据。

## DLC 命令

从当前任务目录运行。CPU 即可，GPU 无需分配。两版评分可在准备就绪后并行，每版 32 CPU worker。保留真实完成回执，供分析拒收缺失候选。其他版本或小样本沿用不同输出目录。

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -B src/student_attainment.py prepare --output runtime/student-attainment-main
python3 -B src/student_attainment.py score --input runtime/student-attainment-main \
  --protocol v1 --workers 32 --output runtime/student-attainment-main-v1
python3 -B src/student_attainment.py score --input runtime/student-attainment-main \
  --protocol v2 --workers 32 --output runtime/student-attainment-main-v2
python3 -B src/student_attainment_analysis.py --input runtime/student-attainment-main \
  --v1 runtime/student-attainment-main-v1 --v2 runtime/student-attainment-main-v2 \
  --output records/student-attainment-main
```

使用 `prepare --limit 4` 可按固定顺序取四个不同 recording sessions 并触发两版候选全部逐一验收。准备完成后 `menu.npz` 绑定初始权重、14 个学生、同输入张量 SHA、教师对照、原始控制与场景身份。每个原生结果 `scores.npz` 保留所有分项、原生动作 ID 和完成证明。`analysis.npz` 与 `complete.json` 保留逐场量、预测、校准、分母以及输入三份回执的 SHA。未读取 TUNE、TEST、NavHard 或外部闭环成绩，未提交正式队列。

## 四场技术回执

四场各来自不同 session。初始 `[8,3]` 和 `[8,2]` pre-tanh 控制与冻结值逐元素一致。56 条实际学生输出和四个冻结初始命令在每版全部逐条重算。452 个逻辑命令去重至 163 个，v1、v2 全部 163 个分别通过官方 singleton，所有分项最大绝对误差为 **0**，重评初始分也与存档逐值一致。单核 worker 用时 v1 6.48 秒，v2 18.93 秒。照四场全核验工作量外推 1,532 场约 **0.69 / 2.01 CPU 核小时**，32 CPU 理想计算约 1.3 / 3.8 分钟，另计启动、共享盘、准备和波尾。正式仅强制逐条验真实学生与中心，保留 `--verify-all` 作为全反事实校验选项。[菜单与模型回执](../runtime/student-attainment-smoke/complete.json) · [v1 回执](../runtime/student-attainment-smoke-v1/complete.json) · [v2 回执](../runtime/student-attainment-smoke-v2/complete.json) · [四场分析回执](../records/student-attainment-smoke-analysis/complete.json)
