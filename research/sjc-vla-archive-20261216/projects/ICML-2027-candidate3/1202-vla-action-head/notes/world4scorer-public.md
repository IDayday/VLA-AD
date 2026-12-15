# World4Scorer 公开模型的惯性复验

复验使用作者发布的 World4Scorer NAVSIM epoch-23、seed 3、35,520,926 参数。模型使用 DINOv2 图像编码和动力学状态。本实验用于独立模型上的惯性和有限观测窗机制对照。论文表格将它列为外部相机模型。作者报告 NAVTEST ePDMS 91.4 和惯性重排后 93.0；这两数属于公开来源。我们在本地独立官方评分所有 12,146 个 NAVTEST 请求。[发布代码](https://github.com/World4Scorer/World4Scorer/tree/7814310e0bd65c6e21f06b81eedfec2ac9a06aa9) · [发布权重](https://huggingface.co/pei2333/World4Scorer/blob/main/weights/w4s_navsim_ep23.ckpt)

唯一下载的权重为 `w4s_navsim_ep23.ckpt`，经 `net-run senior` 落盘 242,341,096 字节，SHA-256 为 `22604f83dda8a2bd2dd05356fca8457f0c7dc78439f47db396e5c85d74971a44`。DINOv2 reg4 safetensors 复用师兄 DrivoR 目录，88,245,200 字节，SHA-256 与作者附录一致。未使用 future bank 或训练样本目标。项目原 World4Scorer 对照与本次独立外部模型输出各留原身份。[资产实测](../evidence/world4scorer-public/assets.json)

## 原版推理与五臂

原作者推理读取同一时刻的 F0、B0、L0、R0 四相机及该时刻的 ego 状态。模型 `full_history_status=false`，早期请求的历史动作可用该槽四视图、速度、加速度和导航指令完整复算。各槽位置先在自己的局部后轴原点归零。正式用官方测试数据迭代顺序，无洗牌切成 32 个样本的批次，按整批分到 16 个 rank，保留最后 18 个样本的批形，FP32。每个请求的四槽从该请求中解码。任何历史槽缺一个必要相机时，惯性只沿仍连续可见的历史后缀重算。

固定作者 v2 权重 `(10, 13, 6, 14, 15, 2.1)`，顺序为 NC、DAC、DDC、TTC、EP、Comfort。每次按原 64 候选顺序保留原分和六项 logits，首个最大值解平分。原动作是 8×0.5 秒；官方执行轨迹含起始状态并按 0.1 秒计算 41 步。带惯性的各臂在基础分上加 `log(.01+.99*EC)`，λ=1。

| 政策 | 参考来源 |
|---|---|
| base | 当前原模型基分最高动作 |
| online | 原作者按同日志原生邻接、原时钟递推上一条已经发令的动作 |
| window-1 | 当前 AgentInput 的上一槽重新运行本模型，以该槽基础发令作参考 |
| window-2 | 上两槽独立重放，以较早槽基础发令起步，重排一次后为当前作参考 |
| window-3 | 以当前可见最早槽基础发令起步，在全部四槽内递推并于下请求重置 |

标准窗口只用请求本身的四槽、局部 SE(2) 和固定 0.5 秒节拍。原始时间戳、来源与 metric cache 分别用于对照核验、原作者线上时序和最后官方评分。标准窗口的 K64 逐槽重新编码计算。缺参考的 EC 整行均为真。

## 验收与复现

DSW 四个真请求的当前候选、六项 logits、基础分与选轨，与原 `PoolDumpModule.predict_step` 逐元素相同。独立按原类重新读取 16 个单槽，所有四槽对应结果逐元素相同。原 reranker 的 base/online 选择覆盖四条，原生两行执行与整组采样最大误差为零。[当前输出核对](../cache/world4scorer-public/fixture/PASS.json) · [历史发令核对](../evidence/world4scorer-public/independent-slot-fixture.json) · [原重排核对](../cache/world4scorer-public/fixture/predictions/PASS.json)

用四个真请求的实际 metric cache 运行作者未改的 `simulate_candidates.py`。256 个候选的 41×11 执行状态全部逐元素精确，计时与原记录类别精确。该单卡检查只读当前场景的真实缓存，用于物理回放验收。[官方独立模拟验收](../evidence/world4scorer-public/independent-native-simulation-fixture.json)

工程门固定 128 个不同真实 NAVTEST 请求，四个 32 样本批次在 16 卡上四次复现。CPU 门逐条与原 reranker 的 0/1 两臂判断核对，通过后原队列自动登记全量推理、轨迹选择、v2.2 原生打分、附加 v1.1。v1.1 评分使用同一 v2 权重下已产生的动作。安装位置、冻结权重、批形和成员保留于回执。聚类单位为源录制，所有五臂及窗口相对在线配对区间事先固定。[16 卡提交](../evidence/world4scorer-public/gate-queue.json) · [官方 release 代码入口](../src/world4scorer_public.py) · [原生执行与重排](../src/world4scorer_public_control.py) · [自动提交入口](../src/world4scorer_public_queue.py)

16 卡发射阶段已通过，4 个相同批次在不同设备上预测逐元素相同。首次 CPU 原作者 CLI 对照到达父进程导入时报 `KeyError: 'navsim'`，此前的原生追踪工作运行在已经导入 devkit 的子进程。独立 r1 仅在父进程预导入固定 v2.2 的原版环境，重复同一原 reranker 检查。所有首个任务、失败结点与新依赖均保存。[原发射验收](../cache/world4scorer-public/gate/PASS.json) · [独立 r1 提交](../evidence/c3-1202-world4scorer-16gate-replay-r1-submission.json)

## 64 个初始动作的有限窗口复验

附加 CPU 诊断依赖同一冻结发令结果。只纳入四个完整四视槽、原作者在线链存在三条边、链的四帧身份与请求内四槽逐一吻合的样本。记录四槽内分别重新发出的全部 64 命令与基础分、独立请求所给同帧 K64、每条边完整 64×64 的标准局部 EC 和作者原生在线 EC。每条原生在线边须复现实际发令。在每条边计算所有可能上一动作到新动作的 64 元转移，在三个时间步分别汇报最老槽所有初态归一、固定基分首选相对原在线的准确率；另固定当前端点，用最后 1／2／3 条边复验。槽号相同按原索引判定。物理动作相同按八个路径点的 x、y 与环绕航向计算，容差 (10^{-6}) 米或弧度。

可认证的契约要求全部四槽候选与分逐元素精确，三边原生间隔均为五步且局部与作者原生 EC 逐位精确。在这个集合中验证两种 64 元转移完全相同；全初态归一后必须与独立在线实轨一致。其余样本保留经验统计。四个 DSW 样本有一条完整链，局部与原生三边的全部 EC 位精确，独立原生调用抽检 1,536 位精确。该链在第二步已归一。128 门与全量诊断单独登记，五臂原生评分可独立执行。[诊断公式与逐条回执](../src/world4scorer_public_mechanism.py) · [真实四行样例](../evidence/world4scorer-public/mechanism-fixture.json) · [独立 CPU 门](../evidence/world4scorer-public/mechanism-gate-queue.json)
