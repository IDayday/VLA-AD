# 同图仿真监督到自然驾驶日志的零样本迁移

方案于读取本项自然日志动作得分前固定。任务沿用 [128 条 NAVTEST 冻结清单](../inputs/qwen-navtest-lockbox.json)。清单 SHA-256 为 `0a07c54f08fa17bb0c57502780717ad082d9b8d93cd1331de73fd370f46f90c7`。44 个原始记录行程全部覆盖，每条来自不同原始 `scene_token`。其输入排序与本项得分无关。全 128 条为主要分母，完整排序与分数输出供复核。历史锁箱只可读取去标签后的原生轨迹、同输入种子、文本及计时以作工程一致性检查。

## 输入、动作与评分

- 采用 Qwen-Drive 官方 NAVSIM 前端及 RL 头。导航指令、真实自车历史和四个 2 Hz 图像时隙两种输入完全相同。单帧条件将当前前／左／右图分别放入各自四个时隙。真实历史条件按时间读取前三个图像时隙各自的原图，末帧与单帧一致。两支均使用贪心文本、清单第一个动作种子及经过指纹核验的同一初始噪声，每支生成 K=1。
- 菜单第零项是重复当前图生成的原生计划 \(p\)，第一项是沿同一路径平滑减速的 \(p(s(t))\)，\(s(t)=0.4t+0.6(1-e^{-t})\)，与 HUGSIM 的原生轨迹菜单共用 `retime()`。真实时序原生计划 \(p_h\) 单独作为端到端基线，不能改写菜单。
- 官方主指标是 NAVSIM v1.1 PDMS，范围 0–100。每个候选取原生 10 Hz 的第 5、10、…、40 点，分别用官方 metric cache、LQR 与交通日志评一次。附碰撞无责、可行驶区域、进度、TTC、舒适性、行驶方向、零分与动作切换频率。按完整采集行程重抽样，给全体均值与配对差的 95% 区间。测试后验最优菜单仅作上限。
- 选择器的菜单特征复用 HUGSIM 0.25 秒、17 点控制回放，输入 1/2/3/4 秒的本车前/左坐标。NAVSIM 日志速度与加速度用对应的纵向 m/s、m/s²。过去 250 ms 偏航在日志时间轴内插，按 HUGSIM 自行车关系换成右正转角弧度。若速度不超过 0.15 m/s，令等效转角为 0。官方评分另用 NAVSIM 自己的 0.1 秒控制器、车体与可行驶区域。特征用回放保留源域接口，官方评分输入仍为原生计划的八个提交点。
- 单帧六维视觉特征复用同权重 CPU SSDLite 及相同前向车辆规则。NAVSIM 使用真实首位相机 CAM_F0 的内参和图像宽高，位置、宽高用实际图像归一化，宽度估距仍取 1.8 m 先验并裁剪至 80 m。HUGSIM 前视图合成尺寸为 800×450，NAVSIM 天然相机视场、传感器安装、失真和成像域均有差异。单帧侧仅需要当前图检测，自车当前速度、右正等效转向角、纵向加速度以及过去 0.5、1、1.5 秒的速度。两条动作的回放特征追加在这些输入之间，与源域维度顺序对齐。
- 读一次真实历史后的分支读取一个相机场景的末层、末有效文本 token 的 2560 维 `h_post_block`，用项目已冻结 PCA 前 24 分量投影，并附原生历史轨迹的 14 项特征。对照时在用相同菜单与相同噪声的前提下比较当前图默认、始终读历史及门控。始终读历史的原生 Qwen 计划与树用真实历史后选菜单动作各有分数。

## 源域、门控与对照

固定使用 HUGSIM 匀速双世界菜单，按原始重建分组。仅第 0–2 组拟合树，按组折外得到时序专家对四格回报的兑现值。第 3 组校准所有门的主阈值（50% 的源域分位数，严格大于；报告在 NAVTEST 实际调用率）。第 4 组不参与本项模型和阈值。该设置使所有待测 NAVTEST 策略的动作选择可以先于官方分数写盘。部署分配随机基线用与相应门相同调用率的解析期望。另报锁定同预算的直接收益、动作条件收益、静态不确定性，以及 NAVTEST 只按无标签门预估值取一半的离线预算对照。

恒执行原生 \(p\)、恒减速 \(p(s(t))\)、树的单帧默认、树的真实时序、门控及端到端真实时序 Qwen RL 是预先规定的全体比较。固定的前车子集指当前 CAM_F0 中同一检测器以无标签准则找到前向候选车，且宽度估距在 [3.75, 35] m 内，单列样本数与行程数。附简单 RGB 估速 TTC，追踪历史只读取四张前视图且记一次历史预算；基线当横向在共享路径范围、估计车间距扣减 3.75 m、相对闭合 TTC 小于 4 秒时，评估同菜单的常速度前车冲突，择优并在平分时选 \(p\)。这个距离组是有噪声的在线感知子集。

自然日志只有已记录的一种历史和场景。结果只检验从 HUGSIM 双世界回报学出的动作策略能否迁移至官方 NAVTEST 体系，以及在该样本上的分数和历史调用代价。Qwen-Drive 的公开模型和既有 PCA 都有自身既定训练来源，零样本指本项树与阈值不使用 NAVTEST 评分或反馈。

## 同世界配对辅助头的固定补充比较

只用 HUGSIM 第 0–2 组拟合的 `deploy-native-reference` 对外。配置为完整 2560 维末层输入、原生轨迹 14 维、固定 k=4、ridge=1 和软预测，源端口在 `src/motion_within_pair_deploy.py`。它先用自车 6 维、当前检测 6 维和控制回放 16 维，估计两种源交通状态下的动作分差。单帧参照取源端平衡权重。读取真实历史时，将完整单世界的末层和轨迹特征交给辅助头并用它的预测软重加权，仍只在同一对菜单内选动作。报告同头单帧／全历史的配对差、与原树全历史的差，以及复用本项冻结 `evidence_value` 门时与同调用率随机的差。该辅助头与原树复用场景、原生模型两条输出、两候选和官方分数。无额外历史推理，开发冠军未参与此次外部选择。

## 运行与复核

```bash
cd /mnt/workspace/ICML2027-Research/1130-idea-pilot
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 bash src/qwen_run.sh src/navsim_motion_inputs.py preflight --limit 2
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 bash src/qwen_run.sh src/navsim_motion_inputs.py perception
# 在已授权的独占设备窗口启动下面一行。
CUDA_VISIBLE_DEVICES="${QWEN_PILOT_DEVICE:?}" OPENBLAS_NUM_THREADS=1 bash src/qwen_run.sh src/navsim_motion_run.py inference
# CPU 可提前启动菜单回放，按已完成 GPU receipts 逐一处理。
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 bash src/qwen_run.sh src/navsim_motion_run.py menu --follow
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 bash src/qwen_run.sh src/navsim_motion_transfer.py freeze --follow
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 bash src/qwen_run.sh src/navsim_motion_transfer.py paired --follow
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 bash src/qwen_run.sh src/navsim_motion_run.py official
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 bash src/qwen_run.sh src/navsim_motion_transfer.py summarize
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 bash src/qwen_run.sh src/navsim_motion_transfer.py summarize --paired
```

所有新增产物在 `results/navsim-motion-transfer/`。逐景 `inference/<token>.json` 保存同噪声的原生计划、生成 token、完整单世界末层 `h_post_block_layer31_last_float32` 和历史原生计划 `actions.history_p.native_trajectory`。`perception/<token>.json` 单列真实自车运动 `ego` 和单帧检测 `current_detector`。`menu/<token>.json` 保存 17 点位姿、控制量、`static[0:6]` 自车、`static[6:22]` 菜单四个时刻轨迹、`static[22:28]` 当前检测、`temporal[28:42]` 历史轨迹 14 项、`temporal[42:66]` 既定 PCA。主与辅助部署的动作选择文件分别为 `choices.json` 和 `paired-choices.json`。汇总按文件 SHA-256 逐景复核模型输入、固定选择和新评分。

CPU 前两景张量配对与已存档原生输入的构建入口通过。全 128 景单帧和时序检测已完成，覆盖 44 个行程，每景均为标准 2 Hz 相机时隙。前向检测子组 41 景、27 个行程。全部原图是 1920×1080，CAM_F0 横向焦距为 1528.71 px 或 1545 px。原生日志纵速范围约 −0.013 至 12.731 m/s，3 条微负纵速仅在 HUGSIM 回放的非负初速度上截断。一个使用历史锁箱原始轨迹的 CPU 工程样例通过两动作、17 位姿、16 条控制与两次官方评分调用；该工程样例的得分未纳入实验。 [CPU 输入日志](../results/navsim-motion-preflight.log) [CPU 感知日志](../results/navsim-motion-perception.log) [CPU 评分检查](../results/navsim-motion-CPU-smoke.log)

物理输入审计确认清单的 1,536 个相机路径槽与 128 个 official v1 cache 路径均存在。按日志姿态与相邻位置差估计的前向速度，与两端发布速度均值的绝对差中位数为 0.141 m/s，95 分位为 0.353 m/s。两种提取遵循同一数量级和前向轴，仍保留传感器及差分噪声。用独立构造的四格数据逐项核对过外部脚本的两个树专家、五种门以及第 3 组分位阈值，与已有 `motion_price.py` 完全一致。 [输入审计](../results/navsim-motion-transfer/input-audit.json)

每个固定菜单方法需要支付一次当前图 Qwen 调用来造动作。单帧树和恒定菜单策略共一次，全历史树和 Reference 的历史动作共两次，门控为一次加其实际 Qwen 历史调用率。真实时序原生 Qwen 直接提交自己的计划，共一次历史 Qwen 调用。RGB TTC 需要一次当前图 Qwen 加上前车子组内的低开销前视检测追踪。`history_call_fraction` 同时记录这类视觉历史获取，解释成本时须区分该列对应 Qwen 历史推理或 CPU RGB 跟踪。

源数据预验收已集齐第 0–2 组 119 对／45 个重建和第 3 组 38 对／14 个重建。50% 源域校准的 `evidence_value` 阈值为 −3.6267 源域回报点。它的符号和绝对大小来自 HUGSIM 四格回报与源门特征，迁移时固定使用。 [源门阈值回执](../results/navsim-motion-transfer/source-calibration-check.json)

## 工程验收

128 景、44 行程的新推理和当前感知均齐备。每景取得两个输入的原生计划、两项共同菜单的 17 点回放和一个完整真实历史 VLM 向量。实际动作种子、噪声指纹、统一减速规则、八点提交网格、逐景冻结选择及新评分均通过独立复算。全 128 景的真实历史文本 token 与同输入旧锁箱一致；两种批大小的原生历史轨迹最大平面偏差为 0.323 m。正式评分只用本次 K=1 产物。GPU 推理覆盖 128 景耗时约 12 分 6 秒，每景中位 5.15 秒，随后释放 DSW 设备。CPU 完成 384 次新官方单候选评分，重算主与辅助全部策略和分项，逐样本哈希、全体及前车子组的计数和均值均通过。 [推理验收](../results/navsim-motion-transfer/inference-acceptance.json) [总验收](../results/navsim-motion-transfer/acceptance.json) [主汇总](../results/navsim-motion-transfer/summary.json) [含辅助头汇总](../results/navsim-motion-transfer/summary-paired.json)
