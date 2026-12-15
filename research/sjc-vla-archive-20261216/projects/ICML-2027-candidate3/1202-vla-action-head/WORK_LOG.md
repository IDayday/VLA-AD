# 研究接续记录

时间为 UTC。本任务于 2026-12-02 08:43 启动，原订阶段进展点为 2026-12-03 04:43，12:44 UTC 起按委托人新定的周额度收尾规则执行。12 月 4 日起，正式计算使用 `dlc1b52uq3vieec0-master-0`，当前入口为 `src/dec04_node.py`，本轮现行额度收尾线为剩余 45%。第一轮绑定为 `dlcapsaa397jh5ti-master-0`，其历史回执由 `python -B src/progress.py` 读取，原始队列位于 `/mnt/workspace/compute-pool/pools/main/`。本任务不释放节点。[研究计划](PLAN.md) · [中文阶段报告](../doc/work-output/1202-vla-action-head/index.html)

| 时刻 | 决定和证据 |
| --- | --- |
| 08:43–09:00 | 核对已有课题、数据、权重、实际16卡绑定。版本追溯和原生评分驳回首个“发布评分表使用整组分母”假设。发布分项仅作历史代理。[版本核查](notes/native/README.md) |
| 09:00–09:15 | 建立状态条件执行几何表。256个TRAIN场景、130个独立录制的同预算近邻对照显示，执行/错配状态/命令的历史代理分误差为0.03653/0.03993/0.05598。[证据](evidence/native/neighbors-train-256/summary.json) |
| 09:15–09:42 | 完成103,288条训练侧、12,146条NAVTEST、5,912条NavHard观察的公开ReCogDrive-2B真实前向。16卡32进程前缀与DSW对照，随后16卡动作头推理也逐项一致。前视使用67×1536维，未对VLM重新预训练。原生预测时钟与公开8,192词表均为40×0.1秒。[前缀](notes/vlm-handoff.md) · [运行点](notes/model-selection.md) |
| 09:42–10:02 | 16个独立小头、三种子成对，共两轮匹配训练（192宽/16 epoch及320宽/64 epoch）。每轮57种预先列出的开发预测，1,577条TUNE上逐政策重算两版官方分数。单前视首轮执行几何+Top64三种子均值89.90/87.54，名义几何+Top64为89.82/87.44。初始证据只支持较小差异。[开发1](evidence/native/development-v1/v2.2/summary.json) · [开发2](evidence/native/development-scale-v1/v2.2/summary.json) |
| 10:02–10:15 | 单独启用Astra XHigh作创新性反证，未提供实验。ExecutionBridge、GAT与现有两级打分已覆盖主要范式，不以换控制器/两级残差本身作ICML首创。固定源标签、真实执行、PDM参考与人类过滤交叉核查，保留真值动作映射作判死对照。委托人同意更换方向前继续独立创新性审查。[审计](notes/novelty-audit-v1.md) · [真值映射](evidence/remap-dev-v1/summary.json) |
| 10:15–10:25 | TRAIN-only 1,024词表在4k至20k真值监督的两个匹配种子取得约3–4分原生开发提升。已排85,813全TRAIN的两版本原生64候选监督及独立确认标签。实际动作表使用learnt头，模型训练/部署均独立于公开词表。分量与候选原始回执归任务目录。[复现](notes/clean_bank.md) · [第一轮独立词表对照](evidence/native/development-clean-v1/v2.2/summary.json) |
| 10:26 | 三视角等输入token数的正式16卡提取已启动。实际左/前/右三路无缺失，保留相同67×1536输出接口。另在准备Qwen-Drive-4B原生前缀的同样本验证。[多视协议](notes/multiview-handoff.md) |
| 10:42–10:50 | 新增 candidate4 排重，撤下侧视信息/近似场景动作排序的选题；多视只作输入对照。[四项边界](evidence/claim-boundaries.json) 独立审查后，连续重规划试验在1,024条真实TRAIN帧对（学习768、留出256，按源录制完全隔离）重算64×64官方EC。实际前帧模型的收益低于记录的门槛：相对最强简单对照原生两帧均分 +0.154点 [−0.285,+0.707]，下一帧非EC +0.027点 [−0.031,+0.110]；预知后帧的同菜单非EC收益上限为1.222点。停止扩展该方向，保留失败证据。[独立立项审查](notes/alternative-ideas-audit.md) · [预定门槛](notes/recourse-pilot-contract.md) · [实测结果](evidence/recourse-pilot-v2/summary.json) |
| 10:51–11:08 | 完成现有驾驶 VLM 的 16 个配对三视角头，1,577 行 × 96 政策 × 两版官方评分。标准 K64 名义几何，三种子均值为前视 89.82/87.44、三视 90.16/88.11。单个三种子集成分别融合候选打分，三视名义头为 90.94/89.05、三视执行头为 90.78/89.20。多视只作为输入基线。[全体配对原生分](evidence/native/backbone-a-v1/paired.json) |
| 11:04 | 更换执行器响应后的真实分：学习头使用慢转向的正确执行表时，执行 dense 的 3 个种子在同一 1,577 场景、每场景 64 个可部署候选上平均为 89.42；继续用原执行表为 89.63。慢纵向两者 87.85/87.93。分数是各动作 v2.2 单场景、去 EC 的效用。源表直接换为新表不足以可靠改善选择。所有16个冻结头双机制原始对照包括排序翻转、可估计比例与配对区间。[明细](evidence/control_shift/learned-dev-v1/summary.json) |
| 11:08–11:15 | 排除交互反应替换作为独立主张。ICML 的多智能体因果效应、CaFe 的 ghost 及 NAVSIM 的官方交叉评分均覆盖核心算子；双环境加权目标可以精确化简为混合训练。三视/前视 × 名义/执行两类常规头的 K 均按开发集的三种子规则选定为 64，冻结四族共 16 个模型规格，进入 15,859 场景的独立确认。未来新方法和这次已锁定的对照各自记录查看时点。[创新反证](notes/interaction-dependence-audit.md) · [冻结协议](configs/selection/sensor-confirmation-v1.json) |
| 11:15–11:33 | 路线提示别名、实时再计算、向菜单加入干扰候选等宽主张均有直接先例。已查公开 NAVSIM 原始口令生成器、PlanContext、DDTO、SWIFT 及 ICML 2026 的两阶段候选信用分配。在真实专家未来已知的诊断中，扣除 4k 初训和自身 medoid 后的 15,803 条 TRAIN 上，按执行位置匹配专家使物理 ADE 0.528→0.368 米，但两版原生均分差仅 +0.274 [−0.165,+0.721] 点，未过继续门槛。这里的未来近邻是几何匹配的最优选项；不能给出原生分的上界。[原始结果](evidence/demo-alignment-train-v1/summary.json) · [强对照等价性](notes/outcome-measure-audit.md) |
| 11:33–11:51 | 由已选动作的完整失分计算得到新研究问题。两维参考机会与实际相对进展可以表达条件安全门加权的联合矩形概率，单维曲线存在相同而实际米数不同的反例。冻结 8,192 条 TRAIN、130 个录制的预实验，取得真实 16 卡所有 7 种读出与 DSW 一致的哈希/数值收据，直接标量、自由曲面、联合直方图、边际乘积等均为强对照。[数学边界](notes/reference-opportunity-audit.md) · [真实16卡](runs/opportunity-target-gate/PASS.json) |
| 11:52–11:55 | 首次打开常规控制的 15,859 条独立确认结果。前视执行头三个种子均值 92.06/91.49，集成 92.65/92.06。三视角在小开发上的增益反转，执行头三种子差 −0.54/−0.47 点，各自 26 个录制配对区间低于零。冻结两个前视家族八个政策、单列正式对照与 HUGSIM 配置；之后新方法的准入由另行登记且录制互斥的 TRAIN 小试决定。完整 NAVTEST/NavHard 的评分收据先封存。Qwen 4B 三相机四帧真实前缀通过 20k+dev；2B真正末层的稀疏 LoRA 输入20k+dev共48.35GB，16卡实测2.62卡时。[独立确认](results/sensor-confirmation-v1.json) · [正式对照](configs/formal-controls-v1/policies.json) · [LoRA](notes/vlm_adapt.md) |
| 11:56–12:14 | 已给基线完成正式全人口预测并排入封存评分。HUGSIM 真实 DSW/16 卡门通过，完整 2,180 对按同设备同种子分波续作。8,192 场景 ×64 候选的两版机会建模公式均复核最大误差0。在留出22个录制、1,280条上，按冻结 768 条选模得出的联合头相对强对照平均 +0.259 [−0.257,+0.689] 点；v1 +0.036、v2无EC +0.482。选择动作平均少走0.60米，原始门归零比例下降约0.68个百分点；依门槛停止扩训。[正式验证选择](evidence/opportunity-val-frozen.json) · [留出证据](evidence/opportunity-hold-assessment.json) |
| 12:14–12:33 | 固定每帧动作边际，在已有 TRAIN 对上求逐邻接匈牙利上界。256 留出帧对上相对最强固定几何排序 +0.75 点，对贪心确定性头 −0.86 点，停止以相位排列立题。[上界与对照](evidence/coupling-train-v1/summary.json) · [直接先例](notes/marginal-coupling-audit.md)。核对 10 份 SimScale 发布包，原 TRAIN 父行匹配到 196,095 个 PDM、121,650 个 recovery 文件。同名文件在样本中不等同于相同四帧状态。固定 4,096 个完全属于原TRAIN的父场景、16,384 个真实渲染输入，保留所有130个录制。四个实景原生评分检查覆盖64候选/场景，杜绝伪专家充当人类罚则过滤。[资产核验](evidence/simscale-inventory.json) · [样本与时钟审查](notes/recovery-stability-audit.md) |
| 12:33–12:51 | 875场景 AlpaSim 两臂已用原始 SDK2.0配置通过真正 16 卡门。源副本缺少git元数据时服务报0.0.0；核对 768 个渲染源码完全相同，以真实源码工作区绑定官方版本探测，实得26.10.0。重跑 DSW 与 DLC 验收成功，未改分数或版本回执。全体5250回合按低优先级分波，累计纯回合估18.51节点小时，不含服务启停与I/O。原始视觉塔高分辨率空间采样在1,577个dev、三种子对照中，正确标定相对全局注意力 +1.48 PDMS、+0.71 ePDMS；相对镜像+2.21/+1.26。扩至20k训练并筹备根源录像隔离的稳定性分析。[渲染来源](evidence/zero_alpa/resolved-version.json) · [空间输入](evidence/spatial_vlm/spatial_vlm-4k-native-paired.json) |
| 12:44–12:47 | 根额度监控已启动，首次独立只读校验北京时间20:46余量65%，阈值15%。按已授权的5%/60%转换和收尾信号持续运行。[阶段记录](evidence/quota-monitor/state.json) |
| 12:51–13:09 | 在20,000条TRAIN和同一1,577条开发上，使用正确相机标定读取规划走廊比同预算全局读取得分高0.99 PDMS、1.18 ePDMS；对镜像提高0.68、0.99。六个成对种子方向一致，区间仅覆盖六个开发源录制。已安排85,813条训练及只改变采样点的命令／执行消融。[两档规模比较](results/figures/spatial-projection-gains.pdf) · [20k 原始区间](evidence/spatial_vlm/spatial_vlm-20k-native-paired.json) |
| 13:09–13:24 | 4,096个原TRAIN父时刻的16,384个SimScale扰动完成64个动作的精确训练反馈，各抽一路共16,384次单动作复核，最大误差0。为第三个扰动保留4秒原生道路越界结果，先看另两个扰动的短时响应能否提高预报精度。常规混训固定四配方、四种子，训练台账和迁移测试独立。全85,813个相机网格也已完成，20,000个就地复用、65,813个新提取。[扰动评分收据](cache/simscale-native-v1/PASS.json) · [预登记](notes/recovery-pilot-contract.md) · [常规迁移](notes/simscale-transfer-eval.md) |
| 13:24–13:38 | 新的扰动预警在 199 个合格留出父场景、21 个录制、1,194 个主策略观测上获得 AP 0.413，强对照 0.461，差 −0.048 [−0.090, +0.029]；另留出动作库方向也为负，按预登记停止。普通合成混训在真实 1,577 个开发场景上，四种子的三种合成训练配置均未优于同训练量额外真实样本对照；合成分布的独立迁移另行评价。候选碰撞回溯及删车指导高清读取均被直接公开先例覆盖，停止以其独立立题。[预警](evidence/simscale-third-sibling-v1/summary.json) · [常规混训](results/simscale-cotrain-dev-v1.json) · [高清近邻](notes/pivotal-observation-audit.md) |
| 13:38–13:58 | 完成全量85,813条、四种空间头×三种子×16轮。开发上执行投影获得90.849/89.076，原命令投影90.355/88.427；同一执行投影权重仅更换采样位置也会损失0.732/0.447点。普通原命令训练头直接换执行采样会下降。四套模型和集成正式规格SHA b134ec89，独立复现逐位一致。[原生配对](evidence/spatial_vlm/spatial_vlm-full-native-paired.json) · [封板](configs/spatial_vlm-formal-v1/policy-specs.json) |
| 13:41–13:43 | 第一次额度监控执行会话及进程已失效，未留退出事件。这一时段无法从记录重建每分钟读数。复核实际剩余58%，重置时间与65%启动读数一致；按15%恢复官方脚本，并增设直接持久化每次退出和自动阈值衔接的托管记录。[恢复取样](evidence/quota-monitor/recovery-sample.json) · [监控历史](evidence/quota-monitor/watcher-history.jsonl) |
| 13:45–14:02 | 8,192 个未被20k起点动作头拟合的原TRAIN场景，按83/11/20个不同录制分为6,144/768/1,280。每条基准命令在纵横加速度二维平面上做169次实际物理更改，v1和v2共2768896个完整候选原生反馈，逐场景单动作复核。新增违规预算、联合风险与边际风险、以及真实独立规划器的换头试验已在留出开封前登记。不连续高斯梯度、一般有向切分与相对基准的损害均有直接公开前案。[动作用途](notes/continuous-local-contract.md) · [损害门槛](notes/paired-harm-contract.md) · [迁移](notes/paired-harm-transfer-contract.md) |
| 14:02–14:29 | 以前视空间头为基点，1,280个留出行程时刻上，169个局部动作的先知提升上限6.76点，验证集的2%新增违规预算下全部方法选择保持原动作。对未构成训练候选的独立1024词表规划器，冻结转移及在独立验证重新约束都同样保留，无实际增益。停止以此扩训。高分辨率表示与局部像素内容的分离已另行登记，测候选坐标与真实局部图像分别能解释多少。85k空间头15,859确认中，执行相对命令的PDMS从开发上的+0.49反转为−0.20 [−0.35,−0.02]。[修正主试](evidence/paired-motion-study-v1/original-hold/summary.json) · [替代规划器](evidence/paired-motion-transfer-v1/PASS.json) · [空间确认](results/spatial-confirmation-v1/summary.json) |
| 14:29–14:50 | 首批24个冻结策略三项正式指标一次开封。预先指定执行走廊集成 90.24 PDMS、89.79 单阶段ePDMS、41.00双阶段ePDMS。原版IL五种子86.06/86.30/26.35。首批正式主线及备选线均未达到。公开对照 ChainFlow 85k 与项目TUNE有13,034个训练token重合；共同未训4,441个逐个列来源。额外真实对照与常规合成两监督在留出生成人口的无EC差为+10.49 [9.21,11.79]，真实开发差为−0.08，正式迁移另测。独立训练动作库85,813×64两版全部完成。[正式首开](results/official-first-release-v1/summary.json) · [合成迁移](runs/simscale-transfer-v1/REPORT.json) · [全原生标签](evidence/clean_bank/TRAIN-full-acceptance.json) |

零样本适配分别见 [HUGSIM](notes/zero_hug-handoff.md)、[NavSafe](notes/zero_navsafe-handoff.md)、[AlpaSim](notes/zero_alpa-handoff.md)。截至14:50 UTC，首批常规与空间对照的 NAVTEST/NavHard 已按协议正式开封；HUGSIM/AlpaSim 全人口运行在途。NavSafe 官方 NRE 26.04 渲染兼容性仍待证实。依据 AlpaSim 真16卡门观测，纯回合总时约18.51节点小时，另需服务启动和I/O；队列按波让出资源。尚无正式论文盲审。

## 14:50 UTC 后的结果与执行

| UTC | 已核验的观察与决定 |
| --- | --- |
| 14:50–15:18 | 独立 1,024 词表同曝光混训在留出原TRAIN父时刻的三个模拟扰动上，单动作无EC分提高10.49点。20k真实规模的正式NavHard中，两项合用四模型融合39.355，同曝光真实36.727，225组区间为 [−0.531,+5.495]。全量原TRAIN版本已完成训练并排入相同正式人口。[正式结果](results/cotrain-formal-20k-v1/NAVHARD/summary.json) |
| 15:07–15:40 | 在22,528个真实时刻形成76,357,632次前后候选兼容标记、每时刻每版64个单动作原生分。十种信用方法完成32次拟合与真实留出。双端三种子相对调梯度尺度的单端高0.140点，95%区间[+0.007,+0.267]，低于预订+0.25；对原基点高0.793点。在真实TUNE-dev，双端融合89.822、基点89.758、随机单配对90.129。正式人口及含强历史惯性的共同对照已登记。[独立留出](evidence/policy-credit-v1/hold.json) · [真实开发](results/policy-credit-real-v1/TUNE-dev/summary.json) |
| 15:24–15:52 | 从同样96个拟合源录制预选49,152个PDM合成观察，嵌套9,216早期拟合观察。固定22,528真实面板的强空间头候选，使用真实发出的64个命令重新取得原生模拟反馈。首批4行工程独立重复误差为零。16卡首阶段的所有候选均生成，因DSW 4行与生产16行微批的浮点并列导致首场64候选的4个顺序位置不同。按生产样式在DSW复算6个整微批96个观察，首层32行菜单、所选动作及分数逐位吻合后保留正式计算，重新绑定后续任务依赖。小规模额外监督五臂×两种真实信用头的16卡机械门与DSW完全相同。[新批次验收](cache/spatial-synthetic-v1/tier-00/PASS.json) · [完整训练协议](notes/spatial-synthetic-fit.md) |
| 15:32–15:48 | 官方额度脚本一直保持原PID并静默。15:32只读接口剩余45%；15:47发现辅助监管进程消失，立即重新接管原官方脚本，读取历史基线未丢失。[监控状态](evidence/quota-monitor/state.json) |
| 15:36–15:59 | 仅从各请求自带四帧重建上一条VLA命令，开发ePDMS 90.528，对原空间基点+0.770；有状态上一真实选轨90.839。公开ChainFlow-85k完整17,475个TUNE经过四波16卡，严格双方动作训练均未见的确认3,241场景上，ChainFlow 92.404/86.510，对应空间集成89.296/87.957。两者传感器和生成器不同。[分面及透明名单](notes/chainflow-85k.md) · [历史对照](evidence/credit_inertia/TUNE-dev-selection.json) |
| 15:55–16:00 | 独立先例审查后用真实TRAIN兼容矩阵量化对最早计划记忆的依赖。在具备三条连边的2,103个留出窗口，β=.005固定旧发射时，94.63%的窗口经三次重规划对全部64种入口得到唯一终点，但简单从最早峰值开始已重放99.86%。另在72个局部图像对照中，预先登记的真实像素与几何交互为+0.449点[+0.102,+0.898]。两张图的世界对齐相对只读全图在ePDMS上−0.060点，区间跨零。[记忆覆盖](evidence/history-sync-screen-v1.json) · [图像干预](results/local-pixel-dev-v1.json) |

| UTC | 后续可复核进展 |
| --- | --- |
| 16:00–16:25 | 强空间头在9,216个PDM训练扰动、原始16,384真实时刻上拟合。双端+两项合成对额外真实控制，原TRAIN留出ePDMS−0.009点[−0.216,+0.194]，不同源录制的PDM扰动 +5.823点[+4.362,+7.234]。原1024词表20k的额外真实/两项合成在正式NAVTEST为88.80/88.42 PDMS、87.39/86.87 ePDMS。独立合成进步与正式真实进步并不等量。[强头分来源验证](evidence/spatial-synthetic-readouts-small-v1/hold.json) · [独立词表NAVTEST](results/cotrain-formal-20k-v1/TEST/summary.json) |
| 16:12–16:35 | 为真实规划质量扩增同一96个拟合源录制的原生标签。旧22,528时刻原样复用，新增46,705个拟合时刻，共63,089个拟合样本；验证2,048与留出4,096固定。新增真实K64导出通过真实16卡与DSW复核。纯v1、纯v2及折中的单动作/双端读出采用等更新数、四种子，训练与正式评测接续。原始四帧重放及相同输入、确定性快照发射的完整开发动作已生成；1,285个重叠瞬时菜单跨请求逐项一致，物理三步复核按β记录。[扩大协议](notes/native-exposure-scale.md) · [独立四帧候选及比较](cache/four-frame-v1/TUNE-dev/predictions/PASS.json) |
| 16:25–16:42 | 原生NavHard的225组来自76个原始日志段、34个源录制。按34录制重采样，首批空间头相对公开IL为+14.65点[+11.28,+17.73]，相对常规执行头+1.56点[−2.19,+4.61]。[录制簇对照](results/navhard-recording-sensitivity-v1/spatial-vs-conventional.json)。独立确认面板的72个局部图像干预复核已固定，不变分支按原始16卡微批验证每一原始命令。[协议](notes/local-pixel-confirmation.md) |
| 16:38–16:47 | 冻结β的历史惯性在完整确认、NAVTEST与NavHard开封。四帧原始传感器窗模型在NAVTEST上90.326/90.455、NavHard42.101；保存每分支上次实际命令的在线方法90.238/90.842、NavHard44.331。在线单阶段超过委托90.7，但真标准AgentInput不带全局姿态/原始绝对时钟，另做从官方对象直跑的完整复验；此前两个信息协议的分数分别标注。首个TRAIN4标准接口工程样本中，原始窗与标准接口的候选集合2/4发生变化，254/256物理动作重合；最终选择4/4一致。新组合用官方菜单重新前向。[原生态分项](evidence/credit_inertia/opened-TEST.json) · [可见性核查](notes/inference-visibility.md) · [正式新协议](notes/agentinput-combined-credit.md) |
| 16:48–17:16 | 使用官方 AgentInput 直接重建当前及上一时刻的空间VLA，128个真TRAIN请求（12个录制）独立跨批次核对，固定菜单与参考时8,192个EC位差为0。TUNE-dev 1,577条官方输入与原始窗的当前候选顺序、基点动作完全相同，但共同可见前轨10条不同，有87个当前EC位发生改变，β=.005最终2条动作变化。对真正标准输入的新读出获完整开发分，原空间+重建历史90.528，随机单配对融合90.747，双端融合90.274。全部正式目标均复用冻结验证规则。[标准输入逐项复核](evidence/agentinput-inertia-v1/TUNE-dev-raw-window-comparison.json) · [组合真实开发](results/agentinput-credit-v1/TUNE-dev/summary.json) |
| 17:00–17:40 | 完整物理标签用于八个等容量单编码对照，训练阶段分别以真实教师前轨、学生自己的前轨、固定软行、同槽或额外真实回报生成监督。自有行在4,096条留出相对空间基点+0.356，而相对验证最强软前策略仅+0.009 [−0.086,+0.096]，未达预设0.25。新增同监督直接原生总值/分项估计强对照。有限状态记忆核查在2,103个真实留出窗口有124个经三步才消除入口不确定且发出异于无记忆的动作；与一步单点重放的差异另表。[学习证据](evidence/hidden-plan-v1/hold.json) · [非平凡记忆作用](evidence/nontrivial-memory-v1.json) · [工作论文](paper/replanning/build/main.pdf) |
| 17:14–17:36 | 控制器与可见性仍以真实正式接口区分。新增验证β=.005/.01（独立请求）、.01/.04（有状态）的两种开发选择，有无“维持PDMS/无EC”的人为限制分别报告。两组惩罚均来自更早封存的TUNE-dev，不按目标分重新选择。强空间头PDM混训和同曝光真样本的同一四模型组均排入标准单请求与有状态正式对照。[两种开发表](notes/metric-first-history.md) · [合成与历史对照](notes/simscale-with-memory.md) |
| 17:45–18:12 | 真正标准输入在 NAVTEST 12,146、NavHard 5,912 行完成全量推理。独立逐时刻快照头的 839 个开发窗，β=.005 有 796 个对任何起始决定都收敛，单一路径三步 839/839 复现另行运行的在线动作；同一快照跨请求 1,285 次、完整物理表 2,570 次一致。18 个训练留出录制中的 124 个多步才确定且改选的窗口，较基础 ePDMS +10.45，较一步 +0.67，剔除双帧舒适项 −1.83、进度 −1.54。标准四帧开发 1,577 行的交叉配对用原生追踪状态重算，所有同策略 EC 位和分数逐行复现。真实 16 卡、128 请求的完整延迟录得基底 385 ms、密集在线 631 ms、密集重建 1,028 ms；该结果推动相同决策的有界提前结束实验。原生核验的扩大训练新增 46,705×64 真实候选。首次几何参考对照与跨轨迹收益分解均在新开本对照前登记。 [快照复核](cache/legal-four-v1/TUNE-dev/predictions/PASS.json) · [迁移和进度](evidence/nontrivial-memory-v1.json) · [按决策拆分](results/history-outcome-attribution-v1/standard-TUNE-dev.json) · [实际时延](evidence/replan-latency-128/PASS.json) · [等价提前结束](notes/lazy-physical-reranking.md) |
| 18:13–18:43 | 正式跨前后动作分解在 NAVTEST 复原全部12,146个对角分，上一次真正发令策略的 +1.049 ePDMS 包含 +0.214 两拍共同变化，重建策略 +0.662 包含 −0.093 的共同变化。仅比较相同β=.01的开发集差为 +0.288 点，其中共同变化差 +0.349，正式同强度两臂等待开分。原始传感窗三步相对一步 −0.026（原历史发射）与 −0.206（快照发射），按预登记结束扩展。侧视同等容量开发门未过。按分排序物理仿真在实时计时中逐一保留128个实际动作与跟踪状态，在线中位 600→405 ms、P95 852→429 ms，独立请求987→791 ms。完整官方 AbstractAgent 单个调用在开发 1,577 行与索引批处理有6条物理输出差异，均处于原批形为3的分片尾；稳定单请求批形16正在正式复算。HUGSIM原队列已收齐436场景×5次的两个闭环模型，待冻结协议验收。 [原生前后动作](results/history-outcome-attribution-v1/raw-TEST.json) · [等价执行](evidence/lazy-latency-128/PASS.json) · [负结果](results/four-frame-dev-v1.json) · [独立调用](deploy/README.md) |\n| 18:51–19:50 | 零样本HUG 2,180对全部原生通过，常规动作头0.281706 vs同模型IL0.168427。开发固定 β=.04 的同一 VLA 在 NAVTEST 91.000 ePDMS、NavHard 45.801，均超过各自委托线；独立四帧 β=.01 为90.568和43.084。按第一轮 Borderline 评审补齐三前驱同强度真原生与独立26录制的学生比较，修订稿获同一审稿人 Weak Accept（4/5）。北京时间03:50:39官方监控从15%降到14%。已建新的三个全量种子复验DLC链及真实连续发令时延，另2名工程子智能体均交接结束。准备好的C稿没有发给新审稿人，有效直接盲审0/2。 [双目标出处](results/metric-first-history-v1/NAVHARD/summary.json) · [零样本开封](evidence/zero_wave/hug-opened.json) · [评审原文](reviews/round-one/reassessment.md) · [触发及新增队列](evidence/quota-winddown-jobs.json) |

# 12 月 4 日续作

| UTC | 记录 |
| --- | --- |
| 03:41–03:51 | 恢复并更新原 Goal。公共监控起始剩余 94%，阈值 60%；补充记录正好 60% 的边界。云端回读新作业为 Running，实际 Pod 与计算池绑定均为 dlc1b52uq3vieec0-master-0。修正 World4Scorer 旧评分脚本的参数错误，新节点完成两个原生版本各 12,146 场景、五臂。 |
| 03:51–04:10 | 按原冻结覆盖开封独立 1,024 词表、三个空间头种子、ChainFlow NAVTEST、原版四帧 NAVTEST、HUGSIM 和 875 场景 AlpaSim。归档同一迭代审稿人的 D 稿 Accept（4/5），不计为独立首读。 |
| 04:10–04:29 | 逐项交换 World4Scorer 的起点、坐标、动力学、绝对钟和批内参考，复现原来全部 183 个相容阈值差异。补算 NavHard 共同根节点的 94.7% 恢复比例。独立核对冻结扰动读出头全部训练父样本、权重及正式分数。新连续在线 API 已完成 16 卡门与 18,058 个正式实际调用，另登记 HUGSIM 连续闭环、第四类指令修正和全量原生复评分。 |
| 04:29–04:44 | 连续在线 API 的独立原生结果为 89.936 PDMS、90.999 单阶段 ePDMS、45.801 NavHard。E 稿第一名全新盲审人给出 Weak Accept（4/6，信心 4/5）。查出匿名通讯作者命令缺失，修正模板、自检和表 2 根节点说明。补算原基点安全通过集合中的 7 个新失分，以及原失分集合中的 12 个恢复。 |
| 04:44–05:07 | 强扰动读出头在 5,912 条请求上的完整 UNKNOWN 文本复算得到 45.04108（独立四帧）与 47.28294（持续记忆）。已测完仅凭当前请求、考虑任意 8,192 条上一发令和未知 reset 的完整 NAVTEST 证书，β=.01 可认证 588/12,146，β=.04 可认证 72/12,146，均与在线输出一致。另一项独立核查发现 NAVTEST 与 NavHard 共享 34 个来源录制和 367 个第一阶段 token，TRAIN 与 NavHard 第一阶段零同源录制。 |
| 05:07–05:19 | 在冻结的同一 F 稿上，两个全新 6.2 Astra Max 的独立首读均为 Weak Accept，信心均为 4/5。逐一核对 PDF、两份完整意见、两条独立会话的访问记录和源码包，隔离编译后的 14 页逐页文字一致。[论文](delivery/submission-f/manuscript.pdf) · [直接盲审回执](delivery/submission-f/review-acceptance.json) |
| 05:19–05:32 | 按首读意见，将两项主指标的 34 个共同源录制一并重采样。44 次留一中有 43 次仍双达标，全部 44 次两项均优于同头无记忆。公开强对照的一步回放在恰有一条前驱边的 1,730 条请求上全部还原当前命令，但因上一步命令不同仍有 123 条得分变化。加入可行初始集合后，三步唯一终点从 5,547 增至 5,667。[盲审后独立补充分析](reviews/direct-f/follow-up-analysis.md) |
| 05:32–05:45 | 新增 787,650 字节的 NumPy 数值复现包。独立解压后从 31 份核验来源复算两项主指标、两阶段分支乘积、恢复比例及区间、公开规划器五臂和 64 个初始状态的证书。AlpaSim 原协议三个 DSW 回合各有 175 次规划，新节点已登记 16 卡实门和可自行接续的队列。按可观测的 driver 估计位姿设计，另封存严格曝光真值匹配在历史 16 场中 9 场失败的结果。[数值复算](delivery/submission-f/numerical-reproduction.json) · [AlpaSim 接续](evidence/resume-1204/alpa-online-observed/QUEUE-VERIFIED.json) |
| 05:45–06:00 | 比较相同强度、起点和当前菜单下缺失上一发令的物理后果。NAVTEST 上重建对真实在线发令有 432 条轨迹不同，其中 379 条在四秒内的半秒采样点上相差大于 1 米。在 NavHard，独立隔离一条假想旧命令的原生 SVD 失败，两台机器都从 8,192 个先验中分离出 8,191 个可计算、一个未定义。β=.04 的 72 条 NAVTEST 与 118 条 NavHard 肯定证书全部逐条匹配实际流式 API。[轨迹距离与 NC/TTC](evidence/resume-1204/command-disagreement.json) · [DLC 单命令核验](evidence/resume-1204/request-certificate/isolated-undefined-dlc.json) |
| 06:00–06:23 | NavSafe 替代渲染器完成两个预登记场景、四个原生评分回合，原记录场景 DS 74.810 到 100，编辑场景两臂均为 6.987。低优先级 16 卡门只用于替代协议。[复核与限制](evidence/resume-1204/navsafe-ppu-probe/REVIEW.md)。受委托人延长期限，原 Goal 保持 active，公共周额度监控由 60% 切换到 45%，首次回读剩余64%。[切换回执](evidence/resume-1204/quota-threshold-change-45.json) |

本轮计划和完整结果位于[续作凭证](evidence/resume-1204/)及[项目正式报告](../doc/work-output/1202-vla-action-head/index.html#resume)。

## 12 月 4 日增订稿及实时中断补充

新增 5,912 行 NavHard 混合中断原生复核；在预设的 β=.01、独立丢失率 .20 下，四帧回退在 NAVTEST 和 NavHard 分别增加 0.158 和 0.625 点。按源录制分别得到 [0.126,0.189] 和 [0.429,0.846]。未告知起点的严格四帧请求在 NAVTEST 恢复 73.9% 的持续记忆收益，NavHard 为 62.6%；告知起点时分别为 72.8% 和 94.7%。[全部原生分和配对区间](evidence/resume-1204/unflagged-common-recovery.json)

增订稿 G0 首轮 Weak Accept，G 和最终 G1 在同一迭代审稿人处获得 Accept。G1 两个新建的独立首读都给出 Weak Accept，信心 4/5。最终 PDF 哈希 7715d47af3c9efb6e86f86eeab5e56bb26b9eb7d3592db7c5f85ed0f11288b2a，正文八页，全稿十七页。G1 在主表直接比较严格独立输入与已知起点，注明中断收益的无时限评价，并给出实验先后次序、三类全量及条件分母。原 F 稿回执完整保留。[G1 验收](delivery/submission-g1/review-acceptance.json) · [综合复算包](delivery/submission-g1/numerical-reproduction.zip)

同一 PPU 开发集另做实际时限测量。均匀抽取 24 条有前驱请求、另 12 条选择分歧请求，各测两次。真实四帧重建在 500 毫秒处 72 次均只有基础动作已就绪。冻结的一次编码学生在相同请求的 72 次测量中全部就绪；完整原生收益按冻结方案在 DLC 重算。[时限协议](notes/recovery-deadline-dec04.md) · [单次编码中断比较](notes/single-pass-recovery-dec04.md)

## H1 实际可达历史、逐次时限发令与第二轮同稿首读

在最后四帧完全一致时，允许同一流式规划器在最早一帧或更早时刻启动。NAVTEST 的 6,876 个合格窗口中，β=.01 有 44 个窗口出现两条真实可达轨迹、涉及 20/44 个录制；β=.04 有 207 个、涉及 29/44 个录制。即使两次启动都严格早于可见窗口，仍分别为 17/5,680 和 100/5,680。三个切分、两个强度各选中位位置距离的一对，真实跑完 12 条路径的 116 次官方调用，逐次与冻结导出一致，六对真实发令最终均不同。[可达性与源录制](evidence/resume-1204/reachable-starts/recordings.json) · [实际发令](evidence/resume-1204/reachable-starts/real-requests/PASS.json)

.01、20% 中断的固定日志下，一次编码学生在确认集相对基础回退增加 0.0494 点 [0.0271,0.0653]；完整四帧恢复比学生多得 0.0911 点。在四段预登记的开发分支上对共 32 个请求实际执行 500 毫秒发令，三种回退恰好逐条选中相同轨迹，均得 82.603；五次实际人工失忆。全 1,577 行真时限实验已备好，并按委托在额度触发时提交。[32 次实际调度](evidence/resume-1204/recovery-issued-deadline/PASS.json) · [全量队列计划](evidence/resume-1204/recovery-issued-deadline-full/QUEUE-PLAN-v2.json)

H 与 H1 的迭代审稿各获 Accept。H1 新建的两位独立直接首读均给 Weak Accept，信心各 4/5；同一 18 页 PDF 哈希 30ae1f0ace2d6f14d8bc99ac497cd0c0114abdd237818cf1e77cf2bde62e3b7b。新的综合数值复现包在隔离环境运行，PDF 五张表的 22 行逐项匹配。[当前论文](delivery/submission-h1/manuscript.pdf) · [原始评语与访问审计](delivery/submission-h1/review-acceptance.json) · [可离线复算 ZIP](delivery/submission-h1/numerical-reproduction.zip) · [两位 H1 首读后的配对复核](reviews/revised-direct/response-h1.md)

收尾实验按优先级 20 排队，让 HUGSIM 与 AlpaSim 已就绪的主比较优先取卡。两项独立实验用科学上必需的前序回执作为依赖，以便后续脱离会话运行。[调度勘误](notes/independent-experiment-queue-dec04.md)

H1 两份首读之后还完成了同一 6,876 个窗口上的充分性、可达反例与未定分区，按请求分摊 0.231 点的来源。对三个种子、相同预算的当前时刻与全四时刻训练读出，2,248 条 TRAIN 留出中实际动作一致数为 1,742 与 1,744，基础动作 2,011。四时刻的主要 Brier 判据未达，按封存门槛停止扩展。[两份首读后的复查](reviews/revised-direct/response-h1.md) · [四时刻正式终态](evidence/resume-1204/four-slot-online-estimator/FINAL-RECEIPT.json)

## HUGSIM 正式开封任务的依赖修复

全覆盖作业正常完成，签发了压力测试专用状态 PASS_HUGSIM_STREAMING_COVERAGE。原队列用严格字符串 PASS 作启动条件，因此未领取原开封任务。在同一绑定节点重新登记开封 v2，显式使用实际的完整覆盖类型。四个尚未开始、依赖旧 ID 的研究步骤已用新 ID 重新登记，核对科学命令、代码 SHA、资源和任务归属完全相同。旧队列定义和正式覆盖文件保留原状。[下游替代回执](evidence/resume-1204/corrected-release-dependencies.json)

HUGSIM 新开封的三臂测试在 436 个配置、81 个重建地点上完成全部 2,180 组、6,540 个闭环回合。同跑无记忆 HD-Score 0.253909，主比较 β=.01 为 0.257985，配对差 +0.004076 [−0.005580,+0.014808]；β=.04 为 0.258253，差 +0.004344 [−0.010104,+0.019665]。两工作点的区间均包含零，按委托定义均未过线。模型与强度在 HUGSIM 开分前冻结。[正式零样本开分](evidence/resume-1204/hug-online/full/RELEASE.json) · [分域图](results/figures/hug-online-zero-shot.pdf)

## 阶段性交付 20261204T083022Z

北京时间 2026-12-04 16:30:22 周额度达到 45%。归档 submission-h1，两项主指标和两名同稿独立首读已核对。另有四步开发全量真实时限队列和两步 HUGSIM 同设备复测队列在授权节点接续。[封存交付](delivery/quota-20261204T083022Z/README.md)。

## 2026-12-06 实验交接

北京时间 2026-12-06 05:20。875 场三种子 AlpaSim 三臂完成 7,875 个闭环回合，基础、β=.01、β=.04 场景分为 0.42918、0.40534、0.38030。500 ms 开发集的学生与四帧恢复均未在六个录制上显示显著得分优势。HUGSIM 原投影失败场景在 DSW 三臂通过。整理了 NavSafe 缺失的三个编辑场景及其 TOML 依赖。

在已绑定的 dlc1b52uq3vieec0 登记 84 个有效计算、评分及读出任务。另有四个早期评分入口被修正，预测文件沿用并校验哈希。AlpaSim 6,125 个主批回合、128 个双臂复跑、最多 1,750 个余时补种子。NAVSIM 六个时限配置，三臂共 252,045 次实际命令；另训条件选择头，四臂七个切分／版本原生评测。HUGSIM 参考来源 81 场和 NavSafe 16 场在各自物理检验下运行。最后额度指示以本轮提交完成为交接条件。见[正式报告](../doc/work-output/1202-vla-action-head/1206-experiments.html)、[上一批结果](evidence/dec06-experiments/previous-results.json)和[当前队列回执](evidence/dec06-experiments/BATCH.json)。

## 2026-12-07 监控与节点释放

公共计算池监控等到有效队列全部完成。NavSafe 的 16 个配对均已通过逐场验证，CPU 总结阶段修复布尔指标相减后完整读出。原队列和余时加做的 AlpaSim 500 ms 弱约束 64 场试验共 85 个有效任务，全部成功退出并留存原生回执。分析与附录集中在[正式实验报告](../doc/work-output/1202-vla-action-head/1206-experiments.html#dec07-monitoring)。

DLC 公共等待器在北京时间 01:11:51 观察到 dlcxixhcbhkobgqd 和 dlc11yqzgrwk2fdt 进入运行。按用户随后的提前释放指令，仅对 dlc1b52uq3vieec0 停止领取、确认排空后发出停止请求。在北京时间 07:28:00 完成第二次云端终态核验并退休队列登记。无中断任务。[排空与云端终态](evidence/dec06-experiments/monitor/RELEASED.json) · [三台新节点及旧节点快照](evidence/dec06-experiments/monitor/cloud-closeout-1/RESULT.json)
