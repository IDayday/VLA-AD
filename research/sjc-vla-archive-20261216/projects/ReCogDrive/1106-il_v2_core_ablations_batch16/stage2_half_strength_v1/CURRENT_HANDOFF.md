# S2-25 半力度对照接续

- 用户已授权IL/v2新主配置的0.5倍力度对照。正式主配置λ1、nativeα2；本组λ0.5、有效α1、限幅1D0；D48/K32及所有方向/顺序不变。
- 仅一训练seed20261027，A3和F须匹配重训，完整TRAIN/TUNE/TEST+五噪声、普通固定S0选择与联合EC Oracle。主方法91.0365保持冻结。
- half_prepare_v1已运行，核验主库完整115,434例静态偏置并精确减半；见resources/PREPARATION_V1.json，library/LIBRARY.json、config/S225_K32_L05.json。新文件独立，不修改原始资产。
- 下一步：DSW单卡feedback worker冒烟、真实16卡数据门、正式16分片反馈及后继A3/F训练和验收。复用R/frozen/feedback_v1、R/code/train_job.py和score_launch_v2内核，不能修改冻结代码。独立验收需放行λ0.5并仍验证所有原协议。
- 仅原6节点动态公共队列。4补充节点已释放且退休，不使用。公共只读观察工具27945，缓存stage2_paper_supplement_v1/resources/shared_public_observer_v2/LIVE.json，每分钟一份，增加本组范围但不另扫队列。
- 现有native六组/两项有限配比校准仍在进行：其CURRENT_HANDOFF.md为stage2_native_posttraining_v1下。该scope完成不能直接完成总goal，新增S2-25也必须完成并并入同一HTML。

## 2026-11-09T08:56:13.065648+00:00 已正式入队
- DSW实际33候选×五噪声及KV标量一致性通过，随后真实16卡128场景门也已通过。26任务完整DAG已提交，group=b16_s225_half_strength_v1，见resources/TASK_GRAPH_V1。反馈16分片/world1024，原6节点动态领取；优先级反馈140，A3/F130，低于原native关键路径125，未改变原任务。
- 正式反馈已有4分片在跑，首次约5分钟由half_watch_v1.py实际检查偏置、五噪声轨迹、六分项和float64状态；工具handle60580，缓存resources/HALF_WAIT_LIVE_V1.json。不另扫公共队列/云。
- public observer配置只追加同一group，owned_nodes仍原6。公共前台27945；native后训练主60283、协调39536、资源34445、生成内容78820也仍正常。functions store的native_monitor_sessions_v1=[60283,39536,34445,78820,60580]，native_milestone_wait_v1按session身份过滤，旧scope退出后应从数组移除已退出handle，不影响新half等待。
- 半力度仅一个seed20261027。正式R/train_job、score_launch_v2、反馈内核全部复用冻结代码，H/code/half_accept_v1只放宽dose合法范围与正确来源核验，不修改内核。脚本/配置提交后保持冻结。
- native综合章节若先完成可以先验收/交付该scope，但总goal仍须S225结果并入同一综合HTML；最终可建立新版综合接受，不覆盖旧接受记录。正式主配置仍λ1/α2，当前只新增对照不自动换主方法。

## 2026-11-09T09:29:28.768624+00:00 报告与独立验收已准备
- half_report_v1.py与half_report_accept_v1.py已完成AST检查，尚未运行；必须等待本组完整科学接受及native综合章正式接受。它将先归档native已接受HTML，再加同一报告中的半力度章节；不覆盖旧接受凭证，最终原子晋升须实际看图及独立QA。
- 三范围普通/Oracle、同seed主对照、五噪声、固定质量组<70/[70,90]/>90、Base选择比例、会话区间均从实际结果数组核验。新图只描述力度影响，不把历史部署计时冒充新权重实测，不自动改主配置。
- 半力度反馈首批已完成p00/01/02，其余动态领取。脚本监控60580仍在，native协调39536仍待最后S219验收后排报告。

## 原生scope结束后的监控接续
- 原生六组和两有限校准及综合章节已正式验收，native主事件60283/收尾39536/资源34445均自然exit0；不要再等待这些已结束handle。
- 仍保持公共观察27945、半力度主等待60580；functions的native_monitor_sessions_v1现在只保留60580，使用batch16_wait_v3。唯一公共快照每分钟刷新；半力度等待器兼顾快照陈旧/设施异常。
- 报告准备代码half_report_v1和half_report_accept_v1已完成，尚未运行；前置native接受已满足，只待本半力度完整科学接受。总goal不完成，节点和启动器保留。

## 2026-11-09T10:59:59.677012+00:00 正式训练已开始
- 全16反馈分片已完成，115434例×33候选×五噪声。official_policy_gate已COMPLETE。精确教师已完成，A3训练已于10:50UTC动态领取；完整EC合并与源接受按依赖并行推进。
- A3约5分钟实际训练已由脚本及root复核：三步、epoch1、step340/1024、loss2.0920e-5、gradient0.2404、LR9.405e-6，来源/非零梯度均正常。额外读取LIVE曾一次errno116，立即有限重读恢复且步数继续，不是训练失败；证据acceptance/early/ROOT_A3_CONTENT_REVIEW_V1.json，不做环境改造。
- 三个不同已完成分片的Base实际五噪声轨迹/六分项与主库逐元素误差0：acceptance/EARLY_BASE_IDENTITY_V1.json。相同32768教师索引/顺序及无重复乘尺度也已核实：acceptance/MATCHED_TEACHER_INDICES_AND_NO_DOUBLE_SCALE_V1.json。
- 半力度报告/QA准备版已包含三范围普通与Oracle、五噪声、固定核心分组、会话区间和实际教师索引核验。等待accepted/B16_S225_K32_L05_S20261027.json后，运行code/half_report_v1.py；实际view_image新PNG，保存HALF_FIGURE_VISUAL_REVIEW_V1（status=PASS_S225_FIGURE_ACTUALLY_VIEWED, figure=STAGED的figure, actually_viewed=True），再运行half_report_accept_v1.py。它归档并保留native已接受HTML，原子晋升同一综合报告，切勿提前覆盖或反复运行独占生成器。
- 仍只有公共27945与半力度60580前台监控，native其他句柄已自然结束。functions里的native_monitor_sessions_v1=[60580]；batch16_wait_v3为可复用过滤等待代码，脚本每分钟只读同一公共缓存，不额外扫队列/云。不要结束会话；仍需A3→预测→F→全量独立接受→报告QA，再完成goal。

## 2026-11-09T11:38:23.388835+00:00 用户说明后续共享队列将有其他任务
用户将开启其他工作并可能提交同一公共任务队列。当前S225继续按既定优先级/依赖动态领取，不将6节点视为独占；只管理本任务前缀和私有监控，不能停止、取消、改优先级或清理其他任务。新增其他工作造成的资源等待是正常共享调度，不当作资源故障或通过全局控制绕过。保留节点/启动器的既有约定不变。

## 2026-11-09T11:44:08.365456+00:00 公共只读观察器再次恢复
- H监控60580检测公共缓存停在11:38UTC并报警；原工具27945返回143，PID1732385已不存在，原因未查明。核验无重复后原样启动同一shared_public_observer_v2.py/配置，新handle19097、新PID2713902，新缓存11:43UTC已确认新鲜且无告警。私有恢复证据resources/PUBLIC_OBSERVER_RECOVERY_V2.json。
- 没有停止/重启任何DLC计算或worker，没有改全局控制/任务/节点或其他线程资产。A3实际已完成3轮，第4轮step340且loss3.40e-6/gradient.0535正常。
- 后续只用公共19097与H60580；不要再等已退出27945。functions等待数组仍[60580]，过滤等待batch16_wait_v4。当前无正在运行的函数aggregation cell，旧2639已因告警正常返回。

## 2026-11-09T12:16:10.790973+00:00 本批完整收尾
半力度λ0.5／有效α1与正式λ1／α2主配置匹配seed20261027与完整工作流；TRAIN93.5968／TUNE93.2114／TEST90.4435，TEST相对主方法−0.5930，会话95%区间[−0.8850,−0.2820]。TEST Oracle92.7944对主94.8970。原高分组减轻损伤贡献+0.1684，原失败组损失−0.7453，中间组−0.0161。一个训练seed不代替训练波动复验，正式主配置保持冻结。
- 正式综合报告已晋升并验收，SHA 9f2e5587793eff4449610385a92f2db0954dc657472c9201567898a9331e6147。总接受：resources/BATCH16_FINAL_DELIVERY_V2.json。
- 原STAGED_V1保留，half_interpretation_v1仅按已验收分组数据增加解释并生成STAGED_V2；最终QA使用V2，新PNG已实际view_image。
- 第17批科学接受及其展示V2均已核实，不能用旧展示SHA误判当前版本。其报告未被本次修改。
- H监控60580已完成并自然exit0；公共只读监控19097保留，新快照新鲜。原6节点/启动器/队列保留，用户其他工作可共享；不独占、不干预。
- 当前scope完成，可完成goal；不要恢复旧native撤销门后的工程等待任务。
