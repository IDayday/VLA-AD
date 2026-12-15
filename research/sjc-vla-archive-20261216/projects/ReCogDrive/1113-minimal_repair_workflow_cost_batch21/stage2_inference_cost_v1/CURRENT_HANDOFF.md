# 当前状态（2026-11-14T08:51:32.517544+00:00）

第二阶段已全部完成并验收，正式独立报告：`/mnt/workspace/ReCogDrive/doc/work-output/1113-minimal_repair_workflow_cost_batch21/inference_cost.html`。第一阶段HTML与FINAL SHA均未变化。两份报告由`resources/PHASE_DELIVERY_INDEX_V1.json`统一索引。

- 三路线相同PPU-ZW810E、原128图、32暖机、5重复、16独立单卡副本，card0事前固定。P50/P95/allocated GiB：Base 490.0683/499.6403/5.1032；正式K32 585.6766/598.2862/6.8696；Base33+匹配F 548.4238/555.3290/5.1274。主方法三历史值落入事前5%工程复现范围，未再测速选版本。
- 每请求已审核模型算法FLOPs：15.313364705/15.859034933/15.881519544 TF；标量估算、bicubic268435456 FLOPs上界、实际图缓存与计数关闭编译的限制单列。计时未挂计数器。
- 全128x五噪声x16选择相同；Base33所有33候选核对；最大真实ePDMS误差0.000133831，NC/DAC等约束通过；不冒充新全TEST成绩。
- timing_v2、profiles_v4、startup/formal、acceptance/FINAL_DELIVERY_V1.json，统计为analysis/SUMMARY_V2.json。报告图例V1渲染失败仅CPU，V2修正后通过独立数字/链接/图像/SHA核查，原代码/日志/成本保留。
- 已检查866条公共fill claim，无任何成功测量任务与同节点填充重叠。测量均exclusive+私有禁填充门，当前已回常规SFT评价/空档填充。不再补部署优化或新模型。
- 剩余是原S248/S250完整20轮及按冻结TUNE规则可能续30轮，补齐所有TUNE后选模、全TRAIN/TEST；其他RL两组已完整验收。CPT总报告任务已依赖排队，不占节点等待；仍须全部完成及逐节点真实占卡均值75%方可主动释放。

---

# 第21批第二阶段：当前执行交接

更新2026-11-14T08:10:06.648365+00:00。本阶段与第一阶段资产严格分开，第一阶段报告与FINAL保持原样。

- 用户已授权利用非训练四节点完成三路线同机原图时延／显存／真实优化图算法FLOPs；SFT两组继续，不绑节点。
- 源身份manifests/PROTOCOL.json：历史原正式K32 A/F与Base33专用F，各权重/源协议/旧160原图面板/128计时顺序和gold只读固定；主variant分别batch_kv_overlap/affine/fast_cached。runtime_perf与affine_kv和原复现归档字节一致，engineering/HISTORICAL_RUNTIME_ARCHIVE_REPLAY_V1.json。
- 代码当前ic_common_v2.py、ic_benchmark_v2.py；模型数学直接复用历史Runtime。计时timing_v2目录，DSW四例×五噪声三组均PASS，真实16卡门与同分配三路线正式计时已入公共池并冻结。卡0顺序Base→主方法→Base33，其余按卡号mod3平衡旋转；每请求原图重算，32暖机/128×5计时，非计数，保留磁盘/预取不同边界。
- 计数ic_profile_v4.py（profiles_v4）：真实128例直接按16卡分片，每请求单卡；总计与模块分解两次短运行互不累加。DINO在另一线程需独立Counter，然后与main线程相加。A/G实际缓存和affine图保留；仅计数中disable compiler，并逐例与未计数编译输出比较。实际计时不禁编译。
- v1 DSW路径缺b11，修为既有legacy+DrivoR私有路径，未改公共环境，旧日志留存。v2 profiler与Inductor FakeTensor冲突，v3仅计数用eager并验证输出；v4再补采集主方法33候选A轨迹/噪声与联合分数，以及Base33所有实际候选。数学计数与v3相同，独立复核入口acceptance/DSW_PROFILE_V4_ACCEPTED.json（生成后才可正式计数）。
- Counter1—4同SHA复用。所有矩阵/卷积/注意力均覆盖；随机生成、mask赋值、常量填充分开，bicubic32→32位置网格未冒认vendor copy零计算，以每输出256次逻辑运算保守上界单列，约0.0018%总量。不声称硬件指令精确。
- 计时两任务resources/TIMING_DAG_V2.json，三路正式128计数resources/PROFILE_DAG_V4.json。均priority30/16GPU/128CPU/384GiB/exclusive，b21_no_fill_cpu_job_v1保护，fill controller按b21_前缀禁填充。门未齐时可依赖等待，不抢占训练。
- 尚需准备/执行：完整真实v2条件评分QA、Base33所有候选与旧全量feedback对比、profile coverage全128复核、无填充/独占证据、统计/图表/独立报告inference_cost.html和最终接受。结果齐后不要补新配置或测速挑版本；历史超5%仅有明确原因才补一次。
- B19释放已加ADDITIONAL_RELEASE_DEPENDENCY_batch21_inference_stage2_v1；CPT未提交closeout也加本阶段FINAL门，不能旧第一阶段FINAL代表新阶段完成。完成后回常规SFT验证/空档填充。
