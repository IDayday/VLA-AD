# 当前执行交接

用户已明确授权执行S2-54及S2-55。两者先后是优先级，不设整项验收完成门；唯一当前可用节点为dlc3t5n2jigvd2dv（保留不释放），共享公共队列动态领取。dlc1w6i1ajtowkel此前已按75%释放，不恢复；另有dlcmyvwgby7htj51使用公共等待器监控，工具会话70679，未获明确接入后不得擅自分配。

S2-54：同正式K32库与A3 E4，冻结同课程原生Nav1 F E0，v2固定系数。DSW128例分项/分数/选择与旧TUNE完全一致；真实16卡及全量GPU推理已完成。初次验收依赖漏传导致CPU验收早起，保留失败记录；修正后的有效图见resources/RECOVERY_V2.json。三集合数值已落evaluation/，等待FINAL_SCIENTIFIC_ACCEPTANCE.json，再更新报告。训练新增0。

S2-55：三套原学得D48内随机方向库已冻结，种子2026111601/02/03；各训练seed20261027，库内33候选，幅度匹配原库，不重拟空间。三库DSW原G五噪声冒烟通过。90个任务已提交，反馈优先级10、训练/真实16卡门5、CPU0。16个反馈分片按库优先排列，不绑定节点；自己的真实反馈/教师/A3/F/完整TUNE及三集合均必做。任务图resources/TASK_GRAPH_V1.json，controller_v4.py在DSW监督并串行补本库A/F单卡更新门，工具会话49267。不要重启或修改提交后的训练/反馈代码。DSW gate兼容沿用PASS_RANDOM_DIFF_*状态文字，但配置、路径、身份均是本项S255。

等待时准备报告、核对已完结果，不手动重复轮询。controller负责首次5分钟正式内容抽查和DSW gate；图全部结束调用s255_finalize.py。最终三库均值/SD及同一最低TEST库的全指标都报告，不为压低成绩改随机方向；主配置历史最高TEST选择来源必须公开。

报告统一追加doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html，更新前备份。旧科学结果及公共填充/统计/实例释放默认规则均不改。

## S254最终接受
三集合已接受：TRAIN91.4652468361、TUNE91.5098284337、TEST88.7954121767；报告已追加并通过数字/链接/移除新增后原HTML逐字节不变检查。有效最终验收任务b16_s254_full_accept_v4、报告b16_s254_report_v1与b16_s254_report_accept_v1；纯CPU验收申请已右调为8核，能与160核反馈任务并行。详见acceptance/FINAL_SCIENTIFIC_ACCEPTANCE.json、REPORT_ACCEPTANCE.json和analysis/QUEUE_STAGE_COSTS.json。早起验收、成本scope重复字段错误均保留失败日志。此项完成，不重跑A，不自动补训练seed或部署。
