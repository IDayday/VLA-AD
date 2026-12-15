"""Independent report scaffold; unavailable outcomes stay explicitly pending."""
from b22_common_v1 import *
import html,re

def main():
    reference=read(ROOT/'manifests/G1_REFERENCE_V1.json');source=read(ROOT/'acceptance/NATIVE_TRAINING_DSW_V3.json')
    rows=[]
    for group in GROUPS:
        cfg=read(ROOT/'configs'/group/'LR1_R8.json');selection=ROOT/'selection'/group/'LR_SELECTION_V1.json'
        lr=str(read(selection)['selected']['LR']) if selection.exists() else '待固定面板选定'
        status='独立冷启动按依赖推进'
        if (ROOT/'acceptance'/group/'COLD_FORMAL_V1.json').exists():status='独立原图条件已验收；后续按依赖推进'
        live=ROOT/'runs'/group/'FORMAL_V1/formal/LIVE.json'
        if live.exists():
            active=read(live);status='正式持续训练：'+str(active['update'])+'次更新；计划段终点不是停止条件'
        elif selection.exists():status='学习率已选；后续工程依赖按队列推进'
        else:status='三候选学习率短训／面板按依赖推进'
        if (ROOT/'selection'/group/'FINAL_SELECTION_V1.json').exists():status='正式课程及全部TUNE完成；已冻结代表，终评按依赖推进'
        if (ROOT/'acceptance'/group/'FINAL_SCORES_V1.json').exists():status='三集合分数已独立验收；费用范围见已审计表'
        if 'GRPO' in group and (ROOT/'resources/RL_LONG_COURSE_HOLD_USER_V1.json').exists():
            ack=ROOT/'paused_RL_v1'/group/'PAUSED_ACCEPTANCE_V1.json'
            status=('按用户要求保存全状态并搁置，更新'+str(read(ack)['saved_update']) if ack.exists() else '按用户要求等待下一完整检查点后搁置')+'；未判定充分训练'
        rows.append(f'<tr><td>{group}</td><td>{cfg["kind"]}</td><td>{"自然" if cfg["sampling"]=="NAT" else "困难／非困难各50%"}</td><td>{"无" if cfg["sampling"]=="NAT" else "需要，计入本组成本"}</td><td>{lr}</td><td>{status}</td></tr>')
    search_tables=[]
    for group in GROUPS:
        source=ROOT/'selection'/group/'LR_SELECTION_V1.json'
        if not source.exists():continue
        chosen=read(source);table=[]
        for r in chosen['rows']:
            table.append('<tr><td>'+group+'</td><td>'+str(r['LR'])+'</td><td>'+str(r['update'])+'</td><td>'+format(r['ePDMS'],'.4f')+'</td><td>'+('选中学习率的最佳点' if r==chosen['selected'] else '')+'</td></tr>')
        search_tables.append('<details><summary>'+group+'：全部六个固定面板结果</summary><table class="methods"><tr><th>路线</th><th>初始LR</th><th>更新</th><th>面板ePDMS</th><th>说明</th></tr>'+''.join(table)+'</table><p>这是44个完整log、4831例的固定面板，完整TUNE和TEST须另行评价。正式课程从公开IL重置，不继承这些pilot权重。</p></details>')
    links=[('PLAN与全部协议','PLAN.md'),('公开模型身份','manifests/ORIGINAL_MODELS_V1.json'),('固定LR面板','manifests/LR_TUNE_PANEL_V1.json'),
        ('原始时间邻接','manifests/NEIGHBORS_V1.json'),('四组独立冷启动任务图','resources/INITIAL_TASK_GRAPH_V1.json'),
        ('训练与搜索任务图','resources/TRAINING_TASK_GRAPH_V1.json'),('面板及多卡评价任务图','resources/LR_EVALUATION_TASK_GRAPH_V1.json'),
        ('原生更新、冻结及恢复检查','acceptance/NATIVE_TRAINING_DSW_V3.json'),('零方差分支检查','acceptance/ZERO_VARIANCE_BRANCH_DSW_V1.json'),('共享CPU锚16卡梯度一致','acceptance/SHARED_CPU_ANCHORS_REAL16_V1.json'),('实际RL分支统计','analysis/rl_signal/B22-GRPO-NAT/b22_grpo_nat_LR1_pilot_train_v1.json'),('NAT零挖掘与BAL同名单核查','acceptance/NAT_NO_MINING_AND_BAL_FRESH_MATCH_V1.json'),('低LR断点与不间断重复','acceptance/LOW_LR_EXTENSION_RESUME_DSW_V2.json'),('原图及G5完整FLOPs图','acceptance/RAW_PREFIX_AND_NATIVE_EVAL_FLOPS_DSW_V1.json'),('阶段性提交源码SHA核查（审计时间见记录）','acceptance/ACTIVE_EXECUTION_AND_HASH_AUDIT_V7.json'),
        ('真实图计算量短程探针','acceptance/TRAINING_FLOPS_CALIBRATION_V1.json'),('当前成本初账','costs/CURRENT_LEDGER_V10.json'),('接续记录','CURRENT_HANDOFF.md')]
    links += [('困难均衡RL完整首候选统计','analysis/rl_signal/B22-GRPO-BAL/b22_grpo_bal_LR1_pilot_train_v4.json'),('16卡滚动恢复检查','acceptance/ROLLING_RECOVERY_REAL16_V1.json'),('CPU并行评分准入','resources/CPU_VALIDATION_ADMISSION_V6.json'),('恢复成本资格检查','acceptance/BUDGET_RECOVERY_COST_FIXTURE_V2.json'),('独立16卡策略／参考参数梯度解释','acceptance/SIGNAL_REAL16_INDEPENDENT_V1.json')]
    sources=''.join(f'<tr><td>{label}</td><td><code>{html.escape(str(ROOT/p))}</code></td></tr>' for label,p in links)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第22批：冷启动动作头后训练与表征修复的成本、效果对照</title>
<style>:root{--ink:#162e39;--muted:#536874;--line:#dce6eb;--accent:#177b73}*{box-sizing:border-box}body{margin:0;background:#f4f7f9;color:var(--ink);font:16px/1.75 system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif}nav{position:fixed;left:24px;top:32px;width:218px;padding:20px;border:1px solid var(--line);border-radius:14px;background:white}nav a{display:block;color:var(--muted);text-decoration:none;padding:7px 0;font-size:14px}nav b{display:block;margin-bottom:12px;color:var(--accent)}main{max-width:1250px;margin:35px 40px 80px 275px}section,header{background:white;border:1px solid var(--line);padding:28px 32px;border-radius:16px;margin-bottom:22px}h1{font-size:29px;line-height:1.4;margin:6px 0 15px}h2{font-size:22px;margin:0 0 16px}p{margin:12px 0}.muted{color:var(--muted)}.notice{background:#edf7f5;border-left:4px solid var(--accent);padding:14px 18px}.tag{font-size:13px;color:var(--accent);font-weight:700;letter-spacing:.06em}.table{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;margin:18px 0}th,td{border-bottom:1px solid var(--line);padding:11px 12px;text-align:center;vertical-align:top}th{background:#edf4f6;font-weight:600}table.methods td:first-child,table.methods th:first-child,table.methods td:last-child,table.methods th:last-child,table.sources td,table.sources th{text-align:left}code{font-size:12px;overflow-wrap:anywhere}details{margin-top:16px;border:1px solid var(--line);padding:13px 17px;border-radius:9px}summary{cursor:pointer;font-weight:600;color:var(--accent)}.flow{display:flex;gap:12px;flex-wrap:wrap;margin:22px 0}.flow div{flex:1;min-width:170px;background:#f0f6f8;padding:16px;border-radius:9px}.flow strong{color:var(--accent)}.small{font-size:13px}@media(max-width:1050px){nav{position:static;margin:20px;width:auto}nav a{display:inline-block;margin-right:16px}main{margin:20px}section,header{padding:22px}}</style>
<nav><b>第22批 · 独立成本对照</b><a href="#question">比较什么</a><a href="#reference">冻结参照与结果</a><a href="#design">四条后训练路线</a><a href="#selection">学习率与正式选模</a><a href="#EC">奖励与真实学习信号</a><a href="#cost">成本如何计算</a><a href="#engineering">工程验收</a><a href="#evidence">复查入口</a></nav>
<main><header><div class="tag">NAVSIM v2 · 原始IL起点 · 当前单前视</div><h1>直接后训练原动作头，还是冻结原模型、学习表征修复？</h1><p class="muted">第22批：完全冷启动、完整验证选模与计算成本对照</p><div class="notice"><b>执行中。</b>本页先固定研究问题、比较边界和已经通过的工程证据。已验收的同预算结果独立发布，未完成路线明确留空；充分训练另行持续，不阻塞预算结果交付。</div><p class="small muted">更新时间：__TIME__（UTC）。本批单独报告，不覆盖第16／21批已验收结果。</p></header>
<section id="question"><h2>比较什么</h2><p>从同一个公开IL驾驶模型出发，一条方法保留原动作头，另训三步行为预览与选择模块；另一条直接更新原动作头。本批比较后者的SFT和DiffGRPO，两者各有自然采样与困难样本均衡两种数据策略。</p><p>重点是<b>完成一套方法到底花多少计算，以及这些计算能带来多少真实ePDMS</b>。不能只对比可训练参数数量，也不能只给修复方法的辅助参数训练时间、忽略其配对优化和候选监督。</p><div class="flow"><div><strong>原始数据与公开IL</strong><br>各路线重建必要条件</div><div><strong>同等有限LR搜索</strong><br>固定整log面板选学习率</div><div><strong>重新开始正式训练</strong><br>持续更新、完整TUNE异步评价</div><div><strong>冻结两个代表</strong><br>预算内最佳与充分训练最佳</div></div><details><summary>结论适用范围</summary><p>这是四条明确后训练路线的对照，不是所有后训练算法的上限。修复方法还使用公开DrivoR预训练初始化，这是额外先验；公开预训练成本单列为外部来源，不纳入本次后训练账。不能把两边说成完全相同的模型先验。</p></details></section>
<section id="reference"><h2>冻结参照与结果</h2><p>修复参照直接引用第21批G1完整重建，不重跑。成绩与成本必须来自同一份G1工作流，不能将另一历史最佳权重的成绩与G1成本拼接。</p><div class="table"><table><tr><th>方法</th><th>TRAIN</th><th>TUNE</th><th>TEST</th><th>构建＋正式TUNE／GPU-h</th><th>计算量／PFLOPs</th></tr><tr><td>G1表征修复</td><td>93.9679</td><td>93.5450</td><td>91.0302</td><td>199.9401</td><td>2,462.9392</td></tr><tr><td>四组动作头后训练</td><td colspan="5">全批仍在推进；已验收路线见完整终评表，其余不填虚拟结果</td></tr></table></div><p class="small muted">均为S0—S4平均ePDMS。G1最终TRAIN／TEST另耗3.0929 GPU-h，构建加终评合计203.0330 GPU-h。已有IL Base为86.3003 TEST ePDMS，仅作公开共同参照。</p></section>
<section id="design"><h2>四条路线：只更新原动作头</h2><p>视觉、语言骨干、词嵌入、接口投影和eta保持冻结。原去噪网络与其时间／自车状态模块参与训练，实际可训练参数为<b>33,739,011</b>。不使用修复专家、修复轨迹、表征MSE、合成数据或LoRA。</p><div class="table"><table class="methods"><tr><th>路线</th><th>算法</th><th>采样</th><th>困难挖掘</th><th>学习率</th><th>当前状态</th></tr>__ROWS__</table></div><p class="notice"><b>NAT不承担用不到的困难挖掘。</b>BAL需独立生成TRAIN Base S0、重算官方EC并筛出ePDMS&lt;70的困难池，这项计算进入BAL构建成本。NAT仅为最终分组分析使用的Base分数属于共同分析，不能挤占其训练预算。</p><details><summary>数据、抽样与冷启动边界</summary><p>TRAIN 85,813、TUNE 17,475、TEST 12,146，保持正式划分及真实评价人口。BAL采用互斥的困难／非困难各50%，并非“困难50%＋自然全体50%”。不以重要性权重还原自然分布。</p><p>每组从原图、车辆状态及公开权重独立重建所需条件；SFT的GT来自原始场景。历史动作头导出、特征、GT数组、困难名单与策略评分均不作为免费输入。静态官方地图／评价缓存按G1相同边界声明为共同评价设施，其原始构建成本不伪称已重新实测。</p></details></section>
<section id="selection"><h2>学习率与正式选模分两步</h2><table><tr><th>算法</th><th>LR候选</th><th>每候选预算</th><th>评价点</th></tr><tr><td>SFT</td><td>3e−6／1e−5／3e−5</td><td>2,682次global64更新</td><td>E1、E2</td></tr><tr><td>DiffGRPO</td><td>1e−5／3e−5／1e−4</td><td>672次global64更新</td><td>U336、U672</td></tr></table><p>NAT／BAL得到同算法相同的机会。LR面板在读取候选成绩前冻结为44个完整log、4,831个TUNE场景，保留其邻帧关系；按五噪声真实ePDMS最高选LR，并列优先较小LR、较早检查点。工程梯度、KL和吞吐只能发现异常，不能替代质量选择。</p><p>随后从公开IL重新开始正式课程，完整17,475例TUNE选出两个代表：①包含必要冷启动和规定验证的约199.94 GPU-h预算代表，允许首个越界点；②充分训练代表。正式检查点逐轮保存，训练继续推进，验证异步完成；TEST不控制LR或停止。</p><details><summary>充分训练与可复现恢复</summary><p>SFT至少20个名义epoch，DiffGRPO至少10个，不作为硬上限。平台要求连续5个完整验证点最好值提高不足0.05，再观察两次各至少3epoch的低LR阶段；曲线改善则延长。验证缺失不能叫收敛。</p><p>保存模型、AdamW、scaler、逐rank CPU／GPU RNG、采样游标、学习率课程和累计调用数。checkpoint原子发布后供验证读取，不使用不断变化的latest权重。实际预算资格先只读更新和成本冻结，再读取TUNE值选代表。</p></details></section>
<section id="EC"><h2>RL奖励：当前策略邻帧，学习信号与参考约束分开</h2><p>每次更新前，用当前策略快照生成候选与所需邻帧锚，八候选共享这些锚。替换当前轨迹时，同时计算自身分项、前邻帧到当前的EC，以及当前变化对后邻帧得分的影响；缺失项沿官方规则移除相应权重。</p><p>同一更新内按token去重锚，跨更新不复用。CPU共享锚已通过真实16卡的奖励、损失及参数梯度逐值一致，连续32步更新已验收通过，正式GRPO从原始IL开始并采用该等价后端；已经启动的LR短训保持原版本。这个局部替换边际仍是训练代理，正式评价则由每个检查点自行生成全表轨迹并重算相邻EC。</p><table class="methods"><tr><th>需要记录</th><th>作用</th></tr><tr><td>组内奖励SD、零方差组比例</td><td>是否真的存在候选优劣差异</td></tr><tr><td>非零优势比例、实际策略logprob反传比例</td><td>有奖励差异是否真的传到了策略分支</td></tr><tr><td>策略／参考损失及独立梯度探针</td><td>避免只看到参考约束在更新，就误判RL有效学习</td></tr></table><p>已核查NAT GRPO第一候选前256更新、16卡共16,384个有效奖励组：零方差4.6997%，非零策略logprob反传95.3003%。这是过程统计，不是质量改善证据；完整曲线继续记录，不能据此替代TUNE。</p><p class="small muted">DSW零方差检查已验证：同组奖励相同时策略梯度为零，参考梯度仍可非零。logprob梯度不等同于净参数梯度，两者在报告中分别命名。</p></section>
<section id="cost"><h2>成本分账：不能只报参数更新</h2><table class="methods"><tr><th>账目</th><th>计入哪里</th></tr><tr><td>本组原图条件、仅BAL的困难挖掘</td><td>必要构建；NAT不分摊BAL成本</td></tr><tr><td>正式训练、rollout、参考与当前邻帧锚、全部规定TUNE</td><td>约199.94 GPU-h预算口径</td></tr><tr><td>三学习率短训与全部面板评价</td><td>搜索另报，并加入含搜索的真实总成本</td></tr><tr><td>独立诊断、工程门和失败恢复</td><td>单列，不能藏成免费准备</td></tr><tr><td>冻结代表的TRAIN／TEST</td><td>终评另列，再给全流程总和</td></tr></table><p>GPU-h按任务真实开始／结束时间乘设备数，包含加载、保存和同步等待；不按利用率折扣，不计公开填充。FLOPs采用1 MAC＝2 FLOPs，真实短程计算图配合生产调用数扩展，矩阵项、标量估计、RNG／通信排除项分别声明。</p><details><summary>完整记录维度及限制</summary><p>记录GPU型号／数量、训练墙钟、GPU-h、PFLOPs、单卡峰值allocated／reserved显存、可训练／驻留参数、更新、epoch、场景池／有效曝光／填充曝光、吞吐、秒／更新、CPU实耗与磁盘缓存。CPU预留核时不是实耗；导入等尚未覆盖开销明确标为下界。并行区间单列，分段耗时不简单相加冒充关键路径。</p><p>选中权重的训练前缀与为选出它完成的全部课程都报告；不能把某个早期好权重的便宜前缀写成寻找该权重的全部成本。</p></details></section>
<section id="engineering"><h2>工程验收进展</h2><table class="methods"><tr><th>检查</th><th>已核实证据</th></tr><tr><td>公开IL／原图冷启动</td><td>DSW与四组真实16卡门通过，NAT不生成Base挖掘数组</td></tr><tr><td>真实SFT／GRPO更新与恢复</td><td>单卡实际更新通过，接口与参考保持冻结，RNG、scaler、采样和LR连续；完整训练存在设备舍入差，已与同种子不间断重复分开核查；四条路线真实16卡原生更新门均通过；学习率短训按各自依赖推进，不等于四条正式课程均已完成</td></tr><tr><td>局部EC对官方全表</td><td>前后邻帧替换最大分差约2.84×10−14</td></tr><tr><td>真实图计算量</td><td>场景前反向、锚、梯度处理、优化器分别计数，已观察算子无未覆盖项</td></tr><tr><td>实际G5的2／3／4进程</td><td>128场景×五噪声逐值一致；4进程20.0956轨迹/秒最高，仅为DSW缓存动作头小面板</td></tr></table><details><summary>工程记录不等于算法结果</summary><p>早期探针曾遇到计数模式与编译器不兼容，以及合法的算子参数inf无法直接序列化；旧日志保留，新版本修正。它们不是训练loss非有限的证据。</p><p>CPU返回NAVSIM原生对象曾遇到父进程未初始化；随后BAL训练入口遗漏同步新名单路径，在任何参数更新前退出。两处均保留失败／实际费用，用新版本和新ID恢复，修正后四条真实16卡更新门均通过。这些不是算法训练负结果。</p><p>全量冷缓存首次内容检查晚于原定5—10分钟窗口，实际检查时间与延迟标记已保留，不回填虚假早检时间。此前四组真实16卡门均已通过；持续控制器现负责后续首次内容检查和状态告警。</p></details></section>
<section id="evidence"><h2>复查入口</h2><p>提交代码冻结，修正使用新版本和新任务ID。以下路径均位于本批任务目录；动态进度、队列退出与科学验收分别记录。</p><table class="sources"><tr><th>内容</th><th>文件</th></tr>__SOURCES__</table></section>
</main></html>'''
    frozen_rows=[]
    for group in GROUPS:
        fpath=ROOT/'selection'/group/'FINAL_SELECTION_V1.json'
        if not fpath.exists():continue
        frozen=read(fpath);eligibility=read(frozen['budget_qualification']['path'])
        edge=next((r for r in eligibility['points'] if r['first_over_boundary']),eligibility['points'][-1])
        for role,label in [('budget_selected','预算口径'),('sufficient_selected','充分训练口径')]:
            chosen=frozen[role];cost=edge['cumulative_construction_GPU_hours'] if role=='budget_selected' else read(ROOT/'selection'/group/('BUDGET_ELIGIBILITY_THROUGH_U'+format(read(frozen['full_TUNE_curve']['path'])['rows'][-1]['update'],'08d')+'.json'))['points'][-1]['cumulative_construction_GPU_hours']
            epoch=chosen['update']/read(ROOT/'configs'/group/'FORMAL_V1.json')['updates_per_epoch']
            frozen_rows.append('<tr><td>'+group+'</td><td>'+label+'</td><td>'+format(epoch,'.2f')+'</td><td>'+format(chosen['ePDMS'],'.4f')+'</td><td>'+format(cost,'.4f')+'</td><td>'+('三集合已验收，见结果表' if (ROOT/'acceptance'/group/'FINAL_SCORES_V1.json').exists() else 'TRAIN／TEST终评验收后填写')+'</td></tr>')
    if frozen_rows:
        frozen_section='<section id="frozen-current"><h2>已冻结的验证集代表</h2><p>以下学习率与代表只由完整TUNE和预声明成本／收尾规则确定。成本包含为选出代表而完成的整个候选前缀，不能只给最终选中权重所在早期轮次的成本；不含另列搜索、工程与终评。</p><table><tr><th>路线</th><th>口径</th><th>选中名义轮次</th><th>完整TUNE</th><th>构建＋选模／GPU-h</th><th>终评</th></tr>'+''.join(frozen_rows)+'</table><p class="small muted">预算参照B=199.9401 GPU-h，允许首个实际越界点，其实际超额如实显示；预算与充分课程可共享同一物理前缀，不把二者成本相加。</p></section>'
        page=page.replace('<section id="design">',frozen_section+'<section id="design">')
    page=page.replace('<section id="EC">','<section id="lr-observed"><h2>已完成的学习率筛选</h2>'+''.join(search_tables)+'</section><section id="EC">')
    signal=[]
    for group,task in [('B22-GRPO-NAT','b22_grpo_nat_LR1_pilot_train_v1'),('B22-GRPO-BAL','b22_grpo_bal_LR1_pilot_train_v4')]:
        measured=read(ROOT/'analysis/rl_signal'/group/(task+'.json'));stat=measured['statistics']
        signal.append('<tr><td>'+group+'</td><td>'+str(measured['valid_groups'])+'</td><td>'+format(stat['reward_SD_mean']['mean'],'.4f')+'</td><td>'+format(stat['zero_variance_group_fraction']['mean']*100,'.2f')+'%</td><td>'+format(stat['actual_policy_logprob_gradient_group_fraction']['mean']*100,'.2f')+'%</td></tr>')
    signal_table='<p>两组首个学习率候选的完整过程统计如下。非零logprob反传表明该组有策略分支信号，不保证净参数梯度或真实驾驶成绩改善。</p><table><tr><th>路线</th><th>有效奖励组</th><th>组内SD均值</th><th>零方差比例</th><th>非零策略logprob反传</th></tr>'+''.join(signal)+'</table>'
    page=re.sub(r'<p>已核查NAT GRPO第一候选.*?</p>',signal_table,page,count=1)
    probe=read(ROOT/'acceptance/SIGNAL_REAL16_INDEPENDENT_V1.json')
    ptext='<details><summary>独立参数梯度检查：不是只看总梯度</summary><p>原始IL上16卡各取一个训练场景，分别计算策略与参考分支的参数梯度，不做优化器更新，也不作为DDP平均后的梯度统计。策略分支在'+str(probe['policy_parameter_gradient_nonzero_scenes'])+'/16场景非零，参考分支在'+str(probe['reference_parameter_gradient_nonzero_scenes'])+'/16场景非零；零方差场景策略梯度为零、参考梯度仍可非零。</p><p>策略梯度范数均值'+format(probe['policy_norm_mean'],'.4f')+'；参考原始范数均值'+format(probe['unweighted_reference_norm_mean'],'.4f')+'，乘实际参考系数'+str(probe['actual_reference_BC_coefficient'])+'后为'+format(probe['coefficient_weighted_reference_norm_mean'],'.4f')+'。这是分支功能核查，不能当作完整训练的有效更新比例或性能结论。</p></details>'
    page=page.replace('<section id="cost">',ptext+'<section id="cost">')

    page=page.replace('<h2>工程验收进展</h2>','<h2>工程验收进展</h2><p>实际16卡保存、重启并继续更新的滚动恢复门通过。未来正式RL每64更新保存两个临时槽，仅用于恢复，不增加选模点。CPU官方评分在8／13进程下逐例相同；真实节点评分82.93→57.00秒（1022场景×五噪声），仅对尚未开始任务使用13进程，按14CPU与160CPU训练共存。CPU评分优先级调整避免GPU任务的CPU预留使其长期等待，公共设施保持不变。</p>')
    figure_record=read(ROOT/'resources/LATEST_CURVE_FIGURE.json');figure_meta=read(figure_record['source']['path'])
    svg=Path(figure_meta['figure']['path']).read_text();svg=svg[svg.index('<svg'):]
    import csv
    with open(figure_meta['CSV']['path']) as f:observed=list(csv.DictReader(f))
    curve_rows=''.join('<tr><td>'+html.escape(r['group'])+'</td><td>'+format(float(r['epoch']),'.3f')+'</td><td>'+format(float(r['ePDMS']),'.4f')+'</td><td>'+r['weights_SHA'][:12]+'</td></tr>' for r in observed)
    curves='<section id="formal-curves"><h2>正在形成的完整验证曲线</h2><p>每一点均为本检查点完整17,475场景、S0—S4平均ePDMS。下图是实际记录的学习率；横轴是85,813次有效抽样的名义轮次，均衡采样会重复困难场景，不代表独立场景数。</p><div style="max-width:100%;overflow:auto">'+svg+'</div><p>训练和异步验证仍在推进。尚缺的点保留为空，不补零；曲线不是最终选模结果，也不能据此认定充分收敛。这里只显示一个训练种子，不画成多种子稳定性。</p><details><summary>已完成完整TUNE点的数值</summary><table><tr><th>路线</th><th>名义轮次</th><th>完整TUNE</th><th>权重SHA前缀</th></tr>'+curve_rows+'</table></details></section>'
    page=page.replace('<section id="EC">',curves+'<section id="EC">')
    page=page.replace('<a href="#EC">','<a href="#formal-curves">完整验证曲线</a><a href="#EC">')
    page=page.replace('</style>','svg{display:block;width:100%;height:auto}</style>')
    from b22_report_outcomes_fragment_v1 import fragment
    page=page.replace('<section id="design">',fragment()+'<section id="design">')
    page=page.replace('<a href="#design">','<a href="#accepted-outcomes">完整终评与群体变化</a><a href="#design">')
    from b22_report_cost_fragment_v1 import fragment as cost_fragment
    page=page.replace('<section id="cost">',cost_fragment()+'<section id="cost">')
    page=page.replace('<a href="#cost">','<a href="#accepted-costs">已验收费用与训练规模</a><a href="#cost">')
    from b22_report_formal_signal_fragment_v1 import fragment as formal_signal_fragment
    page=page.replace('<section id="EC">',formal_signal_fragment()+'<section id="EC">')
    page=page.replace('<a href="#EC">','<a href="#formal-signal">正式RL信号统计</a><a href="#EC">')
    from b22_report_budget_fragment_v1 import fragment as budget_fragment
    page=page.replace('<section id="reference">',budget_fragment()+'<section id="reference">')
    page=page.replace('<a href="#reference">','<a href="#budget-delivery">同预算独立交付</a><a href="#reference">')
    page=page.replace('__TIME__',stamp()).replace('__ROWS__',''.join(rows)).replace('__SOURCES__',sources)
    from b22_report_stage2_fragment_v1 import fragment as stage2_fragment
    page=page.replace('<section id="design">',stage2_fragment()+'<section id="design">')
    page=page.replace('<a href="design">','<a href="stage2-s0">S0反馈与新成本</a><a href="design">')
    page=page.replace('<a href="#design">','<a href="#stage2-s0">S0反馈与新成本</a><a href="#design">')
    out=W/'doc/work-output/1115-cold_start_posttraining_comparison_batch22/cold_start_comparison.html'
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(page)
    assert all((ROOT/p).exists() for _,p in links)
    save(ROOT/'resources/REPORT_SCAFFOLD_V16.json',dict(status='PARTIAL_REPORT_TRAINING_CURVES_AND_ENGINEERING_NOT_FINAL_SELECTION',time=stamp(),
        report=ref(out),no_final_representative_result_claim=True,reference=ref(ROOT/'manifests/G1_REFERENCE_V1.json')),replace=True)
    print('B22_REPORT_SCAFFOLD_WRITTEN',str(out),flush=True)

if __name__=='__main__':main()
