"""One coherent Chinese report of both batches of the IL/v2 core ablations."""
from pathlib import Path
import argparse
import base64
import datetime
import hashlib
import html
import json
import os
import statistics
from comprehensive_data_v1 import load,read,ref,optional,ROOT,B16,X,POPS,REPEAT_LABELS
from comprehensive_figures_v1 import build as figures
from comprehensive_quality_groups_v1 import compute as quality_groups
from comprehensive_compute_cost_v1 import compute as compute_cost
from comprehensive_transfer_summary_v1 import compute as transfer_summary

OUT=B16.parent/'doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html'
CSS='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f3f6f9;color:#20374b;font:15px/1.8 system-ui,-apple-system,"Microsoft Yahei",sans-serif}nav{position:fixed;inset:0 auto 0 0;width:226px;padding:30px 22px;background:#142f46;color:#fff;overflow:auto}nav b{font-size:18px}nav a{display:block;margin:17px 0;color:#d0e0ed;text-decoration:none;font-size:14px}main{margin-left:226px;max-width:1510px;padding:35px 30px 90px}header{padding:18px 5px}h1{font-size:32px;line-height:1.4;margin:9px 0 16px}h2{font-size:23px;margin:0 0 16px}h3{font-size:18px;margin-top:24px}p{margin:12px 0}section{background:#fff;border:1px solid #dde6ee;border-radius:12px;padding:26px;margin:22px 0;scroll-margin-top:18px}.note{background:#edf4fa;border-left:4px solid #42789b;padding:14px 18px}.warning{background:#fff6df;border-left:4px solid #c39a44;padding:14px 18px}.muted,figcaption{font-size:13px;color:#657e90}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.card{background:#edf5f2;padding:18px;border-radius:8px}.card strong{font-size:27px;display:block;color:#285e4d}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}th,td{padding:10px 9px;border-bottom:1px solid #dfe7ee;text-align:center;vertical-align:middle}th{background:#edf3f8;color:#294d67;white-space:nowrap}th.left,td.left{text-align:left}tr.main{background:#eaf4ed;font-weight:600}td.pending{color:#8b713d}details{border:1px solid #dce5ed;padding:13px 17px;border-radius:7px;margin:15px 0}summary{font-weight:600;cursor:pointer}code{font-size:12px;word-break:break-all}pre{font-size:12px;max-height:500px;overflow:auto;background:#f7f9fb;padding:12px;white-space:pre-wrap}figure{margin:20px 0}img{display:block;max-width:100%;height:auto;margin:auto}figcaption{margin-top:8px;text-align:center}.flow{display:flex;flex-wrap:wrap;align-items:center;gap:9px}.flow b{background:#edf3f8;border:1px solid #d9e5ed;padding:13px;border-radius:7px}.flow span{color:#6b879c}a{color:#2d6a96}footer{margin:25px 5px;color:#708596;font-size:13px}@media(max-width:950px){nav{position:relative;width:100%;display:flex;gap:13px;flex-wrap:wrap;padding:15px}nav a{margin:0}main{margin:0;padding:20px 12px}.cards{grid-template-columns:1fr}h1{font-size:26px}section{padding:18px}}'''

def h(value):return html.escape(str(value))
def f(value):return '—' if value is None else f'{value:.4f}'
def d(value):return '—' if value is None else f'{value:+.4f}'
def interval(values):return '—' if values is None else '['+f'{values[0]:+.4f}, {values[1]:+.4f}'+']'
def table(headers,rows):
    left={i for i,name in enumerate(headers) if name in ['配置','路线','部分','冻结模型','同配方三训练seed迁移','预声明路线','实际设置','可支持的判断','不能据此宣称','模型','评价口径','区间统计单位','输入与训练信息','目的','可复核记录','改变的部分','保持不变','当前证据边界','训练','部署读出','回答的问题','共同条件','同配方三训练seed迁移','入口','用途／身份']}
    return '<div class="scroll"><table><thead><tr>'+''.join('<th'+(' class="left"' if i in left else '')+'>'+h(x)+'</th>' for i,x in enumerate(headers))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td'+(' class="left"' if i in left else '')+'>'+str(x)+'</td>' for i,x in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def details(title,body):return '<details><summary>'+h(title)+'</summary>'+body+'</details>'
def evidence(rows):return details('来源、完整结果与独立验收记录',''.join('<p><code>'+h(m['receipt']['path'])+'</code><br><span class="muted">SHA256 '+h(m['receipt']['sha256'])+'</span></p>' for m in rows))

def main(strict):
    data=load();core=data['main'];base=data['base'];models=data['models']
    if strict:assert not data['missing'],data['missing']
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    work=ROOT/'analysis/report_builds'/stamp;work.mkdir(parents=True,exist_ok=False)
    save=lambda path,value:Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    save(work/'NORMALIZED_EVIDENCE.json',data)
    groups=quality_groups(data);save(work/'QUALITY_GROUPS.json',groups)
    costs=compute_cost(data);save(work/'TRAINING_COST.json',costs)
    transfer=transfer_summary(data);save(work/'TRANSFER_SUMMARY.json',transfer)
    plots=figures(data,work/'figures');plotmap={row['name']:row for row in plots}
    def image(name):
        row=plotmap[name];encoded=base64.b64encode(Path(row['path']).read_bytes()).decode()
        return '<figure><img src="data:image/png;base64,'+encoded+'" alt="'+h(row['title'])+'"><figcaption>'+h(row['title'])+'。数字来自本页列出的独立验收记录；待验收项留空，不以零填充。</figcaption></figure>'
    def take(group):return [m for m in models if m['group']==group]
    def result_table(rows,mainrow=True,full=False):
        columns=['配置','选择约束','TRAIN普通','TUNE普通','TEST普通','TEST−Base','TEST−主方法','对应约束Oracle','会话配对95%区间']
        lines=[]
        for m in ([core] if mainrow else [])+rows:
            values=m['metrics'];value=values['TEST']
            constraint='当前噪声重选' if m.get('selection')=='per_execution' else '不选择' if m['group']=='DIRECT_A_DRIVING' and m.get('K')==0 else 'S0固定'
            lines.append([h(m['label']),constraint]+[f(values[p]) for p in POPS]+[
                d(value-base['metrics']['TEST']),d(value-core['metrics']['TEST']),f(m.get('Oracle',{}).get('TEST')),interval(m.get('CI'))])
        text=table(columns,lines) if lines else '<p class="warning">该组尚待完整科学验收；不以工程冒烟或Oracle代替普通模型。</p>'
        if full:
            text+=table(['配置','TRAIN Oracle','TUNE Oracle','TEST Oracle'],[
                [h(m['label'])]+[f(m.get('Oracle',{}).get(p)) for p in POPS] for m in ([core] if mainrow else [])+rows])
        return text
    state='完整科学验收后定稿' if strict else '计算期间进度稿：只填已验收结果'
    body='<header><p class="muted">第十六批 · 第一、二阶段完整消融与对照 · '+state+'</p><h1>表征修复为什么有效，哪些设计真正重要？</h1><p>本报告围绕一个固定的IL／NAVSIM v2主方法，分别检查修复经验的来源、方向与容量，以及如何把库中的可修复机会兑现为实际驾驶收益。表中已填入的普通成绩均完成各自需要的反馈、匹配训练和真实联合策略评价；未验收项明确留空，特权Oracle单独列出。</p></header>'
    body+='<section id="baseline"><h2>共同基准：先固定方法，再解释差异</h2><div class="cards"><div class="card">IL Base TEST<strong>'+f(base['metrics']['TEST'])+'</strong>单前视，原模型不作表征修复</div><div class="card">冻结主方法 TEST<strong>'+f(core['metrics']['TEST'])+'</strong>D48／K32／λ1，训练seed20261027／E4</div><div class="card">相对Base<strong>'+d(core['metrics']['TEST']-base['metrics']['TEST'])+'</strong>完整12,146例，S0—S4均分</div></div><p class="note">主配置由冻结时全部已测普通IL／v2路线中的最高单阶段TEST观察确定。消融内部用完整TUNE选epoch；既有TEST已反复参与研究，不能称新的独立盲测，也不能把最高观察写成跨模型TUNE选出的代表。</p>'
    body+='<div class="flow"><b>同场景GT辅助优化</b><span>→</span><b>384维差分方向分32组</b><span>→</span><b>共同D48内拟合修复映射</b><span>→</span><b>32专家＋Base</b><span>→</span><b>A3行为预览</b><span>→</span><b>前视联合选择</b><span>→</span><b>一次原G5</b></div>'
    reproduction=data['detailed_main_reproduction']
    body+='<p>本页回答各设计为什么有用；需要逐步重建正式主方法时，配套的<a href="../1106-il_v2_k32_cross_benchmark_evaluation/k32_main_workflow.html">完整主工作流与操作规程</a>已独立验收，覆盖原始输入、GT优化、构库、初始化、训练、选模、评价与部署。文件路径：<code>'+h(reproduction['report']['path'])+'</code>。</p>'
    body+=details('从正式方法规程定位到本批每个消融的复现入口',table(
        ['入口','用途／身份'],[
            ['完整逐步规程','<code>'+h(reproduction['report']['path'])+'</code>'],
            ['可机读主方法定义','<code>'+h(reproduction['method_spec']['path'])+'</code>'],
            ['当前冻结比较基准','<code>'+h(B16/'resources/NEW_BASELINE.json')+'</code>'],
            ['本批各实验的实际配置、权重与评价记录','每行独立验收记录在末尾完整证据折叠块列出；其config、source、library和result字段绑定具体文件与SHA。'],
            ['公共队列的实际操作和资源核验','<code>/mnt/workspace/DSW-DLC工作流.md</code>及<code>/mnt/workspace/compute-pool/README.md</code>；正式计算从公共队列动态领取，不照抄历史实例ID。']])+        '<p>主方法规程及其方法定义保持冻结，本报告不另创一套基线或训练课程。需要复现某个消融时，从该行配置所绑定的库及真实反馈开始，按同一声明初始化独立训练A3与F，再用完整TUNE选轮和官方联合策略评价；不将换库后的旧选择器结果冒充端到端消融。</p>')
    body+=table(['共同条件','实际设置'],[
        ['数据划分','TRAIN 85,813；TUNE 17,475；TEST 12,146；均为真实数据，无CEM、无合成数据'],
        ['高质量配对','2,386个真实TRAIN配对；2,369初始端点＋17个A64端点；基模、指标和实际行为身份一致'],
        ['修复构建','384维归一化配对差分做未中心化SVD；全384维方向分组；主库32项实际均为固定中心映射'],
        ['物理控制','同一完整Token RMS标尺D0、原生alpha／cap、有效Token掩码；λ同时缩放修复量与限幅'],
        ['A3训练','原G复制初始化＋零初始化噪声适配；32,768个共同TRAIN教师场景；4轮，全局批量32'],
        ['F训练','Nav1评分初始化；仅当前前视场景；六分项BCE＋分差加权排序；完整TRAIN 4轮，全局批量64'],
        ['最终执行','A3仅提供候选行为摘要。选中后从头运行原G5；A3不是原G的可复用前缀。']])
    body+=result_table([],True,True)+details('为什么必须区分Oracle、普通选择和不同噪声协议','<p>默认普通模型只用S0部署可见信息选择一个场景固定专家，再沿用于S0—S4。Oracle在各候选五噪声均分及相邻EC联合约束下事后选择，不能当作部署成绩，也不是整个子空间的理论表达上限。选择变更后，按实际相邻策略重算EC，不拼接独立候选分数。相邻关系在本口径下形成链，Oracle用动态规划联合选择整条链的候选；固定专家版本先对五噪声取平均边权，逐次版本则分别对每个噪声求解，因此不是忽略EC的逐行取最大，也不是启发式坐标搜索。</p><p>Base多采样的正常基线在每次看到当前候选后重选；同编号的新噪声轨迹不代表同一修法。本报告同时补了修复实际轨迹的当前噪声重选，对齐候选来源比较。它们与固定S0主方法的差别包含决策时机与标签变化，不能全部归因于候选本身。</p>')+'</section>'
    body=body.removesuffix('</section>')+details('修复映射、物理幅度和Base零专家','<p>令U为384×D的共同正交基，q<sub>k</sub>为已拟合映射给出的D维修复坐标。实际物理偏置为 δ<sub>k</sub>＝λ·clip<sub>RMS≤2D0</sub>(2Uq<sub>k</sub>)；仅在原有效Token掩码上写回：Z′<sub>k</sub>＝Z0＋M⊙δ<sub>k</sub>。Base固定δ0＝0。原生alpha＝2与整体力度λ是不同参数，不能把λ1误读为取消原生alpha。整体力度同时缩放修复量和限幅。</p><p>主库q<sub>k</sub>是固定中心；强K1的q由当前场景的标准化坐标经MLP产生。方法允许一般修复映射，不能把全部研究路线都定义成固定向量。全384维分组在投影前确定，维度实验保持成员相同，仅改变拟合空间及其产生的实际方向。</p>')+'</section>'
    body=body.removesuffix('</section>')+details('三类监督各自教什么，避免把不同教师混为一谈',table(
        ['部分','输入与训练信息','目的'],[
            ['构建修复经验','同场景原始表征与GT轨迹辅助优化的表征；按真实质量规则保留配对。','找到哪些共享修改能改善原模型。'],
            ['A3行为预览','当前候选表征、车辆条件与预定噪声；目标是该分支冻结原G5的实际终态。','预测原模型打算怎么开，不是直接把每个候选都拟合成GT轨迹。'],
            ['F联合选择','候选预览、当前前视及既有状态；监督来自候选实际运行后的六分项与相对好坏。','判断哪一种修法更值得执行。']])+        '<p>GT只在离线构建配对时提供辅助；模拟评分只作为离线标签。部署不读取GT、真实候选评分或事后赢家。原VLM、接口和最终原G始终冻结；A是另外训练的副本，F是适配的评分交互与六分项头。</p>')+'</section>'
    main_groups=next(row for row in groups['rows'] if row['group']=='MAIN' and row['population']=='TEST')
    body=body.removesuffix('</section>')+'<h3>总体收益来自哪里，付出了什么损伤？</h3>'+table(
        ['原Base五噪声质量组','TEST场景数','组内Base','组内主方法','组内增量','对全TEST增量贡献'],
        [[h(row['group']),row['scenes'],f(row['Base_ePDMS']),f(row['selected_ePDMS']),d(row['delta_Base']),d(row['population_contribution'])] for row in main_groups['groups']])+\
        '<p>分组仅依据同一原IL Base五噪声均分，保留自然场景比例；各组贡献之和严格等于总增量。总体变好不等于每组、每个场景都无损伤。</p></section>'
    body+='<section id="pairs"><h2>一、修复经验的结构是否重要？</h2><p>先检查“从哪里学到修法”，再讨论选择器。打乱配对保持两侧样本边际但破坏同场景对应；随机分组保持组大小；随机384维偏置完全独立于配对与评分。三类均保留全部三个预先固定构库seed，不拿最差随机库代替平均现象。</p>'+image('front_structure')
    for group,title in [('A1_SHUFFLE','同场景对应'),('A3_RANDOM_GROUP','按修复方向分组'),('A4_RANDOM384','独立随机方向能否代替学得方向')]:
        rows=take(group);values=[m['metrics']['TEST'] for m in rows]
        body+='<h3>'+title+'</h3>'+result_table(rows)+('<p>三个构库结果的TEST范围为'+f(min(values))+'—'+f(max(values))+'。这是构库随机性，不能冒充同一库的三个训练种子。</p>' if values else '')+evidence(rows)
    body+='<p class="note">随机384偏置的事后上限约90.0—90.1，已低于主方法普通选择的91.0365：在这套匹配幅度的候选菜单下，差距首先出现在“有没有足够好的修法”。随机库仍高于Base，不能写成完全无效；也不能仅凭这一项证明所有随机或其他子空间必然无效。</p><h3>GT拟合误差能否代替真实驾驶质量选择？</h3><p>沿用同一个实际保存的优化端点池，以轨迹GT拟合误差选端点和配对，取消该分支的ePDMS入库补筛；重新拟合空间、专家、A与F。比较的是质量选择策略，配对场景组成变化也是策略的一部分。</p>'+result_table(take('GT_QUALITY'))+evidence(take('GT_QUALITY'))+details('共同候选池与结论边界','<p>端点池覆盖3,926个原始IL失败场景和133,827个已保存端点。GT分支选择2,386对，与原质量选择的2,386对有1,578场景重叠。原A64尝试预算受当时真实质量反馈影响，因此不能声称整个池的形成从未使用ePDMS。后续匹配A/F训练仍使用真实行为反馈；本项没有取消评分监督。</p>')+'</section>'
    gt_rows=take('GT_QUALITY')
    if gt_rows:
        gt=gt_rows[0]
        body=body.removesuffix('</section>')+'<p class="note">按GT拟合误差选择仍保留较强修复：普通TEST为'+f(gt['metrics']['TEST'])+            '，较Base提高'+d(gt['metrics']['TEST']-base['metrics']['TEST'])+'；相对主方法为'+d(gt['metrics']['TEST']-core['metrics']['TEST'])+            '，会话配对区间'+interval(gt['CI'])+'。对应TEST事后上限为'+f(gt['Oracle']['TEST'])+            '，主库为'+f(core['Oracle']['TEST'])+'。这支持在本配方中用真实质量进一步筛选的增量价值，不能写成“只用GT就没有修复价值”。目前本项只有一个训练seed，而且配对构成随选择策略一起改变。</p></section>'
    body+='<section id="space"><h2>二、子空间提供了什么，而不是必须保留多少维？</h2><p>维度实验保持配对、原全384维方向分组、固定中心族、力度与物理RMS控制不变。D1／2／3／4／8／12／16／24／48／96／192使用同一次SVD的嵌套列；D384不投影。这一组直接回答当前构库配方的空间约束，不夹带另一套E1归一化或筛选规则。</p>'+image('dimensions')+result_table(sorted(take('A2_DIMENSION'),key=lambda m:m['dimension']),full=True)
    ultralow=optional(B16/'resources/DIMENSION123_DSW_ACCEPTANCE_V1.json')
    if ultralow:
        body+=details('极低维的候选退化与控制变量','<p>保留原32个簇及33候选联合评分，不重聚类或人为增加方向。D1的固定中心投影后只有正负两个非零偏置，加Base一共3种实际干预；D2、D3各有33种。重复方向是这套极低维固定中心构库的自然结果，因此不能把D1解释为仍具有32种独立修法。联合评分仍处理33个候选，所以它也不等同于另行训练的K2基线。三组均独立获取真实反馈并重新训练A/F，物理RMS与主方法一致。空间虽然嵌套，但每个维度都重算并重新定标固定中心，候选库本身并不逐级包含；Oracle和普通分数不要求随维度单调增加。</p>')
        body+='<p class="muted">D1的分项与排序损失同样保留33个槽位，重复候选仍重复计入；它不是对三个不同候选作均衡训练。该差别是当前极低维构库自然退化的一部分，不额外声称所有一维选择结构都会得到相同成绩。</p>'
    dimension_geometry=data.get('dimension_library_geometry')
    if dimension_geometry:
        geometry_rows=dimension_geometry['rows'];full=next(r for r in geometry_rows if r['dimension']==384)
        body+=details('为什么高维结果接近？先检查实际专家是否已经相近',
            '<p>本批主库是32个固定384维偏置，因此即便不投影，这32个向量张成的空间也至多32维。“全384维拟合”不等于实际输出遍历384个独立方向。直接读取各库物理向量，D384与D48的对应专家平均余弦为'+f(full['matched_expert_cosine_mean'])+'，D384专家仅'+f(100*full['bank_energy_outside_original_D48_fraction'])+'%的总平方能量落在原D48之外。这是高维结果接近的一项结构解释，不是动作头必然忽略所有额外方向的证明。</p>'+
            table(['拟合维度','专家矩阵秩（相对阈值10⁻⁶）','非零专家不同向量数','对应主专家平均余弦','平均偏置差RMS','原D48外平方能量%'],[
                [r['dimension'],r['bank_rank_at_relative_1e6'],r['unique_float32_experts'],f(r['matched_expert_cosine_mean']),
                 f(r['mean_expert_difference_RMS']),f(100*r['bank_energy_outside_original_D48_fraction'])] for r in geometry_rows])+
            '<p>这份诊断不使用轨迹或PDMS标签，不新增选模。它适用于本批固定中心家族，不能据此断言条件MLP在全空间拟合时也不会过拟合；同样，先用GT配对提取共享修复规律的价值，不应被夸大成“必须恰好48维”。</p>')
    body+='<p class="note">D4 TEST为90.7884，较主方法下降0.2481，会话配对区间[-0.4081, -0.0797]；压得过窄确实丢失有效修复。D8及以上多项结果接近，D16的最高观察也没有稳定超过主方法的证据。D24—384普通TEST跨度约0.0085，当前结果不支持“D48是唯一必要维度”或“全维必然严重过拟合”。</p><h3>相同48维，学习到的空间是否优于独立随机空间？</h3><p>三个独立384×48高斯矩阵正交化；不在原D48内旋转，也不刻意取正交补。原配对、全维分组和物理预算保持，重新拟合映射并走完整端到端链路。</p>'+result_table(take('RANDOM_D48'))+evidence(take('RANDOM_D48'))
    random_spaces=take('RANDOM_D48')
    if len(random_spaces)==3:
        ordinary=[row['metrics']['TEST'] for row in random_spaces]
        ceilings=[row['Oracle']['TEST'] for row in random_spaces]
        body+='<p class="note">三个独立随机D48的普通TEST范围为'+f(min(ordinary))+'—'+f(max(ordinary))+            '，对应Oracle为'+f(min(ceilings))+'—'+f(max(ceilings))+'；学得D48主方法分别为'+f(core['metrics']['TEST'])+            '和'+f(core['Oracle']['TEST'])+'。保持维数、簇成员与物理幅度后，候选覆盖与普通兑现的变化可在这里分开看。它检验的是所学方向与这组三个独立随机空间的差别，不能与“D48比所有更高维都更必要”或“已证明去噪”混为一谈。</p>'
    geometry=data['geometry']
    if geometry:
        body+='<h3>样本扰动下的几何稳定性</h3>'+table(['维度','有效专家重采样','缺失','相对全样本角度中位数','角度P90','两次重采样角度中位数'],[[row['dimension'],row['valid_expert_draws'],row['missing_expert_draws'],f(row['angle_to_full_reference_median'])+'°',f(row['angle_to_full_reference_P90'])+'°',f(row['pairwise_angle_median'])+'°'] for row in geometry['rows']])+'<p>64次按会话重采样、同一抽样、固定簇成员、还原到384维比较，避免把SVD符号和坐标旋转当成不稳定。三种维度都存在约11—12度的样本变化；D48略小，但这只是当前重采样条件下的几何量，不能单独证明去掉的是噪声或驾驶更好。</p>'
    body+='</section><section id="capacity"><h2>三、需要多少专家，单个强修复器是否足够？</h2><p>先用同一固定中心族比较K，再给K1提供更强的条件映射。不能用弱K1中心与多专家的差距，直接宣称“一个网络无法表达多种修法”。</p>'+result_table(sorted(take('A5_K'),key=lambda m:m['K']))
    body+='<h3>强K1：容量、拟合与力度</h3><p>两套网络为48→256→256→48（90,672参数）和48→512→512→48（312,368参数）。读取当前接口均值，输出随场景变化的修复；每套部署候选始终只有Base＋一个映射。拟合使用IL本身的同场景配对，不移植旧RL样本名单。</p>'+image('strong_K1')+result_table([m for m in take('STRONG_K1') if m.get('seed')==20261027],full=True)
    first_K1=[row for row in take('STRONG_K1') if row.get('seed')==20261027]
    if len(first_K1)==6:
        ceilings=[row['Oracle']['TEST'] for row in first_K1]
        if max(ceilings)<core['metrics']['TEST']:
            body+='<p class="note">这六套强K1的TEST事后上限为'+f(min(ceilings))+'—'+f(max(ceilings))+                '，即使看真实分数在Base与该条件映射之间选，最好仍低于主方法普通选择的'+f(core['metrics']['TEST'])+                '。因此，当前差距不只是F没有选好，已出现在这些单映射能提供的修复覆盖中。它支持当前多修法库的实际价值，不证明任意更强或读取更多信息的单网络在理论上都无法实现同样修复。</p>'
    body+=details('如何避免给强K1额外的测试集选优机会','<p>在TRAIN内按会话隔离INNER/CAL：两宽度、两个拟合初始化，同一路径2,000／8,000／16,000步端点。CAL用2,048个自然分布加权TRAIN场景的实际G五噪声反馈选初始化与端点，再ALLTRAIN重拟合。每宽只展开λ1／1.5／2三个完整A/F工作流；按完整TUNE选力度。三力度首轮全部保留，最终选择的力度再补seed26／28。额外力度、拟合容量与预算明确列出，不称与固定中心的纯参数量消融。</p>')
    physical=optional(ROOT/'analysis/strong_K1_physical_v2/COMPLETE.json')
    if physical:
        cal=read(ROOT/'S203_K1/CAL_SELECTION_V1.json')
        body+=details('强K1的拟合过程、实际干预大小与限幅',table(
            ['宽度','拟合seed','更新数','INNER拟合池归一化MSE','CAL自然加权修复边际收益'],
            [[row['width'],row['seed'],row['updates'],f(read(row['checkpoint']['path'])['training_normalized_MSE']),
              d(row['weighted_population_marginal'])] for row in cal['candidates']])+            table(['宽度','ALLTRAIN拟合步','归一化拟合MSE','拟合用时/秒'],
                [[row['width'],point['step'],f(point['training_MSE']),f(point['seconds'])]
                 for row in physical['fits'] for point in row['curve']])+            table(['宽度','力度','范围','384维偏置RMS中位数','RMS P95','RMS限幅','触及限幅边界比例'],
                [[row['width'],row['dose'],pop['population'],f(pop['physical_RMS_P50']),
                  f(pop['physical_RMS_P95']),f(row['physical_RMS_cap']),f(pop['fraction_at_clip_boundary']*100)+'%']
                 for row in physical['rows'] for pop in row['populations']])+            '<p>CAL只在留出TRAIN会话上选择拟合初始化与2k／8k／16k端点，表内边际收益不是普通模型最终ePDMS。ALLTRAIN曲线直接取保存的拟合状态，不补画未记录步数。RMS是在384维接口坐标中计算，单位不是米。K1的实际输出会随场景缩小：两宽在λ2时TEST的RMS中位数约0.2043／0.2603，低于主库固定中心约0.4267；没有把条件输出强行单位化。六库低上限不能进一步把方向误差与幅度收缩完全分开，也不排除另设幅度规则的改进。K1修复器读取的是接口均值的48维坐标，不是一个读取全部场景证据的任意强生成网络；这里是声明映射与候选结构的比较，不是单纯参数量消融。触边率不冒充裁剪前请求幅度。完整TUNE随后只选择两宽度各自的力度，TEST不参与上述选择。</p>')
    if data['K1_selection']:body+=table(['宽度','TUNE选定力度','选定TUNE'],[[row['width'],row['dose'],f(row['TUNE_ePDMS'])] for row in data['K1_selection']['selected']])
    body+='<h3>构库经验数量与容量的交互</h3><p>25%／50%／75%使用嵌套会话平衡的597／1,193／1,790对，各自重拟空间与K4／8／32分组；100%复用身份匹配的现有完整结果。这里改变的是拟合修复经验的数量，A仍曝光32,768教师场景、F仍使用完整TRAIN。物理尺度D0也沿用100%配对得到的固定标量，以排除力度变化；所以这是方向和分组拟合的经验量诊断，不能说成整套方法只用了25%训练数据，或完全隔离其他配对信息的从零少样本训练。</p>'+image('data_capacity')+result_table(sorted(take('DATA_K'),key=lambda m:(m['fraction'],m['K'])),False,True)

    subset_comparison=optional(ROOT/'analysis/DATA_SUBSET_WITHIN_K_V1.json')
    if subset_comparison:
        body+=details('固定K后，缩减配对量相对全量究竟损失多少？',table(
            ['专家数K','配对比例','TRAIN差值','TUNE差值','TEST差值','TEST会话配对95%区间'],
            [[row['K'],str(int(row['fraction']*100))+'%']+[d(p['delta']) for p in row['populations']]+
                [interval(row['populations'][2]['session_paired95'])] for row in subset_comparison['rows']])+
            '<p>每一行相对同K的100%配对参考，而不是一律减K32主方法。K32三种配对量的TEST差分别约+0.0026／−0.0055／+0.0081，会话区间均跨零；K4的25%配对较全量约−0.1909，其区间不跨零。未观察到统一的单调数据量趋势，不能从K32结果推断所有容量下都不需要更多经验。区间按会话重采样5,000次、场景内先平均五噪声；不覆盖训练seed及重新抽取配对池的不确定性，也不是正式非劣检验。所有行均保留，不选择最有利的数据量。</p>')

    subset_geometry=optional(ROOT/'analysis/DATA_SUBSET_LIBRARY_GEOMETRY_V1.json')
    if subset_geometry:
        body+=details('少量配对是否恢复了同一套专家？只读几何诊断',table(
            ['配对比例','配对数','一对一方向余弦均值','方向余弦最小值','空间主角余弦平方均值','新偏置在原D48外的能量'],
            [[str(row['percent'])+'%',row['pairs'],f(row['mean_one_to_one_signed_cosine']),
              f(row['minimum_one_to_one_signed_cosine']),f(row['normalized_subspace_overlap']),
              f(100*row['subset_bank_energy_outside_original_D48'])+'%'] for row in subset_geometry['rows']])+
            '<p>不同数据量重新聚类，专家编号不再对应；先做最大化有符号余弦的一对一匹配，再比较真实384维偏置。空间量是两套48维基之间主角余弦的平方平均，不是“共有维度的比例”。25%配对的匹配方向余弦均值约0.7175，所以普通分接近也不能说每个专家已被精确复现。这里只描述构库几何，不读取轨迹或质量标签，不选择新库，也不把静态接近直接归因为驾驶质量接近。</p><p><code>'+h(ROOT/'analysis/DATA_SUBSET_LIBRARY_GEOMETRY_V1.json')+'</code></p>')
    body+='</section>'
    body+='<section id="selection"><h2>四、如何把修复机会兑现为普通收益？</h2><p>这一部分将候选库保持不变，区分行为材料、选择规则和最终执行器。单纯看到某种材料更准确，并不自动说明最终策略更好；更不能用Oracle代替普通模型。</p>'+image('selection_controls')
    body+='<h3>A预览、实际轨迹和Base多采样</h3>'+result_table(take('ACTUAL_FIXED')+take('ACTUAL_NORMAL')+[m for m in take('BASE_SAMPLING') if m['seed']==20261027]+take('A6_DIRECT')+take('A7_OFFICIAL'))
    sampling_source=optional(ROOT/'resources/S202_SOURCE_ACCEPTANCE_V1.json')
    repair_source=optional(ROOT/'resources/S201_CURRENT_NOISE_ORACLE_V1.json')
    if sampling_source and repair_source:
        sampling={row['population']:row for row in sampling_source['primary_Oracle_rows']}
        repair={row['population']:row for row in repair_source['rows']}
        body+='<h3>候选覆盖：即使完美挑选，纯噪声采样能到哪里？</h3>'+table(
            ['范围','修复33候选：逐噪声Oracle','Base33采样：逐噪声Oracle','Base固定索引Oracle（仅诊断）','主方法普通分'],
            [[p,f(repair[p]['per_execution_Oracle']),f(sampling[p]['per_execution_Oracle']),
              f(sampling[p]['fixed_index_Oracle_diagnostic']),f(core['metrics'][p])] for p in POPS])+\
            '<p class="note">Base33在更宽松的逐噪声事后选择下，TEST上限'+f(sampling['TEST']['per_execution_Oracle'])+\
            '仍低于主方法的普通'+f(core['metrics']['TEST'])+'。在这组预先固定的33条采样候选中，仅改进评分器仍无法达到主方法，修复候选本身提供了额外价值。结论限定于该有限采样池，不推广到所有N或所有随机采样方法。</p>'+\
            '<p>把S0采样索引强行固定用于其他噪声，会把Base上限进一步压到'+f(sampling['TEST']['fixed_index_Oracle_diagnostic'])+\
            '，因此该数只作诊断，不能用于削弱正式best-of-33基线。主比较始终允许当前候选重选，并使用匹配的逐噪声监督。</p>'
    body+='<p>同库实际轨迹＋匹配F的固定S0 TEST为91.0087，当前噪声重选为91.0670；相对主方法的会话区间都跨零，当前没有显示明确优越性。前者保持主方法的决策约束；后者用于和正常Base best-of-33对齐，不能把其增量全归因于轨迹材料。</p>'+details('三个评分系统的身份必须分开','<p>主方法与实际轨迹匹配F均使用Nav1初始化、相同当前前视输入和相同六头结构。匹配F重新训练，不能把未适配的F_A直接换输入作为唯一结论。Base采样采用自身真实候选反馈和实际可见噪声标签，每次联合评分全部33候选，不通过单候选旧分数拼接。</p><p>官方参照采用完整Nav2_10epochs权重＋官方v2系数及原生四视角，不做训练、前视适配或校准。旧Nav1权重＋v2系数＋前视裁剪的88.8688只作归档迁移诊断，不进入正式官方对照主表。官方参照同时改变权重和视野，不是纯“实际轨迹与内部表征”的因果比较。</p>')
    aligned=optional(ROOT/'resources/S201_S202_NORMAL_SOURCE_COMPARISON_V1.json')
    if aligned:
        body+='<h3>相同逐次选择规则下，比较修复候选与噪声候选</h3>'+table(
            ['范围','修复实际轨迹＋匹配F','Base33采样＋匹配F','修复−Base33','会话配对95%区间'],
            [[row['population'],f(row['repair_actual_ePDMS']),f(row['Base33_actual_ePDMS']),d(row['repair_minus_Base33']),
              interval(row['session_paired_95pct'])] for row in aligned['rows']])+\
            '<p>两者均每次读取当前33条实际轨迹、联合评分、直接输出获选轨迹，F结构、初始化、训练seed及曝光一致。这个比较比“固定S0修复”对“当前噪声Base采样”更能区分候选来源；实际成本另测，不把等候选数称为等FLOPs。</p>'
    body+='<h3>预览是否必须保留原G作最终执行？</h3>'+result_table(take('DIRECT_A_DRIVING')+take('NATIVE_PREFIX3'))+details('三项角色对照的控制方式','<p>S2-10保持Base不干预，直接执行其A3轨迹，不进行专家选择。S2-11固定主方法的S0选择，执行同分支A3；在线时仍真实生成全部候选摘要并联合选择，不能在计时中读取缓存选择。两项都重新模拟A3的实际轨迹、重算全政策EC，不查原G评分来代替。</p><p>S2-12冻结原G，读取80／60／40三次更新后的原生x3，重新训练F，最终执行原G五步。原生x3与A3的80／40／0课程、权重及用途都不同。只有原G自身已执行的前缀才允许经一致性验证后接续20／0；A3绝不充当前缀。</p>')+'</section>'
    if data['S210_S211']:
        policies=data['S210_S211']['populations']['TEST']['policies']
        body=body.removesuffix('</section>')+'<p class="note">不修复时，直接Base A3的TEST为'+f(policies[0]['ePDMS'])+'；固定主选择后执行A3为'+f(policies[1]['ePDMS'])+'，相对原G执行的主方法差'+d(policies[1]['delta_main'])+'，会话区间'+interval(policies[1]['session_paired_main_95pct'])+'跨零。收益主要随修复与选择出现；当前结果不支持“必须再运行原G才能保住分数”。同样，这不是预先设定非劣界的等效性证明，也尚无该直接A3策略的闭环迁移复验，冻结主配置不据此自动更换。</p></section>'
    if data['S210_S211']:
        direct=data['S210_S211']['populations']
        body=body.removesuffix('</section>')+details('直接执行A3：五噪声质量与同分支G5的几何误差',table(
            ['范围','执行策略','S0','S1','S2','S3','S4','平均XY点距离/m','环形航向MAE/rad'],
            [[p,h(row['policy'])]+[f(value) for value in row['per_noise']]+[
                f(row['mean_XY_error_to_same_branch_G']),f(row['mean_circular_heading_error_to_same_branch_G'])]
             for p in POPS for row in direct[p]['policies']])+            '<p>XY指标为每个时刻平面欧氏距离的均值，五噪声同场景、同实际修复分支配对；与前述材料表的坐标RMSE是不同统计量。目标仍为原G实际轨迹而非记录GT。完整保留Base选择／非Base选择及原Base质量组的损伤统计，见直接政策验收记录。</p>')+'</section>'
    material=optional(ROOT/'analysis/preview_material_diagnosis_v1/COMPLETE.json')
    if material:
        measured={row['material']:row for row in material['rows'] if row['population']=='TEST'}
        prefix_record=read(material['native_prefix_source']['path'])
        body=body.removesuffix('</section>')+'<p class="note">“三步”不是同一种材料。相对同分支原G最终轨迹，学习后的A3在TEST的x/y坐标RMSE为'+f(measured['learned_A3']['XY_coordinate_RMSE_m'])+'米，原生第三次更新状态x3直接解码为'+f(measured['native_G_x3']['XY_coordinate_RMSE_m'])+'米。这里测的是x/y分量RMSE，不是PDMS，也不代表所有早期状态读法；x3并非该步去噪器预测的clean x0。当前固定轨迹位置编码器和四轮F预算也构成结论边界。</p>'+details('A3与原生x3究竟提供了怎样的行为材料',table(
            ['范围','材料','相对同分支G5的XY RMSE/m','圆周航向MAE/rad','相对Base候选差分误差／真实差分能量'],
            [[row['population'],h(row['material']),f(row['XY_coordinate_RMSE_m']),f(row['circular_heading_MAE_rad']),
              f(row['relative_to_Base_XY_difference_error_over_true_difference_energy'])] for row in material['rows']])+\
            table(['原生x3评分训练轮次','完整TUNE ePDMS'],[[row['epoch'],f(row['TUNE_ePDMS'])] for row in material['S212_TUNE_curve']])+\
            '<p>原生x3全量归一化坐标中有'+f(prefix_record['clipping_coordinate_fraction']*100)+'%在进入轨迹编码器前被裁剪；未裁剪x3也已保存，不能将它描述成已成熟的最终轨迹。全115,434场景、全部33候选的S0离线只读诊断，目标为同分支原G5，不是记录GT；比值不是质量分。原生x3的负结果只约束当前材料、固定位置编码器及评分预算，不证明所有早期状态无法使用，也不把不同时间表的比较写成纯训练消融。</p>')+'</section>'
    body+='<section id="repeat"><h2>五、训练重复与迁移：结论是否只属于一个权重？</h2><p>动作噪声、训练初始化、构库随机性与会话区间是四件不同的事。默认表格是seed27的匹配比较；本节按预声明名单补训练重复，不从TEST挑最有利路线才重复。</p>'+result_table(take('REPEAT')+[m for m in take('STRONG_K1')+take('BASE_SAMPLING') if m.get('seed') in [20261026,20261028]],False)
    main_group=next(row for row in read(X/'resources/WORKFLOW_ACCEPTANCE_V3.json')['groups'] if row['dose']==1.)
    main_seed_rows=[]
    for model in main_group['models']:
        values={row['population']:row['ePDMS'] for row in model['rows'] if row['main']}
        main_seed_rows.append([model['seed'],model['epoch']]+[f(values[p]) for p in POPS])
    main_values=[next(row['ePDMS'] for row in model['rows'] if row['main'] and row['population']=='TEST') for model in main_group['models']]
    body+='<h3>同一冻结主配方的三个训练种子</h3>'+table(['训练seed','TUNE选定轮次','TRAIN','TUNE','TEST'],main_seed_rows)+'<p>三个TEST均值'+f(statistics.mean(main_values))+'，训练seed标准差'+f(statistics.stdev(main_values))+'。正文91.0365是其中的最高单模型观察，不能用它代替三种子均值。</p>'
    repeatmanifest=optional(ROOT/'resources/S209_READY_REPEAT_CONFIGS_V1.json')
    if repeatmanifest:
        rows=[]
        for label in dict.fromkeys(row['label'] for row in repeatmanifest['models']):
            source=next(row['existing_27']['path'] for row in repeatmanifest['models'] if row['label']==label)
            origin=read(source)['population_metrics']['TEST']['ePDMS']
            others=[m['metrics']['TEST'] for m in take('REPEAT') if m.get('repeat_label')==label]
            values=[origin]+others
            rows.append([h(REPEAT_LABELS.get(label,label)),len(values),f(statistics.mean(values)),f(statistics.stdev(values)) if len(values)>1 else '待重复',f(min(values)),f(max(values)),d(statistics.mean(values)-statistics.mean(main_values)) if len(values)==3 else '待齐'])
        body+=table(['预声明路线','已完成训练seed数','TEST均值','训练seed标准差','最低','最高','三seed均值−主配方'],rows)+'<p class="muted">最后一列仅在三个训练seed齐全时，比较两套配方各自的三seed均值；它与主表固定对比91.0365的单模型差值分开呈现，不把最高观察与平均表现混成同一统计量。</p>'
    transferrows=[]
    for item in data['transfers']:
        acceptance=item['acceptance']
        if acceptance:
            nav=acceptance['NAVHARD'];hug={row['controller']:row for row in acceptance['HUGSIM']}
            label='RL K32最高PDMS附加迁移' if acceptance['family']=='RL' else Path(item['root']).name
            transferrows.append([h(label),f(nav['ePDMS']),d(nav['delta']),f(hug['strict_upstream']['HDscore_times100']),f(hug['corrected_heading_v1']['HDscore_times100'])])
        else:transferrows.append([h(Path(item['root']).name),'待验收','—','待验收','待验收'])
    binding=read(X/'resources/FINAL_TRANSFER_BINDING_V3.json');root=Path(binding['root'])
    nav=read(root/'resources/NAVHARD_ACCEPTANCE.json');hug=read(root/'resources/HUGSIM_ACCEPTANCE.json')
    hs={row['controller']:row for row in hug['summary']}
    transferrows.insert(0,['冻结主方法seed20261027',f(nav['ePDMS']),d(nav['delta']),f(hs['strict_upstream']['HDscore_times100']),f(hs['corrected_heading_v1']['HDscore_times100'])])
    body+=table(['冻结模型','navhard两阶段ePDMS','navhard−对应Base','HUGSIM原版HD×100','HUGSIM修正HD×100'],transferrows)
    il_transfers=[item['acceptance'] for item in data['transfers'] if item['acceptance'] and item['acceptance']['family']=='IL']
    if len(il_transfers)==2:
        values=[nav['ePDMS']]+[item['NAVHARD']['ePDMS'] for item in il_transfers]
        aggregate=[['navhard ePDMS',f(statistics.mean(values)),f(statistics.stdev(values))]]
        for mode in ['strict_upstream','corrected_heading_v1']:
            values=[hs[mode]['HDscore_times100']]+[next(row['HDscore_times100'] for row in item['HUGSIM'] if row['controller']==mode) for item in il_transfers]
            aggregate.append([h(mode)+' HD×100',f(statistics.mean(values)),f(statistics.stdev(values))])
        body+=table(['同配方三训练seed迁移','均值','训练seed标准差'],aggregate)
    body+=details('每个冻结模型的对应Base、五噪声与配对区间',table(
        ['模型','评价口径','指标','结果','对应Base','相对Base','相对Base的95%区间','区间统计单位'],
        [[h(row['label']),h(row['evaluation']),h(row['unit']),f(row['selected']),f(row['Base']),
          d(row['delta']),interval(row['CI']),h(row['CI_unit'])] for row in transfer['records']])+        table(['模型','评价口径','S0','S1','S2','S3','S4'],
            [[h(row['label']),h(row['evaluation'])]+[f(value) for value in row['per_noise']] for row in transfer['records']])+        '<p>navhard的区间以225个映射组重采样；HUGSIM以重建场景组重采样，保留场景数权重。它们都不是三训练seed的置信区间，不能互换，也不把同一组相邻观测当成独立样本。完整来源、数组内容哈希和复算结果见本次TRANSFER_SUMMARY.json。</p>')
    body+='<p>navhard为完整225组、5,912观测及五噪声，使用官方reactive traffic与两阶段聚合。HUGSIM每模型436场景×5噪声×两种控制口径，原版与轴顺序修正版均保留；数值为官方HDscore×100，不与ePDMS混用。迁移不训练、不按闭环分数选权重。额外RL模型是原PDMS最高92.7577的冻结K32单模型，使用其自己的基模、专家和v1排序公式，属于附加迁移而非IL／v2消融。</p></section>'
    body+='<section id="cost"><h2>六、原图端到端成本，而不是数调用次数</h2><p>同型号单卡、单场景输入；每条路线只计算一次可共享的原图特征，联合处理自己的全部候选。预热后128个相同代表场景各计时5次；每次重新解码JPEG并执行视觉／VLM。磁盘读取和预取等待单列，缓存特征只作数值复核。</p>'
    reference=read(X/'deployment_final_v2/ACCEPTANCE.json');records=list(reference['records'])
    for name in ['A5_K1','A5_K4','A5_K8','A5_K16','HISTORICAL_K8_FROZEN_V3','OFFICIAL_NAV2_ACTUAL_K32']:
        accepted=read(B16/f'deployment_amended_v1/{name}/ACCEPTANCE.json')
        assert accepted['status']=='PASS_AMENDED_RAW_E2E_AND_TRUE_EPDMS'
        record=dict(accepted['record']);record['_explicit_counts']=accepted['replicas'][0]['parameter_counts']
        records.append(record)
    for item in data['costs']:
        if item['acceptance']:records.append(item['acceptance']['record'])
    body+=table(['路线','P50 ms','P95 ms','较Base ms','较Base倍数','峰值分配GiB','峰值保留GiB'],[
        [h(row['name']),f(row['latency_ms']['P50']),f(row['latency_ms']['P95']),
         d(row['latency_ms']['P50']-records[0]['latency_ms']['P50']),f(row['latency_ms']['P50']/records[0]['latency_ms']['P50']),
         f(row['peak_allocated_GiB']),f(row['peak_reserved_GiB'])] for row in records])
    actual_cost=next((row for row in records if row['name']=='S201_ACTUAL_FIXED'),None)
    if actual_cost:
        difference=actual_cost['latency_ms']['P50']-records[1]['latency_ms']['P50']
        body+='<p class="note">质量相近不意味着原图成本更低：同库实际轨迹＋匹配F的主卡P50为'+f(actual_cost['latency_ms']['P50'])+            ' ms，主方法为'+f(records[1]['latency_ms']['P50'])+' ms，前者相对主方法为'+d(difference)+            ' ms。实际轨迹路线合批生成后直接返回获选结果，主方法还要执行一次最终G5；当前实现没有显示“三步预览＋G5”必然比“合批G5＋选择”更快。不能仅按单分支去噪步数宣称效率优势，也不将这一次主卡时差推广到所有硬件或实现。</p>'
    direct_cost=next((row for row in records if row['name']=='S211_A_SELECTED_v2'),None)
    if direct_cost and data['S210_S211']:
        value=data['S210_S211']['populations']['TEST']['policies'][1]
        body+='<p class="note">已有的简化执行信号更明确：真实在线运行全部33条A3预览和联合F，再直接返回获选A3，P50为'+f(direct_cost['latency_ms']['P50'])+            ' ms，比冻结主方法减少'+f(records[1]['latency_ms']['P50']-direct_cost['latency_ms']['P50'])+            ' ms；完整TEST为'+f(value['ePDMS'])+'，相对主方法'+d(value['delta_main'])+            '。这不是读取缓存选择的伪端到端计时。质量区间跨零不构成正式非劣证明，也没有这条直接A3策略的闭环迁移复验，因此保留为有价值的执行简化对照，不自动更换冻结主方法。</p>'
    fidelity=[]
    for item in data['costs']:
        if not item['acceptance']:continue
        accepted=item['acceptance'];metric=read(accepted['record']['source']['path'])
        complete=read(metric['latency']['path'])
        fidelity.append([h(item['name']),len(complete['checks']),
            f(max(row['maximum_trajectory_error'] for row in complete['checks'])),
            f(metric['maximum_ePDMS_error']),'逐例完全相同','逐例完全相同'])
    body+=details('新增原图路线的数值与真实评分一致性',table(
        ['路线','主卡场景数','最大轨迹坐标差','最大真实ePDMS差','专家选择','NC／DAC离散结果'],fidelity)+        '<p>每例检查S0—S4；主卡0另外实际重算128例五噪声的官方条件质量与相邻EC响应。其余15个独立单卡副本均检查选择／轨迹并保留计时，不冒充每卡都重复了CPU真实评分。表格四位小数只为阅读，完整精度及每例差值保存在验收记录中。</p>')
    parameter_rows=[]
    parameter_keys=['backbone_resident','original_action_head','auxiliary','scoring_visual','scoring_parts','repair_MLP']
    for row in records:
        counts=row.get('_explicit_counts',{})
        if not counts and row.get('source'):
            acceptance=read(row['source']['path'])
            if acceptance.get('latency'):
                timing=read(read(acceptance['latency']['path'])['timings']['path'])['rows']
                counts=timing[0].get('parameter_counts',{})
        parameter_rows.append([h(row['name'])]+[f(counts.get(key,0)/1e6) if counts else '—' for key in parameter_keys]+\
                              [f(sum(counts.get(key,0) for key in parameter_keys)/1e6) if counts else '—'])
    body+=details('已登记运行模块的参数量（百万）',table(
        ['路线','VLM驻留','原G','A／行为映射','评分视觉','评分模块','修复MLP','已登记参数合计'],parameter_rows)+\
        '<p>按实际运行实例的登记模块统计，不重复相加backbone checkpoint与resident；模块外的场景嵌入视图、常量偏置和缓存／buffer不在本表中冒充模块参数，显存实测仍包含其实际占用。K1修复MLP在CPU运行，参数计入总量但不冒充GPU占用；峰值显存来自实测。部分对照实现为复用原投影仍驻留原G权重，即使不执行最终G，驻留量也如实保留。</p>')
    body+='<p>并行的评分视觉与VLM会重叠，事件区间的并集用于计算重叠；各段P50不能相加当总时延。主报告采用预声明card0，另外15个独立单卡副本全部保留。选择、五噪声轨迹与真实v2分项独立核验，真实ePDMS容差0.001，碰撞／越界离散结果必须一致；这是参考实现，不宣称极致最优或车端实测。</p><p>Base A3单候选实现与原S0批66计算存在FP32舍入差异，严格0.0002轨迹门曾捕获约0.0002823的偏差；原失败与批66逐位复现诊断均保留。该路线明确采用0.001坐标单位的数值容差（x/y为米、航向为弧度），不以复制66个无效候选增加延时来掩盖舍入；真实ePDMS仍要求误差低于0.001，选择及NC／DAC仍完全一致。其他路线保留原轨迹门，逐例最大误差见各验收记录。</p>'
    body+='<p>不同K及官方Nav2参照的既有原图成本一并保留；官方参照的评分输入为原生四视角，其余为当前前视。历史K8和A5 K8的固定物理偏置及全量反馈逐位一致，但训练种子与学习权重不同，分别报告。固定中心可离线还原成384维偏置，不能把D减小直接写成在线投影加速；固定偏置数组也不冒充网络权重参数。</p>'
    parts=[]
    for row in records:
        parts.append('<h3>'+h(row['name'])+'</h3>'+table(['部分','P50 ms','P95 ms','逐次端到端占比中位数'],[[h(key),f(value['P50']),f(value['P95']),f(value['median_percent'])+'%'] for key,value in row['components'].items()])+table(['并行重叠P50','区间外开销P50','评分视觉等待P50','原图读取P50','输入预取等待P50'],[[f(row[key]['P50']) for key in ['overlap_ms','unattributed_ms','wait_for_scene_after_auxiliary_ms','storage_read_ms','input_prefetch_wait_ms']]]))
    body+=details('完整分段耗时、重叠与关键路径证据',''.join(parts))
    budget=optional(ROOT/'resources/S202_BUDGET_N_FROZEN_V1.json')
    if budget:body+=details('Base候选数如何按成本冻结','<p>有限菜单N=2／4／8／16／33，在读取Base选择质量之前，以原图先导P50接近主方法为规则。当前选择N='+str(budget['selected_N'])+'，因此N33同时承担等候选数和本菜单内近预算比较，无需再增加一组按TEST挑选的N。先导使用原型F和双模型驻留，只用于冻结候选数；最终成本必须使用匹配训练的F和正式128例测量。</p>'+table(['N','原图先导P50 ms','先导P95 ms'],[[row['N'],f(row['P50_ms']),f(row['P95_ms'])] for row in budget['primary_rows']]))
    cost_rows=[]
    for row in costs['rows']:
        values=[row['phases'][key] for key in ['A','A_prediction','F']]
        cost_rows.append([h(row['label'])]+[f(value['wall_seconds']/3600) if value else '—' for value in values]+[
            f(sum(value['allocated_GPU_hours'] for value in values if value)) if any(values) else '—'])
    body+=details('已绑定正式训练／预测任务的资源占用，不冒充GPU利用率',table(
        ['配置','A任务/小时','A预测任务/小时','F任务/小时','已记录分配卡时'],cost_rows)+        '<p>仅读取公共队列中与配置路径精确绑定、已完成的正式16卡任务，起止回执之差含模型初始化、实际训练及任务内评价；不包含排队等待，不将占用16卡写成16卡始终满载。缺少可绑定记录的历史任务留空，不跨模型借时长。这里没有重复摊入共享反馈生成，也没有估计未绑定历史成本和失败尝试，故不能当成整个研究或完整从零方法的总成本。逐任务时间、分配与内容哈希见本次TRAINING_COST.json。</p>')
    body+='</section>'
    extra=data.get('new_controls',{})
    if extra.get('scope'):
        native=extra.get('native_system');metrics=extra.get('native_system_metrics')
        body+='<section id="additional"><h2>七、进一步核查：完全随机扰动、原生系统与合成经验</h2><p>前三项回答三个不同问题：不利用GT修复方向和幅度的随机库能达到多少；对这种库直接套用现成评分器会怎样；完整原生DrivoR在相同真实评价设施下达到多少。它们不互相代替。</p>'
        if native:
            body+='<h3>完整原生DrivoR Nav2：统一TEST口径</h3>'+table(
                ['系统','输入与候选','TEST ePDMS','相对IL Base','相对冻结主方法'],[
                    ['IL Base','当前前视，原IL动作头',f(base['metrics']['TEST']),d(0.),d(base['metrics']['TEST']-core['metrics']['TEST'])],
                    ['冻结主方法','当前前视，32修复专家＋Base',f(core['metrics']['TEST']),d(core['metrics']['TEST']-base['metrics']['TEST']),d(0.)],
                    ['完整原生DrivoR Nav2','原生四相机，自身64条候选，零适配',f(native['native_ePDMS']),
                        d(native['native_ePDMS']-base['metrics']['TEST']),d(native['delta_main'])]])
            body+='<p class="note">这是完整DrivoR生成与选择系统，不能与前面“ReCogDrive实际候选＋DrivoR评分器”的A7混称。全部12,146例TEST覆盖、缺失为零；使用相同项目metric缓存、LogReplay交通、人类违规过滤、有效邻接映射与EC聚合。原生模型确定性生成一次；IL Base和主方法为五噪声平均。四相机与单前视的差别如实保留，本表不是同传感器消融，也不直接宣称复现了文献中的另一评价协议。</p>'
            body+=table(['比较','TEST均分差','会话配对95%区间'],[
                ['DrivoR−IL Base',d(native['native_ePDMS']-base['metrics']['TEST']),interval(metrics['session_bootstrap95_delta_IL_BASE'])],
                ['DrivoR−冻结主方法',d(native['delta_main']),interval(native['paired_main95'])]])
            native_cost=extra.get('native_system_cost')
            if native_cost:
                primary=next(row for row in native_cost['rows'] if row['primary'])
                body+=table(['完整原生系统','P50 ms','P95 ms','相对IL Base ms','相对IL Base倍数','峰值分配GiB'],[
                    ['DrivoR Nav2原图端到端',f(primary['P50_ms']),f(primary['P95_ms']),
                     d(primary['P50_ms']-records[0]['latency_ms']['P50']),
                     f(primary['P50_ms']/records[0]['latency_ms']['P50']),f(primary['peak_allocated_GiB'])]])
                body+='<p>使用共同128例主面板、32例预热与每例五次计时；16张同型号卡各独立测量，主卡预声明为0。每次重新解码四视角原始JPEG，生成原生64候选后直接返回获选轨迹；没有ReCogDrive视觉／VLM或DiT。磁盘取原始字节的时间单列，不将缓存特征当作输入。不同整模型的成本并列，不能把速度差都归因于修复模块。</p>'
            else:body+='<p class="muted">原生完整模型的共同128例原图成本已进入独立流程，尚待正式验收，不以论文时延或已有A7时延代填。</p>'
            names={'no_at_fault_collisions':'无责任碰撞 NC','drivable_area_compliance':'可行驶区域 DAC',
                'driving_direction_compliance':'行驶方向 DDC','traffic_light_compliance':'交通灯',
                'time_to_collision_within_bound':'TTC','ego_progress':'行驶进度 EP','lane_keeping':'车道保持',
                'history_comfort':'历史舒适性 HC','two_frame_extended_comfort':'相邻帧扩展舒适性 EC'}
            body+=details('原生DrivoR的九个真实分项、覆盖与完整复核',table(
                ['真实评价分项','均值（0—1）','有效场景数'],[
                    [names[k],f(v['mean']),v['valid']] for k,v in metrics['metrics'].items()])+
                '<p>有效EC邻接对为'+str(metrics['adjacent_pairs'])+'；其他场景依官方有效性规则处理，没有把缺失EC填成1。最终公式独立重算最大误差为0。权重SHA256：<code>'+h(native['checkpoint']['sha256'])+'</code>。</p>'+
                '<p>输入为CAM_F0／CAM_B0／CAM_L0／CAM_R0及官方11维当前车辆条件。原生DINO/Register、64查询轨迹生成器、轨迹重编码、联合评分和六分项头全部保留；只采用官方Nav2权重与v2选择系数10／13／6、14／15／2。不做前视适配、训练、校准或GT重排；直接返回已生成的最高预测分轨迹。</p>'+
                '<p>生成与真实评分分处隔离navsim导入环境，通过物理轨迹数组传递。DSW对齐官方特征构建器及重复确定性；128例真实16卡候选与DSW逐位一致，再完成全TEST及12,146个原缓存身份复核。任务提交、原生候选、原评分、CSV和独立验收均保存于<code>'+h(B16/'stage2_new_controls_v1/S215_native_DrivoR_Nav2')+'</code>。</p>'+
                '<p>用户要求4.5小时内取得TEST结果：实际从指令到科学结果约'+f(native['request_to_result_minutes'])+'分钟；完成时间<code>'+h(native['scientific_result_time_UTC'])+'</code>。原图成本独立补齐，不作为TEST前置。</p>')
        else:body+='<p class="warning">完整原生DrivoR尚待全TEST独立验收；不使用文献分数或A7代填。</p>'
        body+='<h3>完全随机库：把方向与幅度信息同时拿掉</h3><p>S2-13从自然抽取的1,024例TRAIN有效Token计算Base全局RMS，作为唯一尺度单位；每库独立生成32个384维高斯单位方向，log10幅度比例在[-4,0]均匀取样。不读GT配对、主库D48、D0或真实收益；不叠乘主库alpha、λ或限幅，Base仍为严格零偏置。三套构库种子全部保留，不挑最好库。它与之前匹配主库幅度的随机方向对照分开报告。</p>'
        random_rows=[]
        if extra.get('random_libraries'):
            for path in extra['random_libraries']['libraries']:
                lib=read(path);ordinary=B16/'accepted'/('B16_NEW_n'+str(24+len(random_rows))+'_S20261027.json')
                native_path=B16/'stage2_new_controls_v1/S214_native_random'/('C'+str(lib['construction_seed']))/'ACCEPTANCE.json'
                od=optional(ordinary);nd=optional(native_path)
                random_rows.append([lib['construction_seed'],f(min(lib['physical_RMS'])),f(max(lib['physical_RMS'])),
                    f(od['population_metrics']['TEST']['ePDMS']) if od else '待完整验收',
                    f(nd['population_metrics']['TEST']['ePDMS']) if nd else '待完整验收'])
        body+=table(['构库seed','物理RMS最小','物理RMS最大','S2-13：重新训练完整路由','S2-14：原生Nav2评分'],random_rows)
        random_detail=take('S213_FULL_RANDOM')+take('S214_NATIVE')
        if random_detail:
            body+=details('各随机库完整TRAIN／TUNE／TEST与对应Oracle',result_table(random_detail,full=True))
        body+='<p>S2-13为各库重新获得真实反馈，从声明初始化训练A3和F；S2-14读取同库原G的S0实际轨迹，用四视角官方Nav2零适配评分器联合比较33候选，不等待A3／F训练。二者均固定S0专家并沿用于五噪声，重算完整策略EC。二者同时改变候选材料、视野和训练，不将全部分差仅归于评分层。</p>'
        if extra.get('native_random_recovery'):
            body+=details('评分执行与工程恢复证据', '<p>原执行中16子进程共享公共进度文件，不同rank的7215／7214样本总量触发进度一致性检查。新版本只让父进程发布公共进度，子进程继续独立落盘。评分worker与科学合并函数的AST完全相同；保留原代码、失败日志和部分输出，以新任务ID、新恢复目录完成DSW、16卡与全量验收。通过独立验收后，原先不存在的完成／接受入口才链接到新结果；没有伪造原任务完成。</p>')
        random_cost_rows=[]
        for cost in extra.get('random_route_costs',[]):
            if not cost:continue
            record=cost['record'];random_cost_rows.append([h(record.get('name','首构库种子路线')),
                f(record['latency_ms']['P50']),f(record['latency_ms']['P95']),d(record['P50_difference_vs_Base_ms']),
                f(record['P50_factor_vs_Base']),d(record['P50_difference_vs_new_main_ms'])])
        if random_cost_rows:
            body+=table(['首个预声明随机库的原图端到端路线','P50 ms','P95 ms','相对Base ms','相对Base倍数','相对主方法 ms'],random_cost_rows)
            body+='<p>时延代表固定为构库seed2026110881，不从三套库挑最快者；采用共同128场景、32例预热、五次计时和16张卡独立副本。S2-14在线直接返回已生成的选中原G轨迹，S2-13仅最终选中分支执行原G5。真实评分一致性另行核验，计时不使用缓存视觉输入。</p>'
        body+='<h3>合成经验究竟帮助构库，还是帮助评价？</h3>'+table(
            ['实验','改变的部分','保持不变','当前证据边界'],[
                ['S2-16 企业定向合成','合法TRAIN来源的GT配对、共同空间与32专家拟合','A3和F仍只用真实数据，固定原物理尺度与训练预算','先核验完整3613池的双来源、时域及v2规则；关联TUNE／TEST者排除'],
                ['S2-17 SimScale辅助评价','固定主库、主A3，只给F交互与六头增加有效分项监督','原真实曝光、排序、更新数；另做等辅助曝光真实对照','自然8,192个不同来源token，无旧RL失败／高分预筛；标签mask按实际官方v2采样与参考规则核验']])
        body+='<p>这两项先做来源和标签支持审计，不能把工程可读取或合成误差下降写成真实总分提升。初始时域mask只是保守检查，实际有效性还须结合当前官方v2的TTC采样区间、历史舒适性及人类参考规则复核；不把未知标签填为安全。两条路线按同一最低优先级利用资源空档，未完成项如实留空。</p>'
        source_rows=[]
        for label,key in [('企业定向合成','enterprise_eligibility'),('SimScale自然来源','SimScale_eligibility')]:
            audit=extra.get(key)
            if audit:source_rows.append([label,audit['pool'],audit['eligible'],audit['excluded']])
        if source_rows:
            body+=table(['来源','原抽取池','合法TRAIN来源','排除数'],source_rows)
            body+='<p>企业样本同时核验源A与目标B，任一关联真实TUNE／TEST／navhard的样本均排除；两个来源的排除条件可能重叠，不能相加冒充总排除数。SimScale先按原始来源token去重后自然抽样，不使用历史RL成败或高分标签预筛。随后都重新运行当前IL及官方v2合成规则，旧模型的内部状态和评分不充当新标签。</p>'
        pairing=extra.get('S216_pairs');fit=extra.get('S216_fit')
        if pairing:
            body+=table(['企业合法池中的当前IL失败','达到高质量条件的状态对','合格A|B来源组合','状态对通过率'],[[
                pairing['cases'],pairing['qualified'],fit['independent_synthetic_ancestries'] if fit else '待拟合',
                f(100*pairing['qualified']/pairing['cases'])+'%']])
            body+='<p>失败按当前IL的S0合成ePDMS低于70定义；每例三档限幅初始24步，对未达到条件者有限续到每档最多64步。合格端点要求同一S0分数高于90且超过自身Base，再固定该修复验证五噪声迁移。这里的合成场景按官方孤立场景有效性处理，不将它们的单例分数混称完整真实场景集合的联合EC。通过率仅描述这套有界优化，不能写成模型理论可修复比例。</p>'
        if extra.get('synthetic_metric_gate'):
            body+='<p>工程核验已从保守的时域猜测推进到实际官方评分：企业样本的Base五噪声，以及SimScale的33候选×五噪声，均已在独立DSW样本上验证当前IL原图前向与官方v2六分项链路。实际v2 TTC以最晚3.1秒起点加0.9秒前瞻使用4秒观测；不再沿用旧v1的5秒支持要求。全部显式标为SYNTHETIC，不启用“人类也违规则豁免”；这些工程样本仍不构成全量有效性或真实提分证据。</p>'
        ancestry=extra.get('S216_ancestry_accounting')
        if ancestry:
            body+=details('合成配对的来源相关性与实际拟合权重',table(
                ['范围','样本数','不同源A','不同目标B','不同A|B来源组合'],
                [[label,row['rows'],row['distinct_A'],row['distinct_B'],row['distinct_A_B_combinations']]
                 for label,row in [('合法企业池',ancestry['eligible_pool']),('合格修复状态对',ancestry['qualified_pairs'])]])+
                '<p>203个合格端点对应185个不同A|B组合，但只覆盖91个源A及147个目标B；共享A或B的组合仍相关，不能称185次独立场景观测。每个A|B组合的全部合格变体总拟合权重为1，合成总权重185，对真实2,386加权池约占7.20%。这是既定构库权重口径，不是统计有效样本量的估计。来源去重也不意味着来自同一采集会话的不同token相互独立。</p>')
        if extra.get('synthetic_engineering_recovery'):
            body+=details('合成链路的失败、恢复与口径保持',
                '<p>原正式生成启动器先后暴露子进程共享公共进度、恢复版未定义输出目录的工程错误；旧任务与日志全部保留。新版本在全新DSW输出上核对原IL隐藏、原G五噪声轨迹及主A3预测，再对两个数据域分别完成64个不同合成场景、16卡且每卡四推理进程的验收；单卡与真实16卡检查分开记录。正式分片仅复用身份相同且已有完整验收记录的逐例输出，未提交完成标记的目录先保留后重算。</p>'+
                '<p>另有地图缓存子进程在pyogrio／GDAL读取GPKG时发生SIGBUS，个别父进程在子进程消失后仍等待。现有cgroup证据未记录OOM杀进程，不能把根因写成显存或内存不足。仅在核验任务、CPU资源、PID启动身份、进程组和失败证据后停止相应失败CPU计算；未停止节点常驻进程或其他GPU任务。已提交任务保持冻结，新版本以新ID接续真实成功依赖，没有将失败任务伪装成完成。</p>'+
                '<p>地图恢复只在任务进程中设置OGR_SQLITE_PRAGMA=mmap_size=0及SQLITE_USE_OGR_VFS=YES，以只读方式访问相同地图；不改共享源码、地图、公共环境或官方评分。DSW在实际问题场景上对原轨迹及横移0.25米轨迹逐项比较，六分项、模拟状态和加权指标最大差均为0；DLC另对两条问题来源完成实际缓存重建。该证据支持本次I/O调整不改变所测评分，尚不证明SIGBUS的底层原因。配置说明见<a href="https://gdal.org/en/stable/drivers/vector/sqlite.html">GDAL SQLite官方文档</a>。</p>'+
                '<p>依赖图：<code>'+h(B16/'stage2_new_controls_v1/resources/SYNTHETIC_PROGRESS_RECOVERY_TASK_GRAPH_V4.json')+'</code>；原始错误、进程身份与逐例对齐保存在<code>'+h(B16/'stage2_new_controls_v1/resources/cache_worker_recovery_v4')+'</code>。工程验收只证明链路可运行，不代替下表的完整真实分数验收。</p>')
        coverage=extra.get('S216_oracle_coverage')
        if coverage:
            body+=details('新合成经验究竟补了多少候选机会？先固定库看真实反馈',table(
                ['范围','原库联合Oracle','混合库联合Oracle','差值','会话配对95%区间'],
                [[row['population'],f(row['joint_Oracle']['old']),f(row['joint_Oracle']['new']),
                  d(row['joint_Oracle']['delta']),interval(row['joint_Oracle']['session_paired95'])] for row in coverage['rows']])+
                table(['范围','原库无候选达90','新库无候选达90','新增可达90','丢失可达90','原库近优高分候选数','新库近优高分候选数'],
                [[row['population'],row['conditional_fixed_Base_neighbours']['old']['no_candidate_ge90'],
                  row['conditional_fixed_Base_neighbours']['new']['no_candidate_ge90'],
                  row['conditional_fixed_Base_neighbours']['newly_reach_ge90'],row['conditional_fixed_Base_neighbours']['lose_ge90'],
                  f(row['conditional_fixed_Base_neighbours']['old']['mean_high_near_best_count']),
                  f(row['conditional_fixed_Base_neighbours']['new']['mean_high_near_best_count'])] for row in coverage['rows']])+
                '<p>第一张表是完整策略EC下的联合DP Oracle；第二张表固定邻居为Base，按各候选五噪声自身质量均分统计，不是普通模型表现或另一种联合Oracle。“近优高分”同时要求不低于90、且距该场景最好候选不超过1分，33个候选含Base。它只作描述，不用于筛选数据、选模型或更改训练标签。</p>'+
                '<p>新库TEST联合上限只增加约0.0526；固定Base邻居的可达90覆盖新增84例，也丢失75例。这是共同重拟同样32个专家，并非保留旧专家再追加，因此没有逐场景单调保证。近优候选计数会随最优参考值提高而改变，不能仅凭其下降断言更难选择。TUNE上限差的会话区间仍跨零；最终普通收益另表验收，不能用该上限增量代替。</p>')
        if extra.get('S216_acceptance'):
            enterprise=extra['S216_acceptance']
            body+=result_table(take('S216_LIBRARY'),full=True)
            body+='<p>构库复用'+str(enterprise['real_pairs'])+'个真实配对，加入'+str(enterprise['synthetic_pairs'])+'个合成高质量端点；同一A|B祖先的合格变体总权重为1。共同重拟D48和全384维方向分组，固定32中心专家，物理D0、alpha／限幅及λ1保持真实主方法常量。A3与F从同一声明初始化训练，曝光仍分别为32,768与85,813真实TRAIN，不混入合成输入。以上是构库来源变化及其必要加权扩展的比较，未同时扫描K、维度或力度。</p>'
        if not extra.get('S216_acceptance'):
            body+='<p class="muted">企业合成新库的完整真实反馈和独立A3／F普通评价尚未验收，当前不填入普通成绩；合格端点数不能代替真实提分证据。</p>'
        enterprise_decision=extra.get('S216_repeat_decision')
        if enterprise_decision:
            body+=details('企业合成构库：是否补训练重复的决策依据',
                '<pre>'+h(json.dumps(enterprise_decision,ensure_ascii=False,indent=2))+'</pre>'+
                '<p>先看完整真实TUNE及候选覆盖机制，再决定是否展开已声明的另外两个训练seed；不根据普通TEST增量追加配对或调参。若展开，所有seed均列入同一张表，不能只选最好的一个。会话区间与训练seed波动分别解释；有限配置未改善，也不能推导全部合成经验无效。</p>')
        enterprise_three=extra.get('S216_three_seed_comparison')
        if enterprise_three:
            body+=table(['范围','纯真实构库：三seed均值±标准差','加入合成配对：三seed均值±标准差','同seed平均差','固定三模型的会话95%区间'],
                [[row['population'],f(row['real_only_mean'])+' ± '+f(row['real_only_sample_std']),
                  f(row['mixed_library_mean'])+' ± '+f(row['mixed_library_sample_std']),
                  d(row['mean_paired_delta']),interval(row['fixed_three_models_session95'])]
                 for row in enterprise_three['rows']])
            body+='<p>三次训练全部保留，并按seed与同一力度的纯真实构库流程配对。表内均值是三个独立策略成绩的平均，不是模型集成；标准差描述所观察的训练波动。会话区间以这三个已训练模型为固定条件，并不包含新的训练seed不确定性，也不是不劣性证明。正式主配置保持冻结，不以补充构库结果自动换主指标。</p>'
            enterprise_test=next(row for row in enterprise_three['rows'] if row['population']=='TEST')
            enterprise_tune=next(row for row in enterprise_three['rows'] if row['population']=='TUNE')
            bounds=enterprise_test['fixed_three_models_session95']
            if bounds[0]<=0<=bounds[1]:
                body+='<p class="note">完整TUNE三seed平均差为'+d(enterprise_tune['mean_paired_delta'])+'，TEST平均差为'+d(enterprise_test['mean_paired_delta'])+'且会话区间跨零，目前不足以认定稳定的真实总分增益。新经验只带来很小的候选上限与覆盖变化；匹配训练后的选择兑现仍须单独看，不能用验证集信号或Oracle改善代替测试提升。</p>'
            elif bounds[0]>0:
                body+='<p class="note">本次三个固定训练模型的TEST平均差为'+d(enterprise_test['mean_paired_delta'])+'，会话配对区间为正。结论限于这套固定K32、来源权重及训练流程；训练seed个体差已全部列出，不将其推广为所有合成使用方式都有效。</p>'
            else:
                body+='<p class="note">本次三个固定训练模型的TEST平均差为'+d(enterprise_test['mean_paired_delta'])+'，会话配对区间为负。这说明当前共同重拟库的新增机会没有转化为普通总分收益，不说明全部合成数据或其他构库方式无效。</p>'
        s217=extra.get('S217_acceptance')
        if s217:
            auxiliary_rows=[['R0 冻结主方法']+[f(core['metrics'][p]) for p in POPS]+[d(0.),'—']]
            for row in s217['rows']:
                by={m['population']:m for m in row['metrics']};test=by['TEST']
                auxiliary_rows.append([h(row['kind'])]+[f(by[p]['ePDMS']) for p in POPS]+[
                    d(test['delta_main']),interval(test['paired_main']['session_bootstrap_95'])])
            body+=table(['评分训练','TRAIN普通','TUNE普通','TEST普通','TEST−主方法','TEST会话配对95%区间'],auxiliary_rows)
            contrast=next(r for r in s217['comparisons'] if r['population']=='TEST')
            body+='<p>合成额外监督相对等曝光真实额外监督的TEST差为'+d(contrast['SYN_minus_REAL'])+'，会话配对95%区间为'+interval(contrast['paired']['session_bootstrap_95'])+'。两组均固定原主库、主A3和前视视觉，只更新F交互与原六头；每轮真实主曝光85,813，另加入'+str(s217['extra_exposure_per_epoch'])+'例辅助曝光，辅助BCE权重0.25，不加额外排序或优化步数。分别以完整TUNE选epoch；推理不保留额外监督分支，也不使用合成场景输入。这比较额外材料在本流程中的实际增量，不能仅凭更多曝光后的结果宣布合成有效。等曝光也不等于难度和关系覆盖已经匹配；本对照没有单独分离渲染域、难例比例和场景覆盖的贡献。</p>'
            synthetic_groups=[r for r in groups['rows'] if r['population']=='TEST' and r['group'] in ['MAIN','S217_EXTRA']]
            baseline_groups={g['group']:g for g in main_groups['groups']}
            body+=details('额外监督是否减少了原高分场景的损伤？完整预定义分组',table(
                ['评分训练','Base质量组','场景数','组内较Base增量','组内较主方法差','对总体差的贡献','负变化场景比例'],
                [[h(r['label']),h(g['group']),g['scenes'],d(g['delta_Base']),
                  d(g['selected_ePDMS']-baseline_groups[g['group']]['selected_ePDMS']),
                  d(g['population_contribution']-baseline_groups[g['group']]['population_contribution']),
                  f(100*g['negative_change_fraction'])+'%'] for r in synthetic_groups for g in r['groups']])+
                '<p>三个分组统一由原IL Base五噪声均分确定，阈值为70和90，保留全部组；总体差的贡献之和等于相对主方法的总差。“负变化”按五噪声平均下降超过1e−8定义，不等于碰撞次数或严重事故比例。这里是描述性分解，没有给分组差另做显著性保证，也不据某个局部指标改称总体提分。</p>')
            if contrast['SYN_minus_REAL']<0 and contrast['paired']['session_bootstrap_95'][0]<0<contrast['paired']['session_bootstrap_95'][1]:
                body+='<p class="note">当前单训练seed没有显示合成辅助优于等曝光真实辅助的可信总分增益；完整TUNE也未给出优势，因此结束这两套预声明配置，不扩大配比或数据网格来追逐正结果。该会话区间不涵盖训练seed变化；视觉与A3冻结、8,192规模和β0.25固定，不能将此结果写成所有合成数据或其他训练方式都无效。</p>'
        else:
            body+='<p class="muted">S2-17的等曝光真实与合成训练、完整TRAIN／TUNE／TEST评价及配对区间尚待验收，当前不以冒烟分数填入正式结果。</p>'
        if extra.get('S218_scope'):
            body+='<h3>分项与选择目标是否对齐：新增交通灯和车道保持监督</h3><p>原六头已经使用v2的历史舒适性标签，并用包含其他v2项及相邻EC影响的真实收益训练排序；不能说此前没有做v2适配。这次只增加交通灯TLC和车道保持LK两头，固定主库、原IL、A3、单前视视觉和车辆编码，从同一官方Nav1初始化重新训练F。只新增两套训练，构成四行比较：</p>'
            body+=table(['正式行','训练','部署读出','回答的问题'],[
                ['R0 冻结主方法','复用正式六头F','原六项S6','共同基准'],
                ['R1 AUX8','六头＋TLC／LK辅助监督，S6排序','S6','新监督能否帮助共享表征？'],
                ['R2 同一AUX8','精确复用R1权重和所选epoch','八项Q8','显式使用新项及结构化合成有何作用？'],
                ['R3 JOINT8','同样八头，改为Q8排序','Q8','训练和部署目标一致是否更好？']])
            s218=extra.get('S218_acceptance')
            if s218:
                rows=[]
                for row in s218['rows']:
                    by={m['population']:m for m in row['metrics']};test=by['TEST']
                    rows.append([row['row'],row['epoch'],row['readout']]+[f(by[p]['ePDMS']) for p in ['TRAIN','TUNE','TEST']]+[
                        d(test['delta']),d(test['delta_main']),interval(test.get('paired_vs_main',{}).get('session_bootstrap_95')),
                        f(test['intervention_rate']*100)+'%'])
                body+=table(['正式行','epoch','读出','TRAIN','TUNE','TEST','相对Base','相对主方法','会话配对95%区间','干预率'],rows)
                body+='<p>R1按完整TUNE的S6选择epoch，R2强制用相同权重及同一epoch；R3按完整TUNE的Q8选轮。四行全部重算真实完整策略EC，固定S0专家并执行五噪声，主库Oracle不变。新结果不自动替换主方法，TEST也不是新的独立盲测。</p>'
                prediction_rows=[]
                for row in s218['rows']:
                    if row['row'] not in ['R1','R3']:continue
                    test=next(m for m in row['metrics'] if m['population']=='TEST')
                    for head in test.get('extra_head_diagnostics',[]):
                        prediction_rows.append([row['row'],head['head'],f(head['MAE']),f(head['failure_MAE']),
                            head['candidate_variation_scenes'],f(head['variation_scene_MAE']),head['false_failure_predictions']])
                body+=details('模型是否学会了少数失败候选，而非只学会预测通过？',table(
                    ['模型','分项','总体MAE','失败／部分扣分MAE','候选有差异场景','这些场景MAE','误判失败数'],prediction_rows)+
                    '<p>“失败／部分扣分”指五噪声均值小于1的真实标签。R2与R1权重相同，分项误差完全相同，不重复列。总体误差较小与失败候选误差较大可以同时存在，尤其是TLC；不能用总体预测通过率替代选择证据。</p>')
                repeats=[r for r in extra.get('S218_repeats',[]) if r]
                if repeats:
                    repeat_rows=[]
                    for rep in repeats:
                        for row in rep['rows']:
                            if row['row']=='R0':continue
                            by={m['population']:m for m in row['metrics']}
                            repeat_rows.append([rep['F_training_seed'],row['row'],row['epoch'],row['readout'],
                                f(by['TUNE']['ePDMS']),f(by['TEST']['ePDMS']),d(by['TEST']['delta_main'])])
                    body+=details('相同A3下的F训练种子重复，保留每个结果',table(
                        ['F seed','正式行','epoch','读出','TUNE','TEST','相对冻结主方法'],repeat_rows)+
                        '<p>这些重复只改变F训练seed，主A3固定为正式seed20261027的E4；不是整套A3＋F三种子重复。R0仍为同一个冻结F，不能把其他A3输入下的历史六头F当成匹配参照。新增训练类型始终只有AUX8、JOINT8，R1／R2逐seed绑定同一权重同一epoch。</p>')
            else:body+='<p class="muted">两套训练及四行完整评价正在执行；没有用单卡冒烟分数代填正式成绩。</p>'
            label=extra.get('S218_labels')
            if label:
                coverage=[]
                for population in label['population_coverage']:
                    for head in population['heads']:
                        coverage.append([population['population'],head['head'],population['scenes'],head['valid'],head['total'],
                            head['candidate_variation_scenes'],f(head['fraction_variation_among_fully_labeled']*100)+'%'])
                body+=details('新增分项的完整覆盖与候选差异：不能只看全通过准确率',table(
                    ['范围','分项','场景数','有效标签','总标签','候选有差异的场景','占比'],coverage)+
                    '<p>复用115,434例、33候选、五噪声的原G真实反馈；LK按官方枚举读取最终字段。TLC仅在其他乘积非零时恢复，其余通过已保存float64模拟状态和原场景缓存执行官方交通灯分项及人类过滤；明确没有红灯时按官方条件不扣分，与缺标填安全值不同。DSW检查8例×165候选结果，含强制状态重算和人类违规豁免分支，与完整官方评分逐项一致。初始化先验只用TRAIN。</p>')
            privileged=extra.get('S218_privileged')
            if privileged:
                diagnostic=[]
                for population in privileged['populations']:
                    for row in population['rows']:
                        diagnostic.append([population['population'],row['diagnostic'],f(row['ePDMS']),d(row['delta_main']),
                            d(row['delta_constants']),row['changed_choices'],f(row['conditional_regret'])])
                body+=details('先固定同一Q8，再看TLC／LK真值是否提供增量（特权诊断）',table(
                    ['范围','替换方式','ePDMS','相对原主方法','相对常数Q8','选择变化数','条件收益遗憾'],diagnostic)+
                    '<p>始终固定原F六头预测及同一Q8公式；新增项分别用TRAIN常数、真实TLC、真实LK、两者真值。只读TRAIN／TUNE，不训练、不读取TEST，也不是第五行普通模型或理论上限。条件遗憾按固定Base邻居监督计算，与最终联合策略EC成绩分开命名。</p>')
            body+=details('S2-18的训练、合成与因果解释边界',
                '<p>S6严格保留10／13／6的NC／DAC／DDC log系数及14／15／2的TTC／进度／HC组合。Q8固定为pNC×pDAC×pDDC×pTLC×(5pEP＋5pTTC＋2pLK＋2pHC)／14，不显式预测EC。两者不只相差两个头，旧项的系数和作用方式也变了，所以R2−R1不能解释为纯粹的头数效应。</p>'+
                '<p>原六项BCE均值不稀释，新增两项有效BCE乘1/3；全部有效时每头监督系数相同。原真实分差、TRAIN pair_scale及排序权重不变；两组都是85,813真实场景、四轮、global64、5,364次更新。新增头用隔离随机流、末层零权重和TRAIN均值logit偏置，原六头与共享交互模块初始化逐项一致；原视觉、车辆、轨迹编码和A3冻结。</p>'+
                '<p>EC依赖相邻实际计划，不能当作候选固有属性随意补一个第九头；本实验仍通过原真实边际排序和完整策略评价处理EC。TLC很稀少，总体通过率或BCE不能代替同场景候选区别、失败标签误差和真实选择增量。任何特权增量都不直接证明普通输入能够恢复该信息。</p>')
        body+='</section>'
    body+='<section id="scope"><h2>八、可以支持的结论与仍需保留的边界</h2>'+table(['证据层次','可支持的判断','不能据此宣称'],[
        ['候选库Oracle','当前候选中是否存在足够好的修法','整个空间理论上无法修复，或部署已达到该上限'],
        ['普通完整策略','这套匹配训练链路能兑现多少实际收益','一次微小差异就是稳定改进'],
        ['维度与重采样','空间约束及拟合稳定性在本配方中的作用','D48唯一必要，或已证明去掉的都是噪声'],
        ['强K1与多专家','当前拟合与预算下，单个条件映射和多个修法的差别','单网络在理论上不能表达多模态修复'],
        ['持平的对照','本配置下没有发现明显增量','排除了受到共同信息或训练瓶颈限制的所有实现'],
        ['新实际轨迹与多采样','在明确选择频率与匹配F条件下比较','不同决策信息和成本下的差距都是纯候选来源效应'],
        ['三训练seed','预声明路线的训练波动和重复表现','三个动作噪声等于三个独立训练，或反复TEST仍是盲测']])
    body+=details('完整普通结果、Oracle与所有来源，不只保留有利方案',result_table(models,False,True)+evidence(models))
    body+=details('全部普通模型的质量组改善与损伤，TRAIN／TUNE／TEST均保留',table(
        ['配置','范围','低分组增量','中间组增量','高分组增量','自然总体增量','选择非0候选比例'],
        [[h(row['label']),row['population']]+[d(group['delta_Base']) for group in row['groups']]+[
            d(row['delta_Base']),f(row['nonzero_candidate_fraction']*100)+'%'] for row in groups['rows']])+\
        '<p>“非0候选”是通用索引统计：对Base多采样，它表示其他噪声候选，不应称为表征干预；逐次选择组按实际全部决策计数。逐场景正负变化比例及群体贡献见本次生成的QUALITY_GROUPS.json，未按训练过采样比例加权。</p>')
    body+=details('可复现控制、失败记录与历史报告边界','<p>所有新库都获取自己的真实候选反馈，重新训练需要的A和F；只有实际函数身份相同时复用。相同数据划分、全局批量、曝光、损失、初始化与TUNE规则均由独立验收脚本核查。随机构库seed、配对列表、物理RMS和噪声映射在读取对应TEST之前冻结。正式任务沿用公共共享队列，DSW单卡调试，DLC真实16卡。提交脚本版本冻结，失败日志和新版本同时保留。</p><p>会话自助法区间用于探索性配对比较，未对全批多重比较作统一校正；同一TEST反复参与研究也不构成新的独立确认。训练seed、构库seed和动作噪声的变化须分别报告，不能用会话区间替代这些不确定性。</p><p>第一阶段四份V7专题报告已独立验收，作为冻结支持资产保留。本页新建综合文件，按研究问题整合两阶段；第17批专家共性报告不被改写。旧E1、自建辅助库、旧Nav1混合官方参照和前期失败部署实现均不代替当前共同基准。</p><p><code>'+h(B16/'PLAN.md')+'</code></p><p><code>'+h(ROOT/'resources/EXECUTION_SCOPE_V2.json')+'</code></p><p><code>'+h(ROOT/'resources/REPORT_DELIVERY_DECISION_V1.json')+'</code></p><p><code>'+h(work/'NORMALIZED_EVIDENCE.json')+'</code></p>')
    body+=details('保留的工程失败与等效修正，不混作科学负结果',table(
        ['部分','实际设置','可复核记录'],[
            ['四个临时节点的首项内容复核','每个新增节点先完成真实16卡资源验收再入队；新增的逐节点正式内容复核实际约26分钟才触发，均通过，不能记为5—10分钟检查。节点接入与科学内容检查是两类记录。',
             '<code>'+h(B16/'resources/temporary_extra_four_20261108_v1/FIRST_WORK_MONITOR_TIMING_NOTE_V1.json')+'</code>'],
            ['D1正式反馈内容复核','脚本部署晚于任务开始，首次正式内容抽查实际在约61分钟进行，不能冒充5分钟检查；长跑前真实16卡验收已通过。D2／D3设置为开始后约5分钟自动检查。',
             '<code>'+h(B16/'resources/DIMENSION123_MONITOR_TIMING_NOTE_V1.json')+'</code>'],
            ['九格反馈阶段的内容抽查','原监控覆盖A／F训练和最终验收，遗漏反馈生成阶段的5—10分钟外部抽查。当前两组首次专项复核实际约60.2／20.4分钟，均通过；后续加入只读自动检查。原长跑前真实16卡与worker逐例检查保留；已完成三组的额外回查同样不冒充早期检查。',
             '<code>'+h(ROOT/'resources/STATIC_FEEDBACK_MONITOR_TIMING_NOTE_V1.json')+'</code>'],
            ['S211原图一致性','单个已修复分支误用了以Base为首候选的仿射KV假设；新版本在该路径关闭仿射分解，正式模型／噪声不变。',
             '<code>'+h(ROOT/'resources/S211_RAW_CACHE_SCOPE_FIX_V1.json')+'</code>'],
            ['S210单候选舍入','保留原严格失败、批66逐位复现和标量实现；新版本显式给出数值门，真实分数与离散检查仍按原要求。',
             '<code>'+h(ROOT/'resources/S210_RAW_SCALAR_ROUNDING_POLICY_V1.json')+'</code>'],
            ['K1分布式端口','一组在参数更新前端口占用；归档旧空运行及完整日志，新任务只换到非临时端口范围，原训练核／配置不变。',
             '<code>'+h(ROOT/'recovery/K1_W256_L1_port_collision_v1/RECOVERY.json')+'</code>']]))
    body+=details('未展开的可选项与已取消项','<p>D16／D384各追加两个训练seed属于可选补强，本次没有展开；维度平台仍以已声明单seed结果及会话区间解释。Base的预定成本菜单选到N33，已同时覆盖等候选数和近预算点，因此不另按TEST寻找有利N。文献steering适配不在本批必做范围；已取消的独立K8消融与评分视觉消融也没有恢复。九格中的K4／K8是明确保留的数据量×容量实验，不是复活旧K8路线。</p>')
    if data['missing']:body+=details('尚待科学验收的有限任务清单','<p>本页是计算期间进度稿，以下未完成项不补数字、不算完成：</p>'+''.join('<p><code>'+h(path)+'</code></p>' for path in data['missing']))
    body+='</section>'
    toc=[('baseline','共同方法与评价口径'),('pairs','配对、分组与方向来源'),('space','子空间与几何稳定性'),('capacity','容量与构库数据需求'),('selection','预览、选择与最终执行'),('repeat','重复性与跨基准迁移'),('cost','原图成本与关键路径')]
    if extra.get('scope'):toc.append(('additional','随机干预、原生系统与合成'))
    toc.append(('scope','结论边界与完整证据'))
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第十六批：表征修复的完整消融与对照</title><style>'+CSS+'</style><nav><b>表征修复 · IL/v2</b><p class="muted">固定主方法 · 完整消融</p>'+''.join('<a href="#'+anchor+'">'+label+'</a>' for anchor,label in toc)+'</nav><main>'+body+'<footer>证据生成时间：'+stamp+'。普通ePDMS与特权Oracle、HUGSIM HDscore和来源PDMS分开报告。所有缺失值均明确留空。</footer></main></html>'
    preserved=[B16.parent/'doc/work-output/1106-il_v2_core_ablations_batch16'/name for name in ['frontend_ablations.html','dimension_and_expert_count.html','selection_ablations.html','ablation_summary.html']]
    hashes={str(path):ref(path)['sha256'] for path in preserved}
    OUT.parent.mkdir(parents=True,exist_ok=True)
    if OUT.exists():(work/'PREVIOUS_REPORT.html').write_bytes(OUT.read_bytes())
    temporary_report=OUT.with_name(OUT.name+'.'+stamp+'.tmp')
    with temporary_report.open('x') as handle:handle.write(document)
    os.replace(temporary_report,OUT)
    assert hashes=={str(path):ref(path)['sha256'] for path in preserved}
    receipt=dict(status='BUILT_B16_COMPREHENSIVE_REPORT_STRICT_PENDING_VISUAL_AND_QA' if strict else 'BUILT_B16_COMPREHENSIVE_PROGRESS_REPORT',
        report=ref(OUT),build=str(work),normalized_evidence=ref(work/'NORMALIZED_EVIDENCE.json'),
        quality_groups=ref(work/'QUALITY_GROUPS.json'),training_cost=ref(work/'TRAINING_COST.json'),transfer_summary=ref(work/'TRANSFER_SUMMARY.json'),
        figures=[dict(row,evidence=ref(row['path'])) for row in plots],
        stage1_four_reports_unchanged=hashes,ordinary_rows=len(models),missing=data['missing'],strict=strict,
        diagnostic_evidence=[ref(p) for p in [
            ROOT/'analysis/DIMENSION_LIBRARY_GEOMETRY_V1.json',
            ROOT/'analysis/DATA_SUBSET_LIBRARY_GEOMETRY_V1.json',
            ROOT/'analysis/DATA_SUBSET_WITHIN_K_V1.json',
            ROOT/'resources/STATIC_FEEDBACK_MONITOR_TIMING_NOTE_V1.json',
            ROOT/'resources/static_feedback_content_reviews_v1/COMPLETE.json',
            B16/'stage2_new_controls_v1/S216_targeted_build/ORACLE_COVERAGE_COMPARISON_V1.json',
            B16/'stage2_new_controls_v1/resources/SYNTHETIC_PROGRESS_RECOVERY_TASK_GRAPH_V4.json',
            B16/'stage2_new_controls_v1/resources/cache_worker_recovery_v4/DSW_IO_SCORES_ACCEPTANCE_V4.json',
            B16/'stage2_new_controls_v1/resources/cache_worker_recovery_v4/DLC_IO_PROBE_ACCEPTANCE_V1.json'] if p.exists()],
        generator_sources=[ref(ROOT/'code'/name) for name in ['build_comprehensive_v1.py','comprehensive_data_v1.py','comprehensive_figures_v1.py','comprehensive_quality_groups_v1.py','comprehensive_compute_cost_v1.py','comprehensive_transfer_summary_v1.py']])
    save(work/'BUILD.json',receipt)
    save(ROOT/'resources'/('COMPREHENSIVE_BUILD_STRICT_V1.json' if strict else 'COMPREHENSIVE_BUILD_PROGRESS_V1.json'),receipt)
    print('COMPREHENSIVE_REPORT_BUILT',OUT,'rows',len(models),'pending',len(data['missing']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--strict',action='store_true');main(p.parse_args().strict)
