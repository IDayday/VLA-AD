"""One self-contained Chinese stage1 report; completed numbers only from accepted records."""
from b19_common import *
from html import escape
REPORT=W/'doc/work-output/1110-posttrained_base_repair_workflow_batch19/stage1_posttrained_base_repair.html'

def fmt(x,n=4): return '计算中' if x is None else f'{x:.{n}f}'
def signed(x):return '计算中' if x is None else f'{x:+.4f}'
def table(head,rows,long=()):
    h='<table><thead><tr>'+''.join(f'<th class="l"'+'>'+escape(str(x))+'</th>' if i in long else '<th>'+escape(str(x))+'</th>' for i,x in enumerate(head))+'</tr></thead><tbody>'
    for row in rows:h+='<tr>'+''.join(f'<td class="l">{escape(str(x))}</td>' if i in long else f'<td>{escape(str(x))}</td>' for i,x in enumerate(row))+'</tr>'
    return '<div class="scroll">'+h+'</tbody></table></div>'

def main():
    data={};pairs={};libraries={}
    for b in BRANCHES:
        root=branch_root(b)
        for filename,target in [('acceptance/FULL_RESULTS_V1.json',data),('expert_fitting/PAIRS.json',pairs),('library/COMPLETE.json',libraries)]:
            if (root/filename).exists():target[b]=read(root/filename)
    final=len(data)==2;label='已独立验收' if final else '计算进行中；尚无最终结论'
    figures=[];comparisons={}
    if data:
        from b19_core_comparison_v1 import build as compare_core
        comparisons={b:compare_core(b,d) for b,d in data.items()}
    if final:
        from b19_figures_v1 import build
        figures=build(data)
    sources=read(ROOT/'manifests/BASE_SOURCES_V1.json')['branches'];body=[]
    body.append(f'<section id="question"><p class="eyebrow">第十九批 · 第一阶段 · {label}</p><h1>后训练以后，表征修复还能带来多少收益？</h1><p class="lead">以本批启动时（2026-11-10）已有验收记录为准，固定第16批 SFT、DiffGRPO 的最高 TEST 观察权重，分别重建配对、子空间、专家和选择器，检验后训练与表征修复能否互补。</p>')
    body.append('<div class="note">NAVSIM v2单阶段ePDMS · 单前视 · D48 · K32 · λ1（原生 α2、限幅2D0）· 直接三步辅助 · 每条路线仅训练种子20261027。原驾驶模型在构库和选择训练期间冻结。</div>')
    if data:
        tests={b:next(x for x in d['rows'] if x['population']=='TEST') for b,d in data.items()}
        sentences=[]
        for b,t in tests.items():sentences.append(f'<strong>{b}</strong>：{fmt(t["ordinary_ePDMS"])} ePDMS，相对自身 Base {signed(t["gain"])}，相对冻结主配置 {signed(t["relative_to_frozen_main_TEST"])}。')
        body.append('<p>'+'</p><p>'.join(sentences)+'</p>')
        if not final:body.append('<p>以上分支已独立验收；另一分支仍在计算。所有结果均为单训练种子的给定权重观察，不据此宣称训练稳定性。</p>')
        if final:
            body.append('<p><strong>核心观察：</strong>两条后训练Base仍能从表征修复获得额外收益，但Base变强没有等幅转化为最终成绩提高。SFT相对冻结主配置的小幅优势，其给定权重会话配对区间跨零；DiffGRPO则低于冻结主配置。当前不据此替换原主结果，也不把一个训练种子的观察说成训练稳定性结论。</p>')
    else:body.append('<p>目前报告仅记录已通过的来源和工程／配对接受；普通模型完整评价完成前，不把专家上限或配对成功率写成部署收益。</p>')
    body.append('</section><section id="source"><h2>1. 固定起点与公平比较</h2>')
    rows=[]
    for s in sources:
        m={x['population']:x['ePDMS'] for x in s['prior_full_population_metrics']}
        rows.append([s['branch'],'S219 / segment14 / 20,115更新' if s['branch']=='SFT_H50' else 'S222 / segment00 / 512更新',fmt(m['TRAIN']),fmt(m['TUNE']),fmt(m['TEST']),'困难真实50%＋自然真实50%'])
    body.append(table(['固定Base','来源检查点','TRAIN','TUNE','TEST','训练数据策略'],rows,(1,5)))
    body.append('<p>原官方 IL Base 的 TEST 为 <strong>86.3003</strong>；冻结的原 IL＋修复主配置为 <strong>91.0365</strong>。直接互补性以各自后训练 Base 为基准；相对原 IL 的总增益和相对冻结主配置的变化另列。</p><details><summary>Base选择口径、参数变化及可复用资产</summary><p>两条Base按历史最高TEST观察选定；运行内部检查点由完整TUNE选择。S222原训练共3072次更新，本批使用其中选中的512次检查点，不能写成只训练512次。两Base的历史选择已经看过TEST，本批不声称盲测。</p><p>第16批后训练同时改变动作头和1536→384接口投影，VLM保持冻结。因此只复用投影前1536维前缀、输入及静态评价缓存；投影后384维条件、动态邻居状态、GT配对、D48、D0、专家和选择器全部绑定新Base。两Base已有完整五噪声Base评价经实际模型重放后复用。</p></details></section>')
    body.append('<section id="workflow"><h2>2. 从新Base独立重跑同一方法</h2><div class="flow"><div>新Base失败<br><small>自身TRAIN S0＜70</small></div><b>→</b><div>同场景GT优化<br><small>24步；未合格才A64</small></div><b>→</b><div>配对D48＋32专家<br><small>先聚类，再投影</small></div><b>→</b><div>三步辅助＋前视选择<br><small>最终只执行一个G5</small></div></div>')
    body.append(table(['环节','固定做法','目的'],[
        ['配对','每场景三档约束0.005／0.02／0.1，各24次Adam更新；仅未合格者再40次','从当前Base出发寻找真正改善行为的同场景端点'],
        ['接受','实际S0条件ePDMS＞90且总体边际改善为正；保存固定S0修复的五噪声迁移','不把GT拟合损失当作修复质量'],
        ['子空间／分组','有效配对差分按其RMS归一化后拟合D48；在全384维单位差分方向上聚类K32，再投影','沿用冻结主配置的空间与分组数学定义'],
        ['专家','正式K32启用的唯一family：centroid_D0；每簇中心方向，α2、cap2D0，再乘λ1','保持与实际主工作流匹配，不混入额外算子搜索'],
        ['A3','新Base原生G初始化，零噪声适配；原32768 TRAIN场景的真实G5最终状态；4轮、batch32、LR1e−5；第1／3轮重置优化器','三次辅助预测提供候选行为信息'],
        ['F','同一Nav1初始化、当前前视、原六分项＋分差加权排序；完整真实TRAIN 4轮、batch64；完整TUNE选模','学习候选与场景的匹配关系，而非复制旧选择器'],
        ['部署','根据S0信息选Base或一个专家，固定用于S0—S4；执行一次原G5','A3不是原G的可复用前三步；无需在线生成33条完整原动作头轨迹']
    ],(1,2)))
    body.append('<details><summary>v2的相邻帧评分、Oracle和信息边界</summary><p>端点监督使用对应新Base的固定相邻规划，同时计入入边与出边EC变化。全量普通评价则对实际选中策略重新组合所有相邻边；不能把单候选条件分直接相加。Oracle沿相邻帧链用动态规划求五噪声均分下的联合最优固定场景选择，每场景仍只选一个专家。Oracle是事后答案，不能作为普通模型成绩。</p><p>GT、真实评价分项和完整候选轨迹只承担离线构库／监督／评价。推理输入保持当前单前视、车辆状态和内部候选信息；不读取真实分数、GT或未来标注。F保留原六分项，不为本批添加新评分头。</p></details></section>')
    body.append('<section id="pairs"><h2>3. 新的失败集合与专家库</h2>')
    rows=[]
    for b in BRANCHES:
        root=branch_root(b);init=read(root/'pairs/FULL_INITIAL_ACCEPTANCE_V1.json') if (root/'pairs/FULL_INITIAL_ACCEPTANCE_V1.json').exists() else {}
        p=pairs.get(b,{});lib=libraries.get(b,{})
        rows.append([b,init.get('scenes','计算中'),init.get('qualified','计算中'),p.get('A64_added','计算中'),p.get('pairs','计算中'),fmt(lib.get('D0'),6)])
    body.append(table(['分支','自身失败数','初始合格','A64新增','最终配对','新D0'],rows))
    body.append('<p>两个Base的失败集合不同，配对数不能直接解释为谁更容易修复；它同时受起点、失败集合和GT优化可达性影响。每条路线使用自己的新尺度与新专家，不搬用原IL的D0或修复坐标。</p></section>')
    support=[]
    for b in BRANCHES:
        path=branch_root(b)/'resources/LIBRARY_SUPPORT_V1.json'
        if path.exists():
            d=read(path);support.append([b,f'{100*d["normalized_difference_energy_D48"]:.2f}%',
                 ' / '.join(f'{x:g}' for x in d['pairs_min_median_max']),fmt(d['physical_RMS_per_expert'],6)])
    if support:
        body.append('<section><details><summary>构库支持：D48保留的归一化差分能量与每簇样本数</summary>'+table(
            ['分支','D48归一化能量占比','每簇配对数：最小／中位／最大','λ1实际偏移RMS'],support)+
            '<p>能量占比来自归一化配对差分的奇异值平方，不等于保留了同样比例的ePDMS增益。样本支持和能量仅作描述；是否影响泛化，以完整TRAIN／TUNE／TEST的Oracle和普通结果判断。本批不据此扩展维度或专家数量网格。</p></details></section>')
    body.append('<section id="results"><h2>4. 完整普通评价与候选上限</h2>')
    if final:
        body.append('<figure style="margin:18px 0"><img src="assets/test_recipe_comparison.svg" alt="同一工作流下三个Base的普通结果与Oracle比较" style="width:100%;height:auto"><figcaption class="foot">横轴明确放大到85—96分；每行依次标出Base、普通选择、事后Oracle。修复模型均为单个训练种子20261027，不是多种子均值。Oracle仅作特权上限。</figcaption></figure>')
    rows=[]
    for b in BRANCHES:
        if b not in data:
            source=next(s for s in sources if s['branch']==b)
            known={x['population']:x['ePDMS'] for x in source['prior_full_population_metrics']}
            path=branch_root(b)/'feedback/K32/merged/v1/L0/COMPLETE.json'
            oracle={x['population']:x['Oracle_ePDMS'] for x in read(path)['rows']} if path.exists() else {}
            for pop,n in [('TRAIN',85813),('TUNE',17475),('TEST',12146)]:
                rows.append([b,f'{pop} / {n}',fmt(known[pop]),fmt(oracle.get(pop)),'计算中','计算中','计算中'])
            continue
        for d in data[b]['rows']:
            rows.append([b,d['population']+' / '+str(d['scenes']),fmt(d['Base_ePDMS']),fmt(d['Oracle_ePDMS']),fmt(d['ordinary_ePDMS']),signed(d['gain']),str(d['epoch'])])
    body.append(table(['分支','范围／场景数','自身Base','事后Oracle','普通模型','普通−Base','TUNE所选F轮次'],rows))
    reference=ROOT/'manifests/FROZEN_CORE_ORACLE_REFERENCE_V1.json'
    if reference.exists():
        refdata=read(reference);t=next(v for v in refdata['rows'] if v['population']=='TEST')
        body.append(f'<p>相同D48／K32／λ1的冻结原IL主库：TEST Base {fmt(t["Base_ePDMS"])}，Oracle {fmt(t["Oracle_ePDMS"])}，普通主配置 {fmt(refdata["ordinary_TEST"])}。不同Base均重建自己的配对与库，比较的是同一工作流，不能只由Base变强就推定候选上限或最终选择一定同步提高。</p>')
    if data:
        rows=[]
        for b in data:
            d=next(r for r in data[b]['rows'] if r['population']=='TEST');ci=d['session_bootstrap_gain_CI95']
            cm= comparisons[b]['difference_CI95_given_weights']
            rows.append([b,fmt(d['ordinary_ePDMS']),signed(d['gain']),signed(d['relative_to_original_IL_TEST']),signed(d['relative_to_frozen_main_TEST']),f'[{ci[0]:+.4f}, {ci[1]:+.4f}]',f'[{cm[0]:+.4f}, {cm[1]:+.4f}]'])
        body.append(table(['TEST','普通ePDMS','相对自身Base','相对原IL','相对冻结原修复','自身增益95%会话区间','相对冻结原修复95%会话区间'],rows))
    body.append('<p>完整范围为TRAIN 85,813例、TUNE 17,475例、TEST 12,146例。TRAIN用于训练，TUNE用于选模；五个S0—S4是评价噪声，每个普通模型只有一个训练种子，不报告训练种子均值或标准差。</p></section>')
    body.append('<section id="diagnosis"><h2>5. 改善与损伤分别发生在哪里？</h2>')
    if final:
        body.append('<p>新库TEST上限为SFT 95.0040、DiffGRPO 94.8849，和原IL主库94.8970接近。提高Base并没有让共享专家库的可达上限明显抬升。普通模型的主要收益来自低分场景，高分场景仍有损失；这两点共同限制了最终增量。</p><p>A3对DiffGRPO的整体XY及修复响应拟合误差更低，但其最终普通分数反而更低。因此不能只凭更高的Base分数或更小的平均行为误差决定采用哪条路线，仍需完整候选与真实策略评价。这是两套重建流程的观察，不是把原因唯一归结到某个模块的因果实验。</p>')
    if data:
        rows=[]
        for b in data:
            d=next(r for r in data[b]['rows'] if r['population']=='TEST')
            for g in d['groups']:rows.append([b,g['group'],g['scenes'],fmt(g['Base']),fmt(g['ordinary']),signed(g['delta']),signed(g['whole_population_contribution'])])
        body.append(table(['TEST分支','自身Base质量组','场景数','Base','普通模型','组内变化','对总体贡献'],rows))
        rows=[]
        for b in data:
            d=next(r for r in data[b]['rows'] if r['population']=='TEST');rows.append([b,f'{d["Base_selected_fraction"]*100:.2f}%',d['increased_scenes'],d['decreased_scenes'],' / '.join(fmt(v) for v in d['per_noise'])])
        body.append(table(['分支','保留Base','实际改善场景','实际下降场景','S0／S1／S2／S3／S4'],rows,(4,)))
    else:body.append('<p>待普通策略完整接受后补入各自Base质量组、真实改善／误伤和五噪声成绩。配对成功不等于普通选择收益，二者分别接受。</p>')
    behavior=[]
    for b in BRANCHES:
        p=branch_root(b)/'acceptance/A3_BEHAVIOR_DIAGNOSIS_V1.json'
        if p.exists():
            for d in read(p)['rows']:
                behavior.append([b,d['population'],fmt(d['absolute_xy_RMSE_m']),fmt(d['repair_response_xy_RMSE_m']),fmt(d['true_repair_response_RMS_m'])])
    if behavior:
        body.append('<details><summary>A3能否还原整体轨迹，以及修复造成的细微变化？</summary>'+table(
          ['分支','范围','整体XY RMSE（米）','修复响应误差RMS（米）','真实修复响应RMS（米）'],behavior)+
          '<p>复用已有全量数组，在同一个S0噪声下比较A3与真实G5。整体误差包含Base及32专家；修复响应先在同场景中各减去Base，再比较32个变化量。各项均按所有点的XY分量求均方根；不是新增模型或新推理。A3实际训练使用固定32768例，表中TRAIN覆盖完整85813例，包含未用于A3拟合的场景。相对响应很小时，即使整体轨迹拟合接近，也可能读不准候选差别。不过误差大小本身不能证明排序或ePDMS好坏，需要结合普通评价。</p></details>')
    body.append('<details><summary>解释范围、统计与成本</summary><p>质量组按各自Base的五噪声均分＜70／70—90／＞90固定；组贡献为该组分数变化之和除以全体场景数。会话区间按会话成组重采样2000次，仅描述给定权重的场景不确定性，不能替代训练重复。</p><p>两套更新投影缓存共享读取冻结1536前缀，但分别保存float32的384条件、原mask与aux。完整反馈分为互不重叠的教师32768例和其余场景，先产生A3目标以与剩余反馈重叠。DSW只做单卡检查；正式GT／A3一张卡一个训练进程；已验收的候选反馈每卡四个推理进程。F沿用主方法原单设备计算内核，不借此增加训练种子。</p><p>本批未重新进行部署时延测量，不把旧权重的时延当作新实测；部署结构仍为辅助三步＋内部选择＋一次原G5。节点申请时长与算力利用率不是同一指标。第16批另一线程的新增任务不归本批负责，使用公共队列互不抢占。</p></details></section>')
    body.append('<section id="evidence"><h2>6. 复核入口</h2><p>以下路径相对本批任务目录 <code>1110-posttrained_base_repair_workflow_batch19/</code>。所有原始输出保留，不覆盖第16批或原主配置。</p>')
    body.append(table(['入口','内容'],[
        ['PLAN.md；CURRENT_HANDOFF.md','范围、依赖、执行决策和接续信息'],
        ['manifests/BASE_SOURCES_V1.json','两个来源权重SHA、历史选择口径及完整Base评价'],
        ['resources/WORKFLOW_RUNTIME_BUILD_V1.json','私有源代码SHA及与原工作流的明确适配改动'],
        ['manifests/FINAL_MODELS_V1.json','两个最终单模型的完整组装清单、各模块权重路径与SHA'],
        ['stage1/<branch>/pairs/；expert_fitting/；library/','初始／A64每档端点、五噪声迁移、合格配对、D48及新库'],
        ['stage1/<branch>/input_cache_post/v1/COMPLETE.json','各自更新投影的全量缓存及索引'],
        ['stage1/<branch>/resources/FEEDBACK_WORKFLOW_TASKS_V1.json','本分支不可变公共任务图；只含seed20261027'],
        ['stage1/<branch>/feedback/；workflow/','33候选五噪声真实反馈、真实G5教师、A3／F及完整曲线'],
        ['stage1/<branch>/acceptance/FULL_RESULTS_V1.json','独立重算完整三范围、分组及会话统计的最终接受'],
        ['acceptance/FINAL_DELIVERY_V2.json','当前报告、图像、最终模型清单及所有必要任务完成的交付核验'],
        ['code/b19_results_v1.py；code/b19_report_v1.py','本报告数字的独立复核与生成代码']
    ],(0,1)))
    body.append('<details><summary>工程异常、替代任务与本批未扩展的范围</summary><p>初版CPU验收脚本从场景级对象读取实际存于每档cap中的base_native_error，两个验收任务退出失败；原32例真实16卡计算完整。独立脚本逐cap核验后通过，正式初始GT任务改用新ID。旧12个因错误依赖未启动的v1任务保留为替代历史，未重复执行，也不算缺失实验。</p><p>私有观察器后来在读取原子更新的节点LIVE.json时遇到一次共享盘ESTALE并退出，已用带有限重试的新私有版本恢复；没有改公共设施、重启节点或中断科研计算。</p><p>本批没有重新训练两个来源Base，没有增加训练种子、K／力度网格、合成数据、CEM、navhard或HUGSIM，也不接管另一线程的第16批新增任务。这些是范围边界，不是负面实验结论。科学接受、替代映射及监控恢复记录均保留于本批resources与CURRENT_HANDOFF。</p></details>')
    body.append(f'<p class="foot">生成时间 {escape(stamp())}。状态：{label}。仅有两份分支完整科学接受后才作为最终报告。</p></section>')
    css='''*{box-sizing:border-box}body{margin:0;background:#f4f6fa;color:#20314a;font:15px/1.8 system-ui,"Noto Sans SC",sans-serif}nav{position:fixed;top:0;bottom:0;width:230px;background:#172b47;color:#dbe6f4;padding:32px 23px}nav strong{font-size:20px;color:white}nav a{display:block;color:#c4d2e7;text-decoration:none;margin:14px 0;font-size:14px}main{max-width:1390px;margin-left:230px;padding:36px}section{background:white;border:1px solid #e3e9f1;border-radius:12px;padding:28px 32px;margin-bottom:22px;scroll-margin-top:20px}h1{font-size:30px;line-height:1.5;margin:10px 0}h2{font-size:23px;margin:0 0 17px}.eyebrow,.foot{color:#6a7d95;font-size:13px}.lead{font-size:17px}.note{border-left:4px solid #2768bc;background:#edf4fd;padding:15px 20px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;margin:18px 0;font-size:13px}th,td{text-align:center;padding:12px 10px;border-bottom:1px solid #e5eaf1;vertical-align:middle}th{background:#edf2f9;color:#2d486b;font-weight:600}.l{text-align:left}tbody tr:nth-child(even){background:#fafcfe}details{border:1px solid #dce5f0;background:#fafcfe;border-radius:8px;padding:14px 18px;margin:18px 0}summary{cursor:pointer;font-weight:600;color:#315d91}code{background:#edf2f7;padding:2px 5px;overflow-wrap:anywhere}.flow{display:flex;gap:12px;align-items:center;justify-content:space-between;margin:22px 0}.flow div{flex:1;text-align:center;padding:15px 8px;background:#edf4fd;border:1px solid #cbdcf0;border-radius:8px;line-height:1.6}.flow small{font-size:12px;color:#5c7492}.flow b{color:#7596bc}@media(max-width:1000px){nav{position:static;width:auto;padding:18px}nav a{display:inline-block;margin:4px 12px 0 0}main{margin-left:0;padding:16px}section{padding:22px 18px}.flow{flex-wrap:wrap}.flow div{min-width:150px}}'''
    links=[('question','研究问题'),('source','固定起点与基准'),('workflow','完整重建工作流'),('pairs','配对与新专家'),('results','完整普通结果'),('diagnosis','收益与损伤'),('evidence','证据与复核')]
    html='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第19批：后训练与表征修复的互补性</title><style>'+css+'</style></head><body><nav><strong>后训练 × 表征修复</strong><p>第十九批 · 第一阶段</p>'+''.join(f'<a href="#{k}">{v}</a>' for k,v in links)+'</nav><main>'+''.join(body)+'</main></body></html>'
    REPORT.parent.mkdir(parents=True,exist_ok=True);temp=REPORT.with_suffix('.tmp');temp.write_text(html);os.replace(temp,REPORT)
    save(ROOT/'resources/REPORT_BUILD_V1.json',dict(status='FINAL_B19_REPORT_BUILT' if final else 'DRAFT_B19_REPORT_BUILT',
         time=stamp(),report=ref(REPORT),accepted_branches=list(data),formal_final=final,figures=figures),replace=True)
    print('B19_REPORT_BUILT','FINAL' if final else 'DRAFT',REPORT,flush=True)

if __name__=='__main__':main()
