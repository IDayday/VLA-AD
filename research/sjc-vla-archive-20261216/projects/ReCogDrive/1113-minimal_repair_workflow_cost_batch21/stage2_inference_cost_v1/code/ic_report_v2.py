"""Separate Chinese report for inference cost, with embedded archival figures."""
from ic_common_v2 import *
import base64,html,io
import numpy as np

NAMES={'IL_BASE':'官方 IL Base','K32_MAIN':'正式 K32 主方法','BASE33_F':'Base33＋匹配评分器'}
LABELS={'preprocessing':'原图解码与两路预处理','input_transfer':'输入传输',
    'recogdrive_visual':'ReCogDrive 视觉','recogdrive_vlm_without_visual':'语言骨干／连接器及接口（除视觉）',
    'drivor_visual':'DrivoR 前视视觉与车辆编码','expert_construction':'专家构造',
    'candidate_behavior':'候选行为与查询编码','joint_scoring':'33候选联合评分',
    'final_action':'所选原 G 五步','output_transfer':'轨迹输出传输'}
FLABELS={'DrivoR_vehicle_encoder':'车辆状态编码','DrivoR_front_visual':'DrivoR 前视视觉',
    'ReCogDrive_visual_connector_VLM':'ReCogDrive 视觉＋连接器＋语言骨干','interface_projection':'原接口投影',
    'A_three_step_behavior':'33候选 A 三步预览','candidate_query_encoding':'轨迹／查询编码',
    'joint_F_attention':'联合 F 自注意力／交叉注意力','F_six_component_heads':'六分项输出头',
    'selected_original_G5':'所选原 G 五步','Base33_G5_all_candidates':'33条 Base 原 G 五步'}


def f(v,n=3):return format(float(v),f',.{n}f')
def esc(v):return html.escape(str(v))
def table(headers,rows,left=()):
    def cell(tag,i,value):return '<'+tag+(' class="left"' if i in left else '')+'>'+str(value)+'</'+tag+'>'
    return '<div class="scroll"><table><thead><tr>'+''.join(cell('th',i,x) for i,x in enumerate(headers))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(cell('td',i,x) for i,x in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def details(title,body):return '<details><summary>'+title+'</summary>'+body+'</details>'
def section(ident,title,body):return f'<section id="{ident}"><h2>{title}</h2>{body}</section>'
def code(value):return '<code>'+esc(value)+'</code>'


def chart(fig,name):
    folder=ROOT/'analysis/figures_v2';folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/(name+'.svg'),bbox_inches='tight')
    data=io.BytesIO();fig.savefig(data,format='png',dpi=170,bbox_inches='tight')
    (folder/(name+'.png')).write_bytes(data.getvalue())
    return '<img class="figure" alt="'+esc(name)+'" src="data:image/png;base64,'+base64.b64encode(data.getvalue()).decode()+'">'


def figures(models):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'runtime/matplotlib'))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#50789b','#1d8b86','#bd8152'];names=['IL Base','K32 repair','Base33 + F']
    fig,axes=plt.subplots(1,3,figsize=(12.4,3.6))
    for ax,key,title in zip(axes,['time','flops','memory'],['Raw-image latency (ms)','Algorithmic TFLOP / request','Peak allocated memory (GiB)']):
        values=[m['timing']['P50'] if key=='time' else m['FLOPs']['mean']/1e12 if key=='flops' else m['peak_allocated_bytes']/2**30 for m in models]
        bars=ax.bar(names,values,color=colors,width=.58)
        for bar,v in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f'{v:.2f}',ha='center',va='bottom',fontsize=9)
        ax.set_title(title,fontsize=10);ax.set_ylim(0,max(values)*1.17);ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();overview=chart(fig,'three_route_costs');plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4.7));palette=plt.get_cmap('tab10');labels=list(LABELS)
    for k,m in enumerate(models):
        row=m['representative']
        # Plot inclusive backbone as its two non-overlapping semantic parts.
        from ic_summarize_v1 import intervals
        spans=intervals(row)['spans']
        for label,items in spans.items():
            if label not in labels:continue
            for a,b in items:ax.broken_barh([(a,b-a)],(k-.24,.48),facecolors=palette(labels.index(label)%10))
    ax.set_yticks(range(3),names);ax.invert_yaxis();ax.set_xlabel('Time since JPEG bytes + vehicle state ready (ms)')
    ax.set_title('One observed request nearest each route median; concurrent intervals remain overlapped',fontsize=11)
    import matplotlib.patches as mp
    ax.legend(handles=[mp.Patch(color=palette(i%10),label=label) for i,label in enumerate(labels) if any(label in [x[0] for x in v['representative']['intervals']] for v in models) or label=='recogdrive_vlm_without_visual'],
        loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3,fontsize=8,frameon=False)
    ax.spines[['top','right']].set_visible(False);fig.tight_layout();timeline=chart(fig,'observed_concurrent_timelines');plt.close(fig)
    return overview,timeline


def run():
    summary=read(ROOT/'analysis/SUMMARY_V2.json');models=summary['models'];by={m['route']:m for m in models}
    protocol=read(ROOT/'manifests/PROTOCOL.json');qa=read(ROOT/'acceptance/TIMINGS_TRUE_EPDMS_V1.json')
    fp=read(ROOT/'acceptance/PROFILES_FULL_128_V1.json');cost=read(ROOT/'analysis/POOL_COST_AND_NO_FILL_V2.json')
    quality=read(ROOT/'manifests/QUALITY_REFERENCES_V1.json');main=by['K32_MAIN'];base=by['IL_BASE'];multi=by['BASE33_F']
    overview,timeline=figures(models);parts=[]
    reproduced=summary['reproduction']['within_predeclared_engineering_band']
    outcome='在事前声明的工程范围内复现' if reproduced else '未完全落入事前声明的工程复现范围'
    lead=f'<p>原正式 K32 的本次 P50／P95 为 <b>{f(main["timing"]["P50"],2)}／{f(main["timing"]["P95"],2)} ms</b>，峰值 allocated 为 <b>{f(main["peak_allocated_bytes"]/2**30,3)} GiB</b>；{outcome}。本次复用的是历史正式权重，不是第21批重新训练的 G1／G2。</p>'
    lead+=f'<p>相对 IL Base，主方法增加 {f(main["relative_to_IL_BASE"]["P50_delta_ms"],2)} ms、每请求 {f(main["relative_to_IL_BASE"]["FLOPs_delta"]/1e12,4)} TFLOP。Base33 与主方法的计算量只相差 {f((multi["FLOPs"]["mean"]-main["FLOPs"]["mean"])/1e12,4)} TFLOP，延时却不同：合批、共享条件与串行依赖决定了实际等待时间，不能用候选数或去噪步数代替实测。</p>'
    lead+='<p class="notice">本表是单前视、单场景、PPU-ZW810E 单卡参考性能。主计时从原始 JPEG 字节和车辆状态可用开始，含重新解码及全部神经计算；磁盘读取另表。每个请求只用一张卡，16张卡是16个独立副本，不是16卡合力加速一个场景。</p>'
    metrics=[]
    for m in models:
        r=m['route'];rel=m['relative_to_IL_BASE'];metrics.append([NAMES[r],f(quality['TEST_ePDMS'][r],4),f(m['timing']['P50'],3),f(m['timing']['P95'],3),
            f(m['peak_allocated_bytes']/2**30,4),f(m['peak_reserved_bytes']/2**30,4),f(m['FLOPs']['mean']/1e12,6),f(m['FLOPs']['mean']/1e15,8),
            f(rel['P50_delta_ms'],3),f(rel['P50_ratio'],4)+'×'])
    lead+=table(['路线','既有完整TEST ePDMS','P50 ms','P95 ms','allocated GiB','reserved GiB','TFLOP/请求','PFLOP/请求','比Base多 ms','时延/Base'],metrics,left=(0,))
    lead+='<p>效果分来自各自已经验收的12,146例、S0—S4完整TEST，不是本次128例测速面板的新成绩。K32按S0预览固定场景专家；Base33每次从当前噪声的33条真实Base候选中重新选择，决策时机不同。K32的历史代表由所有已测路线最高TEST观察选定，不标成新盲测或仅验证集选出的跨配置优胜者。</p>'+overview
    parts.append(section('results','1．三条路线的当前成本与效果',lead))
    oldrows=[]
    for m in models:
        r=m['route'];old=protocol['historical_values'][r]
        oldrows.append([NAMES[r],f(old['P50_ms'],3),f(m['timing']['P50'],3),f(100*(m['timing']['P50']/old['P50_ms']-1),2)+'%',
            f(old['P95_ms'],3),f(m['timing']['P95'],3),f(100*(m['timing']['P95']/old['P95_ms']-1),2)+'%',
            f(old['peak_GiB'],4),f(m['peak_allocated_bytes']/2**30,4)])
    body='<p>同一主卡依次运行 Base→K32→Base33；其他卡按编号轮换顺序。每条路线独立进程，仅装载实际所需模型。复核历史 Runtime 与仿射缓存源码，与归档字节一致；权重、原图、形状、噪声、候选集合、选择公式均固定。没有为了追历史三个数更换权重或挑测速版本。</p>'
    body+=table(['路线','旧P50','新P50','P50变化','旧P95','新P95','P95变化','旧峰值GiB','新峰值GiB'],oldrows,left=(0,))
    body+='<p>事前工程判据：P50与P95相对差各≤5%；allocated差≤max(旧值×5%, 0.25 GiB)。这只是工程复现范围，不是模型效果等价界。复现结果允许不通过，不反复测速直到遇到理想值。本阶段仅保留这一套冻结正式测量。</p>'
    rows=[]
    for rep in summary['replicas']:
        for m in rep['models']:rows.append([rep['card'],NAMES[m['route']],f(m['P50_ms']),f(m['P95_ms']),f(m['peak_allocated_bytes']/2**30,4),f(m['peak_reserved_bytes']/2**30,4)])
    body+=details('全部16个单卡副本：主表事先固定card0，不挑最快卡',table(['卡','路线','P50 ms','P95 ms','allocated GiB','reserved GiB'],rows,left=(1,)))
    rows=[]
    for m in models:
        for r in m['repetitions']:rows.append([NAMES[m['route']],r['repetition']+1,f(r['P50']),f(r['P95']),f(r['mean'])])
    body+=details('同一128场景的五次计时重复',table(['路线','重复','P50 ms','P95 ms','均值ms'],rows,left=(0,)))
    rows=[]
    for m in models:
        d=m['relative_to_IL_BASE']['timing_mean_scene_paired'];lo,hi=d['scene_paired_mean_95pct']
        rows.append([NAMES[m['route']],f(d['mean_delta_ms']),f(lo)+' ～ '+f(hi)])
    body+=details('场景配对的平均时延差区间',table(['路线相对Base','平均差ms','场景bootstrap 95%区间ms'],rows,left=(0,))+'<p>每次重采样以场景为单位，保留该场景全部五次重复。区间反映面板与运行波动，不是训练种子或模型分数置信区间；16张同机卡也不是16台独立硬件抽样。</p>')
    parts.append(section('reproduction','2．历史数字复现与运行波动',body))
    body='<p>把一条轨迹写成33条，并不会把全部VLM重跑33遍。三路线每场景共享一次原视觉／语言骨干；Base33还共享同一Base条件的K/V投影。K32固定偏置可把条件投影拆成公共部分与常量修复部分，A三步和所选原G五步分别执行，不把A结果接成原G前缀。</p>'
    body+=table(['阶段','IL Base','K32主方法','Base33＋F'],[
        ['原驾驶视觉／VLM','1次','1次','1次'],['额外前视DINO','无','1次，与主分支重叠','1次，与主分支重叠'],
        ['候选来源','1条原G五步','33条件，A三步预览','33独立噪声，原G五步合批'],['联合评分','无','33候选一次','33候选一次'],
        ['输出','已有Base轨迹','对选中条件再执行一次原G五步','直接返回已生成的选中轨迹']],left=(0,))
    totals=[]
    for m in models:totals.append([NAMES[m['route']],f(m['FLOPs']['mean']/1e12,6),f(m['FLOPs']['median']/1e12,6),f(m['FLOPs']['P95']/1e12,6),
        f(m['registered_matrix_FLOPs']['mean']/1e12,6),f(m['scalar_estimate_FLOPs']['mean']/1e12,6),f(m['relative_to_IL_BASE']['FLOPs_ratio'],6)+'×'])
    body+=table(['路线','平均TF/请求','中位TF/请求','P95 TF/请求','矩阵／注意力TF','标量估算TF','计算量/Base'],totals,left=(0,))
    body+='<p>128例均逐例执行计数，裁块与有效序列／候选形状一致，所以平均、中位和P95相同；这不是拿一个短场景代替全体。一次乘加=2 FLOPs。结果为模型算法计算量：注册矩阵、卷积、注意力公式加标量估算，单位为每请求，不乘五次重复或16副本，也不是PFLOP/s、账单或硬件指令计数。</p>'
    stages=[]
    for m in models:
        for v in m['FLOP_stages']:stages.append([NAMES[m['route']],FLABELS.get(v['label'],v['label']),f(v['matrix_FLOPs']['mean']/1e12,8),f(v['scalar_estimate_FLOPs']['mean']/1e12,8),f(v['total']['mean']/1e12,8)])
        stages.append([NAMES[m['route']],'模块外分数／控制张量的标量运算','0',f(m['residual_scalar_FLOPs']['mean']/1e12,8),f(m['residual_scalar_FLOPs']['mean']/1e12,8)])
    body+=details('各阶段计算量：总图与分解分别计数，不把二者相加',table(['路线','阶段','矩阵TF','标量TF','合计TF'],stages,left=(0,1)))
    body+=details('覆盖、估算与编译器边界','<p>全部Linear、卷积及融合SDPA矩阵／注意力计算均已覆盖，分解与总图的矩阵残差为0。归一化、激活、softmax、融合注意力内部scale等采用保存的可审核公式；随机数、常量填充、mask赋值、CPU解码和几何控制单列，不冒充浮点乘加。</p>'
        '<p>唯一未定的浮点插值为视觉位置网格32×32→32×32的bicubic。不能假定供应商内核自动走零计算拷贝，因此另列保守上界268,435,456 FLOPs/请求，不并入声称精确的主值；约占总量0.0018%，不改变表中量级判断。</p>'
        '<p>计数探针与正式计时分开。计数器和Inductor的FakeTensor不兼容，保留失败后，仅在计数探针中关闭编译，保持实际K/V缓存及仿射运算，并逐例与未挂探针的编译输出比较。计时仍运行原编译实现。模型算法FLOPs不等于供应商最终融合内核实际发出的硬件运算指令。</p>')
    parts.append(section('compute','3．实际优化图计算了什么',body))
    body='<p>原始视觉／语言骨干与图像预处理位于三路线的共同关键路径。DINO通常较早完成，之后的A预览、联合评分与原G存在先后依赖。下面保存真实时间区间，既不把视觉子层与整个VLM重复收费，也不把不同线程／流的重叠时间简单相加。</p>'+timeline
    timing=[]
    for m in models:
        for v in m['stages']:
            label=LABELS.get(v['label'],v['label'])
            if v['label']=='final_action' and m['route']=='BASE33_F':label='已有轨迹索引（不再执行G）'
            timing.append([NAMES[m['route']],label,f(v['mean']),f(v['P50']),f(v['P95']),f(v['mean_share_of_request_percent'],2)+'%'])
    body+=table(['路线','阶段区间并集','均值ms','P50 ms','P95 ms','占平均请求时长'],timing,left=(0,1))
    body+='<p>“候选行为”沿用原Trace边界，包含相应轨迹到查询的编码；计算量表可以细分查询编码，但这里不虚构独立延时。固定偏置在装载期定标、常量投影在首请求准备，稳态无显式大规模候选接口复制；该路径没有专家构造区间时记“不适用／已移入声明的常量准备”，不补造一项零耗时测量。</p>'
    overlap=[]
    for m in models:overlap.append([NAMES[m['route']],f(m['overlap']['mean']),f(m['unattributed']['mean']),f(100*m['DINO_ready_before_candidate_branch_fraction'],1)+'%' if m['route']!='IL_BASE' else '不适用'])
    body+=table(['路线','实际区间重叠均值ms','未归属均值ms','DINO不晚于候选分支完成的比例'],overlap,left=(0,))
    body+='<p>重叠是去除嵌套视觉区间后，各阶段时长之和减全体区间并集；包含CPU／GPU之间真实并行，不能把它解读为“保证节省同样多的串行时延”。本次未添加新的串行运行作为因果对照。未归属包含事件间隙、Python调度等，保持单列。</p>'
    io_rows=[]
    for m in models:io_rows.append([NAMES[m['route']],f(m['storage_read']['P50']),f(m['consumer_input_wait']['P95']),f(m['prefetch_lead']['P50']),f(m['read_start_to_output_with_prefetch_lead']['P50']),f(m['consumer_wait_to_host_output']['P50'])])
    body+=details('磁盘、输入预取与两个额外边界',table(['路线','JPEG读取P50 ms','消费等待P95 ms','预取提前量P50 ms','读取开始→输出P50 ms','消费者开始等待→输出P50 ms'],io_rows,left=(0,))+
        '<p>原JPEG文件每次真实读取，OS页缓存未清除，未用特征缓存替代原图。文件读取可提前到上一请求计算期间：“读取开始→输出”包含预取领先／排队时间，不是串行冷磁盘端到端时延。消费者等待边界包含Python调度；主表保持历史JPEG字节已可用的边界。不能把这些列混成一个延时。</p>')
    parts.append(section('critical','4．关键路径与并行重叠',body))
    startup=[]
    for m in models:
        v=m['initialization'];startup.append([NAMES[m['route']],v['rank'],f(v['load_and_private_setup_wall_seconds']),f(v['first_request']['end_to_end_ms'],2),f(v['following_request']['end_to_end_ms'],2),
            f(v['initial_model_load_peak_allocated_bytes']/2**30,4),f(v['loaded_model_resident_allocated_bytes']/2**30,4),f(m['measured_constant_projection_bytes']/2**20,4),f(m['one_time_constant_projection_FLOPs']/1e12,8)])
    body='<p>正式640次请求均在32次暖机后测量。下表来自独立同型号16卡启动诊断，不混入稳态主表：按卡号模3分配路线，Base取card0、主方法取card1、Base33取card2，保留其余副本。装载包含私有运行环境准备与权重读取，并非冷磁盘保证；首请求还可包含编译和缓存热身，不能把首个与第二个请求的差全部归给常量矩阵。</p>'
    body+=table(['路线','启动卡','装载与准备s','首请求ms','随后请求ms','装载峰值GiB','装载后驻留GiB','常量投影MiB','一次常量TFLOP'],startup,left=(0,))
    body+='<p>K32的16份33×384固定投影矩阵，共811,008 bytes；按实际线性映射计155,713,536 FLOPs，仅首次准备一次，不对每个请求重复收费。物理固定偏置的CPU构造计入装载墙钟，不称其计算免费。A和G的本场景K/V缓存则每场景重新计算，其开销已经包含在稳态图。</p>'
    more=[]
    for m in models:
        for source in m['all_initialization_sources']:
            v=read(source['path']);more.append([NAMES[m['route']],v['rank'],f(v['load_and_private_setup_wall_seconds']),f(v['first_request']['end_to_end_ms'],2),f(v['following_request']['end_to_end_ms'],2)])
    body+=details('全部16卡的独立启动诊断',table(['路线','卡','装载s','首请求ms','随后请求ms'],more,left=(0,)))
    param=[]
    for m in models:
        p=m['parameter_counts'];param.append([NAMES[m['route']],f(p['backbone_checkpoint']/1e6,3),f(p['backbone_resident']/1e6,3),f(p['original_action_head']/1e6,3),f(p['auxiliary']/1e6,3),f(p['scoring_visual']/1e6,3),f(p['scoring_parts']/1e6,3)])
    body+=details('实际加载参数量／M',table(['路线','原骨干checkpoint','实际骨干驻留','原动作头','辅助A','评分视觉','评分模块'],param,left=(0,))+'<p>checkpoint与实际驻留参数按Runtime原统计口径分别报告，不能把两列相加。Base与Base33没有为接口统一而常驻无用A；Base也不驻留DINO或F。本阶段不训练，新增参数更新次数为0；这不代表复用模型的历史训练成本为0。</p>')
    parts.append(section('startup','5．初始化、缓存和驻留模型',body))
    body=table(['核查对象','接受依据'],[
        ['每条路线的128例原图×五噪声×16副本','全部选择与冻结参考相同；原图/状态/权重SHA固定'],
        ['Base33所有候选','128×5×33×16实际轨迹对原完整feedback核对，不只检查选中轨迹'],
        ['计数探针','逐例比较未挂探针编译输出、总图探针和分解探针；矩阵分解残差0'],
        ['真实评分',f'正式计时回放最大ePDMS差 {qa["maximum_true_ePDMS_error"]:.9f}；计数探针最大差 {fp["maximum_true_ePDMS_error"]:.9f}'],
        ['离散分项','NC／DAC等原验收约束保持；真实评分容差0.001分'],
        ['测量独占与填充','公共任务exclusive＋私有禁填充等待；核查所有idlefill真实claim，无同节点时间重叠'],
    ],left=(0,1))
    body+=f'<p>Base33全候选最大坐标误差 {qa["maximum_Base33_all_candidate_error"]:.9f}；原轨迹门为2×10⁻⁴。官方v2核查对实际不同的轨迹运行同一官方评分函数，相同字节重复只做身份去重；共{qa["unique_trajectory_checks"]}组独立轨迹回放。评价固定原环境／相邻帧上下文，用来确认工程等价，不冒充新的全TEST策略ePDMS。</p>'
    body+=details('保留的工程失败与改动范围','<p>最初单卡运行缺少既有b11私有导入路径，模型运行前失败；仅修正本任务私有sys.path。计数初版遇到Inductor FakeTensor冲突；保留旧代码／日志，另立仅计数关闭编译的新版本。候选捕获后续版本补齐全33候选、评分和噪声证据，计数与上一版相同。没有安装公共依赖、改全局调度、改权重或候选数学；提交代码保持冻结，修订均用新版本和任务ID。</p>')
    parts.append(section('correctness','6．先验收输出，再接受性能',body))
    alloc=[]
    for v in cost['tasks']:alloc.append([v['task'],v['status'],v['node'].replace('-master-0',''),f(v['wall_seconds']/60,2),f(v['GPU_hours'],4),f(v['reserved_CPU_hours'],4)])
    totals=cost['totals'];body=f'<p>本阶段已完成DLC任务的去重执行账：<b>{f(totals["GPU_hours"],4)} GPU-h</b>、CPU预留核时{f(totals["reserved_CPU_hours"],4)}。包含本阶段GPU门、计时、计数及启动诊断；CPU评分／审核单列。多个任务可并行，墙钟之和不是从开始到交付的经过时间。</p>'
    body+='<p>不含第21批第一阶段训练／构建成本，不把填充算作模型推理或科研吞吐；不把CPU预留核时写成实际CPU忙时。DSW工程检查未完整计量，不伪称零成本。当前统计／报告这个纯CPU任务的最终回执产生前，其自身预留时间未计入上述完成账；GPU测量账已闭合。</p>'
    body+=details('全部完成任务成本与来源',table(['任务','状态','节点','墙钟min','GPU-h','CPU预留核时'],alloc,left=(0,2)))
    proofs=[ROOT/'manifests/PROTOCOL.json',ROOT/'manifests/QUALITY_REFERENCES_V1.json',ROOT/'analysis/SUMMARY_V2.json',ROOT/'acceptance/TIMINGS_TRUE_EPDMS_V1.json',ROOT/'acceptance/PROFILES_FULL_128_V1.json',ROOT/'analysis/POOL_COST_AND_NO_FILL_V2.json',ROOT/'startup/formal/COMPLETE.json',ROOT/'engineering/HISTORICAL_RUNTIME_ARCHIVE_REPLAY_V1.json']
    body+=details('复核入口与复现步骤','<p>先看冻结协议和三套权重SHA；DSW原图／计数／启动门通过后，公共池完成真实16卡门、计时和计数；分别运行真实v2接受脚本，再生成统计与本报告。每个请求原图重算，科学检查与计时分开。</p>'+''.join('<p>'+code(p.relative_to(W))+'</p>' for p in proofs)+
        '<p>128场景逐例数组和16卡全部原始计时、计数形状／dtype、缓存命中、逐次输出与噪声保存在独立stage2目录。CSV用于复核，不提供页面下载按钮；图以PNG嵌入，SVG原件也保留。本报告不覆盖第一阶段HTML。</p>')
    parts.append(section('evidence','7．成本与复核入口',body))
    css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f3f6f9;color:#1a2b3d;font:15px/1.75 system-ui,"Microsoft YaHei",sans-serif}nav{position:fixed;left:0;top:0;bottom:0;width:225px;padding:30px 22px;background:#16344b;color:#eff6fb}nav strong{font-size:20px;display:block;margin:0 0 20px}nav a{display:block;color:#d7e8f4;text-decoration:none;padding:9px 0;border-bottom:1px solid #ffffff16}main{margin-left:225px;max-width:1550px;padding:32px 38px 65px}header,section{background:#fff;border-radius:8px;padding:26px 30px;margin-bottom:22px}header{border-top:5px solid #268d89}h1{font-size:29px;line-height:1.4;margin:8px 0 14px}h2{font-size:21px;margin:0 0 17px}.eyebrow,.muted{color:#557184;font-size:13px}.notice{padding:12px 17px;background:#edf6f6;border-left:4px solid #268d89}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px;margin:16px 0}th,td{border-bottom:1px solid #dfE7ed;padding:10px 9px;text-align:center;vertical-align:middle}th{background:#eaf1f6;white-space:nowrap}.left{text-align:left}details{background:#f7f9fb;border:1px solid #dce5ec;border-radius:6px;padding:12px 16px;margin:14px 0}summary{cursor:pointer;font-weight:600;color:#2b5572}.figure{width:100%;height:auto;margin:12px 0}code{background:#edf2f6;padding:2px 5px;border-radius:3px;word-break:break-all}p{max-width:1200px}footer{color:#647b8d;font-size:13px}@media(max-width:950px){nav{position:static;width:auto}nav a{display:inline-block;margin-right:15px}main{margin-left:0;padding:14px}header,section{padding:20px}}'''
    links=[('results','结果与成本'),('reproduction','历史复现'),('compute','每请求计算量'),('critical','关键路径'),('startup','初始化与缓存'),('correctness','输出一致性'),('evidence','成本与复核')]
    out='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第21批第二阶段｜原图部署与推理计算量</title><style>'+css+'</style></head><body><nav><strong>推理成本复核</strong>'+''.join(f'<a href="#{a}">{b}</a>' for a,b in links)+'</nav><main><header><div class="eyebrow">第21批 · 第二阶段 · 单前视 · 原图部署</div><h1>同机比较 Base、内部修复与33轨迹选择</h1><p>冻结已有模型，先复现历史性能，再解释实际计算与等待花在哪里。</p><div class="muted">生成 '+esc(summary['time'])+'；128例×5次正式计时／路线／单卡，16卡副本；所有FLOPs剖析均独立于计时。</div></header>'+''.join(parts)+'<footer>独立第二阶段报告。第一阶段报告与结果保持不变；本次没有训练新模型或新增全TEST选模。</footer></main></body></html>'
    destination=ROOT/'analysis/report_v2/inference_cost.html';destination.parent.mkdir(parents=True,exist_ok=False);destination.write_text(out)
    save(ROOT/'analysis/report_v2/COMPLETE.json',dict(status='STAGED_B21_S2_INFERENCE_REPORT_AWAIT_INDEPENDENT_QA',time=stamp(),report=ref(destination),summary=ref(ROOT/'analysis/SUMMARY_V2.json'),first_stage_unchanged=True))
    print('B21_S2_INFERENCE_REPORT_STAGED',destination,flush=True)


if __name__=='__main__':run()
