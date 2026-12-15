"""Evidence-driven draft/final report; missing measurements remain explicitly missing."""
from b21_common_v1 import *
import html


def optional(path):return read(path) if Path(path).exists() else None
def esc(value):return html.escape(str(value))
def num(value,digits=3):return '待测' if value is None else f'{value:,.{digits}f}'
def table(headers,rows,long=()):
    def cells(tag,values):return ''.join(f'<{tag} class="left"'+'>'+esc(v)+f'</{tag}>' if i in long else f'<{tag}>'+esc(v)+f'</{tag}>' for i,v in enumerate(values))
    return '<div class="scroll"><table><thead><tr>'+cells('th',headers)+'</tr></thead><tbody>'+''.join('<tr>'+cells('td',row)+'</tr>' for row in rows)+'</tbody></table></div>'



def training_tables(groups):
    first=[]; second=[]
    for group in groups:
        p=ROOT/group/'costs/TRAINING_METRICS.json'
        reviewed=p.with_name('TRAINING_METRICS_FLOPS_REVIEW_V2.json')
        value=optional(reviewed if reviewed.exists() else p)
        cfg=read(ROOT/'configs'/(group+'.json'));workflow=Path(cfg['workflow_root'])
        for stage,updates,scenes,trainable,total in [('A',4096,32768,33742467,34332676),('F',5364,85813,5800966,6092038)]:
            row=next((r for r in value['rows'] if r['stage']==stage),None) if value else None
            first.append([group[:2],stage,num((row['trainable_parameters'] if row else trainable)/1e6),
                num((row['total_resident_parameters'] if row else total)/1e6),
                num(row['global_optimizer_updates']/1000 if row else None),
                row['completed_epochs'] if row else '计划4', f'{scenes:,}',
                f"{row['valid_scene_exposures']:,}" if row else '待正式计数'])
            second.append([group[:2],stage,num(row['allocated_GPU_hours'] if row else None),
                num(row['training_wall_seconds']/3600 if row else None),
                num(row['training_FLOPs']/1e15 if row else None),
                num(row['peak_GPU_allocated_bytes']/1e9 if row else None),
                num(row['global_valid_scenes_per_second'] if row else None),
                num(row['mean_step_seconds'] if row else None)])
    return table(['组别','阶段','更新参数／M','总驻留参数／M','更新次数／k','轮次','独立场景','有效曝光'],first)+table(
        ['组别','阶段','GPU-h','训练墙钟／h','Training FLOPs／PF','峰值显存／GB','场景／s','秒／更新'],second)+        '<p class="muted">总驻留参数指该缓存训练阶段实际涉及的模块；原驾驶VLM与评分视觉的冻结前缀计算另列。FLOPs含冻结神经位置编码的必要setup；注册公式与标量估计在附录中分开。未齐全的正式回执写待测。</p>'


def cost_tables():
    final=optional(ROOT/'costs/PER_GROUP_TOTALS.json')
    if final:return complete_cost_tables(final)
    path=ROOT/'costs/LATEST_DRAFT_V1.json'
    current=optional(path)
    if not current:return '<p>逐阶段成本正在整理；完整方法总成本尚未形成。</p>'
    value=read(current['source']['path']);rows=[]
    for group,g in value['groups'].items():
        row=g['partial_cold_single_method']
        rows.append([group[:2],row['completed_tasks'],num(row['allocated_GPU_hours']),
            num(row['CPU_reserved_hours']),num(row['summed_measured_task_wall_seconds']/3600)])
    warning='<div class="banner">以下仅是截至快照时已完成阶段的计量，训练与验证仍在执行，不能当作一套最终方法的全部成本。墙钟和CPU预留核时不等于实际串行时长或CPU实耗。</div>'
    limits='<details><summary>当前成本证据中明确保留的未知与下界</summary><ul>'+''.join('<li>'+esc(x)+'</li>' for x in value['accounting_limits'])+'</ul></details>'
    return warning+table(['组别','已完成构建任务','已完成GPU-h','CPU预留核时','阶段墙钟之和／h'],rows)+limits


def paired_results():
    value=optional(ROOT/'analysis/PAIRED_COMPARISON_V1.json')
    if not value:return ''
    rows=[]
    for label,row in value['populations'].items():
        ci=row.get('session_paired_95pct')
        rows.append([label,num(row['G1'],4),num(row['G2'],4),num(row['G2_minus_G1'],4),
            ('['+num(ci[0],4)+', '+num(ci[1],4)+']') if ci else '未单独估计'])
    return '<h3>省去加强后的实际差异</h3>'+table(['集合','G1 ePDMS','G2 ePDMS','G2−G1','会话配对95%区间'],rows)+        '<p>TEST区间按采集会话重采样5,000次，每个场景先对五个噪声求平均。两组各只有一个训练种子，区间表示测试会话抽样波动，不能用来声称训练稳定性或无差异等价。</p>'


def complete_cost_tables(value):
    rows=[]; incremental=[]; prefixes=[]
    for group,g in value['groups'].items():
        row=g['cold_single_method']; inc=g['existing_shared_assets_incremental']; ev=g['final_evaluation_separate']
        rows.append([group[:2],num(row['allocated_GPU_hours']),
            num(row['registered_matrix_attention_FLOPs']/1e15),num(row['estimated_scalar_FLOPs']/1e15),
            num(g['measured_construction_CPU_seconds_lower_bound']/3600),num(row['CPU_reserved_hours']),
            num(row['actual_replay_schedule_elapsed_seconds']/3600),num(g['measured_selected_cache_bytes']/1e9)])
        incremental.append([group[:2],num(inc['allocated_GPU_hours']),num(ev['allocated_GPU_hours']),
            num(ev['CPU_reserved_hours'])])
        m=read(g['training_metrics']['path'])
        for r in m['rows']:
            selected=r['selected_weight_training_prefix']
            prefixes.append([group[:2],r['stage'],selected['epochs'],selected['updates'],
                num(selected['training_loop_wall_seconds']/3600),r['completed_epochs'],r['global_optimizer_updates']])
    out=cost_figure(value)+table(['组别','构建GPU-h','矩阵/注意力PF','标量估算PF','已记录CPU实耗下界／h','CPU预留核时','共享调度重建历时／h','所列缓存GB'],rows)
    out+='<p><b>成本边界：</b>假定官方IL和公开DrivoR预训练已可用；其从零预训练成本和官方通用仿真缓存原始成本不计为零，也不在本方法增量训练主表中。GPU-h为必要构建任务的实际分配时段之和，包含完整选模课程；与矩阵运算量分别统计，不按利用率折扣。</p>'
    out+='<p><b>时间与CPU限制：</b>本次是共享资源下的复建和计量，初步失败名单经身份核验后曾提前用于配对；不是重新独立测量了一条完全从零、串行连续的冷启动墙钟。阶段耗时不可简单相加当作部署时延。GT评分子进程和部分解释器初始化未完整记录CPU实耗，故只报告已记录下界；CPU预留核时单列，不能代替CPU实耗。</p>'
    out+=table(['组别','共同前置已有时新增GPU-h','最终TRAIN/TEST确认GPU-h','终评CPU预留核时'],incremental)
    out+='<p>增量列假定共同原图前缀、Base反馈和初始配对可用，G1的加强仍需计入。最终TRAIN回测、TEST原图与所选原G回测单列；TUNE选模属于构建主成本。缓存列只计清单内原图特征、scene/ego副本、合并标签/教师/delta及A摘要文件，原始逐例轨迹归档、检查点与外部资产另列。</p>'
    out+='<details><summary>选中权重前缀与完成选模的全部训练课程</summary>'+table(['组别','阶段','权重训练轮次','权重更新次数','前缀训练循环h','实际课程轮次','实际课程更新'],prefixes)+'<p>F即便选E0，也不能删去实际完成的4轮训练和完整TUNE的成本。局部检查点写盘开销不按轮次任意摊销。</p></details>'
    actual=value['actual_deduplicated_DLC_ledger']
    out+='<details><summary>本批去重DLC执行账（含工程与失败尝试）</summary>'+table(['完整回执GPU-h','CPU预留核时'],[[num(actual['allocated_GPU_hours']),num(actual['CPU_reserved_hours'])]])+'<p>共同前置和初始配对只计一次。该账是两组实验的DLC完成回执之和，不能代替单个方法成本；DSW短工程检查另列，统计任务本身尚在运行时不伪造其终值，填充完全排除。旧Base停滞、计数工程失败和顺序恢复保留原始记录，不藏入正常方法成本。</p></details>'
    flops=read(ROOT/'flops/PER_STAGE_FLOPS.json')
    out+='<details><summary>各神经阶段的算术量与实际执行次数</summary>'+table(['归属','阶段','已执行倍率/次数','矩阵/注意力PF','标量估算PF'],[[r['group'][:2] if r['group']!='SHARED' else '共同',r['stage'],str(r.get('actual_multiplier','实际课程')),num(r['registered_matrix_attention_FLOPs']/1e15,5),num(r['estimated_scalar_FLOPs']/1e15,5)]for r in flops['rows']],long=(1,))+'<p>共同P0/初始配对在单套冷构建中各计一次，实际两组去重账只计一次。TUNE仅执行各权重选中的原G分支并跨epoch去重；未生成完整TEST或TUNE候选Oracle。CPU阶段的浮点/控制工作量不混入此神经矩阵表。</p></details>'
    out+='<details><summary>FLOPs覆盖与明确没有冒充精确值的部分</summary><p>一次乘加按2FLOPs。注册矩阵/注意力公式与标量估算分列；额外检查了推理composite Linear/SDPA，以及融合注意力内部scale/softmax及反向重算。GT通过冻结动作头反向到偏置的实际计算独立计数，不使用“前向×3”。A/F训练按实际16卡、实际更新和padding执行量核算。</p><p>这不是硬件FLOPs实测；融合bias/mask等微小标量项不称精确指令清单。随机数、通信、CPU几何/地图/碰撞、SVD/聚类和I/O不硬折成同义GPU FLOPs。CPU与阶段墙钟、调用数量另有台账。图像插值辅助上界与主要神经矩阵量分列。</p></details>'
    return out


def cost_figure(value):
    import os,json,base64
    import numpy as np
    os.environ['MPLCONFIGDIR']=str(ROOT/'runtime/report_v3/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.hashsalt':'b21-cost-figure-v1'})
    folder=ROOT/'analysis/report_v3';folder.mkdir(parents=True,exist_ok=True)
    png=folder/'cost_breakdown.png';svg=folder/'cost_breakdown.svg';proof=folder/'COST_FIGURE_V1.json'
    def phase(name):
        if name.startswith('P0_'):return 'Input / Base'
        if name.startswith('P1_initial') or name=='P1_merge_initial':return 'Initial GT pairs'
        if name.startswith('P1_warm'):return 'Warm refinement'
        if name.startswith('P3_'):return 'Candidate feedback'
        if name.startswith('P4_'):return 'A training'
        if name.startswith('P5_'):return 'A summaries'
        if name=='P6_F_full_training':return 'F training'
        if name.startswith('P6_'):return 'Full TUNE selection'
        return 'CPU construction'
    stages=['Input / Base','Initial GT pairs','Warm refinement','Candidate feedback','A training','A summaries','F training','Full TUNE selection']
    source=ROOT/'costs/PER_GROUP_TOTALS.json'
    ledger=[json.loads(line)for line in (ROOT/'costs/STAGE_LEDGER.jsonl').read_text().splitlines()]
    rows=[];labels=[]
    for group,g in value['groups'].items():
        for label,key in [('full build','cold_single_method'),('shared assets available','existing_shared_assets_incremental')]:
            ids=set(g[key]['task_ids']);totals={k:0. for k in stages}
            for row in ledger:
                if row['task'] in ids and phase(row['stage']) in totals:totals[phase(row['stage'])]+=row['allocated_GPU_hours']
            rows.append(totals);labels.append(group[:2]+' '+label)
    if not png.exists():
        fig,ax=plt.subplots(figsize=(10.5,4.8),layout='constrained');left=np.zeros(4)
        colors=['#466b91','#829a65','#d6a559','#8b729f','#438c89','#83bcb7','#bc795c','#a7b3c0']
        for stage,color in zip(stages,colors):
            vals=np.array([row[stage]for row in rows]);ax.barh(np.arange(4),vals,left=left,label=stage,color=color,height=.62);left+=vals
        for j,total in enumerate(left):ax.text(total+.005*max(left),j,f'{total:.2f}',va='center',fontsize=9)
        ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set_xlabel('Accelerator-hours (actual task allocations)');ax.set_xlim(0,max(left)*1.12)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=4,frameon=False,fontsize=8)
        fig.savefig(png,dpi=180);fig.savefig(svg);plt.close(fig)
        save(proof,dict(status='PASS_FIGURE_FROM_ACTUAL_DECLARED_COST_LEDGER',source=ref(source),rows=rows,labels=labels,PNG=ref(png),SVG=ref(svg)))
    else:assert read(proof)['source']==ref(source)
    encoded=base64.b64encode(png.read_bytes()).decode()
    return '<figure style="margin:14px 0"><img style="max-width:100%;height:auto" alt="完整构建与已有共同资产下的增量卡时" src="data:image/png;base64,'+encoded+'"><figcaption class="muted">完整构建与已有共同资产时的增量GPU卡时。颜色表示阶段；构库等纯CPU计算不占GPU-h，不能由图中零宽度理解为没有成本。公开预训练成本在此边界之外。</figcaption></figure>'

def main():
    groups=['G1_FULL_REFERENCE','G2_INITIAL_ONLY'];measurements={};metrics=[];performance=[];progress=[]
    for group in groups:
        cfg=read(ROOT/'configs'/(group+'.json'));workflow=Path(cfg['workflow_root']);measurements[group]={}
        bank=optional(ROOT/group/'library/v1/COMPLETE.json')
        for stage,path,updates,scenes,parameters in [
            ('A：三步行为映射',workflow/'runs'/cfg['name']/'formal/B21_COST_AND_COURSE_ACCEPTANCE.json',4096,32768,33742467),
            ('F：六分项选择器',workflow/'scorers'/cfg['name']/'formal/B21_COST_AND_COURSE_ACCEPTANCE.json',5364,85813,5800966)]:
            value=optional(path);measurements[group][stage]=value
            metrics.append([group[:2],stage,num(value.get('allocated_GPU_hours') if value else None),
                num(value.get('wall_seconds',0)/3600 if value else None),
                num(value.get('updated_parameters',parameters)/1e6 if value else parameters/1e6),
                num(value.get('global_optimizer_updates',0)/1000 if value else None),
                value.get('completed_epochs','待测') if value else '计划4',f'{scenes:,}',
                num(value.get('peak_GPU_allocated_bytes',value.get('peak_GPU_bytes'))/1e9 if value else None),
                num(value.get('global_valid_scenes_per_second') if value else None),
                num(value.get('mean_step_seconds') if value else None)])
        freeze=optional(workflow/'F_FROZEN_SELECTION.json');measurements[group]['freeze']=freeze
        for pop,count in [('TRAIN',85813),('TUNE',17475),('TEST',12146)]:
            summary=None
            if freeze:summary=optional(workflow/f'evaluation/formal/epoch{freeze["epoch"]}/{pop}/COMPLETE.json')
            performance.append([group[:2],pop,f'{count:,}',str(freeze['epoch']) if freeze else '待完整TUNE选模',
                num(summary['ePDMS'],4) if summary else '待完整评价',num(summary['delta'],4) if summary else '待完整评价'])
        progress.append([group[:2],f'{bank["pairs"]:,}对，D48／K32／λ1' if bank else '待构库',
            '库已独立拟合' if bank else '进行中','E0—E4完整TUNE后选模，固定E4行为模型',
            '已冻结' if freeze else '训练／反馈依赖执行中'])
    metric_tables=training_tables(groups)
    ledger_tables=cost_tables()
    comparison=paired_results()
    base=optional(ROOT/'shared_prefix/Base_scoring_aggregate_v1/COMPLETE.json')
    raw=optional(ROOT/'shared_prefix/raw_v2/COMPLETE.json');shape=optional(ROOT/'engineering/P0_IMAGE_GEOMETRY_FULL_V1.json')
    final=(ROOT/'acceptance/READY_FOR_FINAL_REPORT_V1.json').exists()
    snap=dict(status='FINAL_EVIDENCE_REPORT' if final else 'IN_PROGRESS_EVIDENCE_DRAFT',time=stamp(),groups=measurements,
        Base_aggregate=base,raw_prefix=raw,image_geometry=shape,engineering_not_ordinary_results=True,
        final_costs=ref(ROOT/'costs/PER_GROUP_TOTALS.json') if (ROOT/'costs/PER_GROUP_TOTALS.json').exists() else None,
        paired_comparison=ref(ROOT/'analysis/PAIRED_COMPARISON_V1.json') if (ROOT/'analysis/PAIRED_COMPARISON_V1.json').exists() else None)
    folder=ROOT/'analysis/report_v3';folder.mkdir(parents=True,exist_ok=True)
    save(folder/'LATEST_INPUTS.json',snap,replace=True)
    style='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f5f7fa;color:#1b2938;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif}nav{position:fixed;left:0;top:0;bottom:0;width:225px;background:#142b42;color:#c6d4df;padding:34px 21px}nav strong{display:block;color:white;margin-bottom:22px;font-size:19px}nav a{display:block;color:#d4e3ef;text-decoration:none;padding:9px 0;border-bottom:1px solid #ffffff12}main{max-width:1480px;margin-left:225px;padding:36px 44px 70px}header{padding:27px 32px;background:white;border-top:5px solid #2577a9;border-radius:8px}h1{font-size:29px;line-height:1.4;margin:8px 0 14px}h2{font-size:22px;margin:8px 0 18px}h3{font-size:17px}.eyebrow{color:#52748f;letter-spacing:.1em}.banner{border-left:4px solid #d69b38;background:#fff8e9;padding:13px 18px;margin-top:18px}section{background:white;padding:26px 30px;margin-top:22px;border-radius:8px;scroll-margin-top:20px}p{max-width:1130px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin:15px 0}th,td{padding:11px 10px;border-bottom:1px solid #e3e9ee;text-align:center;vertical-align:middle}th{background:#eaf1f6;color:#254b69;white-space:nowrap}.left{text-align:left}td:first-child{font-weight:600}details{background:#f7f9fb;border:1px solid #dce6ee;border-radius:6px;padding:12px 16px;margin:14px 0}summary{cursor:pointer;font-weight:650;color:#345671}.muted{color:#617487;font-size:13px}.flow{display:grid;grid-template-columns:repeat(5,1fr);gap:9px;margin:20px 0}.flow div{padding:15px;background:#edf4f9;border-top:3px solid #5b8daf;border-radius:5px}.flow b{display:block;color:#28577b;margin-bottom:7px}code{background:#edf1f5;padding:2px 5px;border-radius:3px;word-break:break-all}footer{color:#6b7b89;font-size:12px;padding:22px 0}@media(max-width:1000px){nav{position:static;width:auto}main{margin:0;padding:20px}.flow{grid-template-columns:1fr 1fr}section{padding:19px}}'''
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第21批｜最小修复工作流成本</title><style>{style}</style>
<nav><strong>最小修复工作流<br>效果与构建成本</strong><a href="#question">研究问题与两组设计</a><a href="#method">固定的方法链路</a><a href="#results">完整评价与进度</a><a href="#training">训练开销：11项口径</a><a href="#ledger">三套成本账</a><a href="#correctness">计算正确性与修复</a><a href="#limits">边界与复核入口</a></nav><main>
<header><div class="eyebrow">BATCH 21 · IL / NAVSIM V2 · SINGLE FRONT</div><h1>更少的配对优化，能否保留修复收益？</h1><p>比较同一套 D48／K32／λ1 工作流：保留初始优化与加强优化的完整参照，和只做初始优化的简化方案。两组各自构库、取得真实候选反馈，再从声明初始化重新训练行为模型与选择器。</p>
<div class="banner">{'正式验收版。核心数字以独立验收文件为准。' if final else '计算进行中的证据草稿：构库与工程一致性已有结果，普通模型成绩和正式训练开销尚未齐全。“待测”不代表零成本，单卡工程成绩不当作普通模型结果。'}</div><p class="muted">更新时间：{esc(stamp())}（UTC）。实际设备为 PPU-ZW810E；GPU-h沿用加速卡设备时间的常见表头，不将其冒称为某种 NVIDIA GPU 的实测。</p></header>
<section id="question"><h2>1．控制后续链路，只改变优化配对的预算</h2><p>初始三档优化已在3,926个训练侧失败场景中找到2,369个合格端点。对剩余1,557例继续加强，新增17个合格配对，完整参照共2,386对。本批要测量这部分额外投入是否值得，不能仅凭配对数量差很小就预判普通选择效果。</p>
{table(['组别','配对优化','合格配对','后续流程'],[['G1 完整参照','三档24步初始优化＋未合格场景三档40步A64_WARM','2,386','独立构库、独立候选反馈、原生A/F重训'],['G2 仅初始','仅三档24步初始优化；不读取加强端点','2,369','与G1相同预算及选模规则']],long=(1,3))}
<p>两组都只使用真实TRAIN；不加入CEM、合成数据、MLP或OT算子搜索。训练种子固定20261027，每组一个训练种子。配对成功需同时满足实际S0条件ePDMS＞90、相对固定Base邻居的总体边际收益＞0。</p></section>
<section id="method"><h2>2．同一工作流，分开复建</h2><div class="flow"><div><b>① 原始输入</b>当前前视图像、导航及车辆状态；共享冻结骨干计算一次。</div><div><b>② 干净配对</b>同场景Base与GT辅助优化端点；只在TRAIN寻找修复规律。</div><div><b>③ 32个专家</b>384维方向分组→D48投影→固定中心方向；另保留Base零干预。</div><div><b>④ A与F</b>原生三步行为模型固定E4；原生Nav1评分模块用真实反馈训练四轮。</div><div><b>⑤ 真实评价</b>完整TUNE比较E0—E4；冻结后评价TRAIN／TEST，重算实际混合策略EC。</div></div>
<details><summary>固定预算、监督与噪声协议</summary><p>初始优化三档cap为0.005／0.02／0.1，每档24次更新；G1追加A64_WARM，每档40次更新，仅处理初始未合格样本。方向聚类使用20次初始化、至多300次迭代；D48沿用核心的配对差分RMS归一化、非中心化SVD；GT优化的相对幅度限制另按完整有效Token的尺度定义。原生α＝2、限幅＝2D0，整体力度λ＝1。</p><p>A只在32,768个TRAIN场景上训练4轮，全局batch32，共4,096次更新；原生动作头初始化并增加零初始化噪声适配，更新约33.742M参数。F只用85,813个TRAIN场景的33候选×5噪声真实反馈，六分项BCE与分差加权排序联合训练，全局batch64、4轮、5,364次更新，更新约5.801M参数。F冻结视觉、轨迹位置编码和自车编码，只更新注意力与分项头。F使用Nav1初始化、公开v2排序系数；这与“官方Nav2权重的实际轨迹评分参照”是不同配置。</p><p>A读取固定S0条件，F为场景选择一个专家，沿用到S0—S4；不逐噪声事后挑选。完整TUNE中每个F权重都实际执行所选原G五步分支，对重复的场景／专家组合去重。辅助三步输出不能直接复用为原G的去噪前缀。</p></details></section>
<section id="results"><h2>3．只汇报完整评价，工程门不混入成绩</h2>{table(['组别','构库','资产状态','选模规则','当前阶段'],progress,long=(2,3,4))}
{table(['组别','集合','场景数','F轮次','普通ePDMS','相对IL Base'],performance)}{comparison}
<p class="muted">官方IL Base：TRAIN 91.1201、TUNE 90.6857、TEST 86.3003。历史冻结主模型TEST最高观察为91.0365，曾参与TEST比较；本批始终报告自身重新训练和完整评价的成绩，不抄用历史分数；是否接近历史以及G2相对G1的差异，依据本批实测与会话区间判断。</p></section>
<section id="training"><h2>4．实际训练时间与设备时间分别记录</h2>{metric_tables}
<p>参数量来自已通过单卡和16卡检查的实际模块；表内墙钟、卡时、吞吐及显存只接受本组正式训练回执。F尾批53个有效样本填充执行64个位置：有效曝光343,252、实际执行曝光343,296，不能混用。</p>
<details><summary>11项统计维度及FLOPs的适用范围</summary>
{table(['维度','口径'],[['GPU设备时间','实际卡数×任务占用时间；不按利用率折扣'],['训练墙钟','A、F实际经过时间；另列加载、训练循环、检查点与验证'],['Training FLOPs／PFLOPs','短探针的前向、真实反向与优化器计数×实际执行量；MAC＝2；算子公式与标量估计分列'],['峰值显存','每rank allocated／reserved，正文GB＝10^9 bytes；不拿DSW峰值代替正式峰值'],['可训练参数','真正通过梯度更新的参数'],['总参数','当前训练进程实际涉及的模型，离线卸载骨干单列'],['训练步数','全局更新次数，不乘DDP卡数'],['轮次','固定课程4轮；所选F训练前缀与全部选模课程分别列'],['数据量','独立场景、有效曝光、实际执行曝光与候选曝光分列'],['吞吐','有效全局场景／训练循环秒数'],['单步耗时','实际循环墙钟／全局更新次数']],long=(0,1))}
<p>已取得A、F、冻结G的输入梯度、原始视觉/VLM及缓存G5的短探针。注册矩阵／注意力公式与标量估计分别保存；随机数、通信、CPU几何、I/O不冒充同义GPU FLOPs。视觉插值的保守界单列，全TRAIN／TUNE的103,288幅JPEG头已审计，均为1920×1080、9个InternVL裁块；原始接口按2800个位置执行。矩阵公式与辅助插值上界仍分别报告。正式运行只保留低开销计数，不对全课程持续Profiler。</p></details></section>
<section id="ledger"><h2>5．三套账避免把复用收益或探索成本混成方法成本</h2>{ledger_tables}
{table(['账本','回答什么','处理原则'],[['冷启动单套方法','从已有Base与原始真实训练数据，完整构建这一套方法需要多少投入？','包含必要的Base评分、GT优化、构库、TRAIN候选反馈、A/F训练与完整TUNE选模；最终成绩评价另表'],['已有资产后的增量','已有原生特征、配对或标签时，新增这套方法还需做什么？','只记真实新增，明确复用来源和历史成本未知项；不把缺失记录写成零'],['实际去重执行总账','本次两组实验实际一共花了多少？','共享前缀及初始配对只算一次；失败恢复、工程验收和统计核查单列']],long=(0,1,2))}
<p>填充任务不是科研训练，不能算作模型训练FLOPs、有效工作吞吐或方法加速。第21批测量期间，包括纯CPU阶段，同节点禁用填充；GPU利用率恢复由独立账本记录。</p></section>
<section id="correctness"><h2>6．先核对轨迹与评分，再接受计时结果</h2>
{table(['核查','已验收事实'],[['原始输入','原图前视→冻结VLM接口、原生DrivoR前视与状态编码；测试输入在F冻结后单独准备'],['两套配对及库','G1 2,386对与冻结核心逐项内容一致，最终库逐位一致；G2 2,369对独立拟合'],['Base评分','85,813例×5噪声独立评分完成，逐例与接受的原IL状态／权重／评分一致'],['训练计数','DSW和真实16卡：开关低开销计数的更新权重一致，统计额外开销通过≤2%门'],['联合选择','同2,048例、E0—E4、33候选联合评分：单卡与16卡的分数、分项logit和选择逐位相同'],['按需评价','单卡所选原G轨迹及真实评分与原全候选反馈一致；有相邻帧的混合EC与完整候选策略计算一致。真实16卡所选G5轨迹误差为0，状态最大误差2.78×10⁻¹⁶，官方分项与联合EC一致']],long=(0,1))}
<details><summary>失败尝试、修复依据及未抹去的成本</summary><p>Base旧CPU尝试在520例后停滞；核验原任务组身份、零CPU与长时间无新输出后，只停止该任务组。520份有效结果保留，新有界调度通过1,024例检查后继续，原失败不改成完成。G1旧汇总把2,369个初始端点和17个新增端点串接，行顺序不同导致内容哈希检查失败；逐场景数值完全一致，按冻结清单恢复顺序后重新产出，原文件保留。新任务使用新代码与新ID，未领取旧定义经45秒claim观察后封存；在途训练未修改。</p><p>这些工程失败的实际耗时保留在去重执行账，不把它们伪装成正常方法的必要计算，也不将其有效部分免费重复计算。CPU保留时间、实际CPU消耗与GPU卡时分列。</p></details></section>
<section id="limits"><h2>7．结论边界与复核</h2><p>{'两组完整普通评价、模型与成本证据已齐全；效果与成本判断以表格和会话配对区间为准，不将单训练种子外推为训练稳定性。' if final else '目前构库与工程链路已打通；本批尚未形成两组完整普通成绩，因此暂不能断言省去加强搜索不损失效果，或整体构建比后训练更便宜。'}单种子比较不提供训练种子方差；历史测试集已反复参与探索，本批只在TUNE选epoch，不等于新的盲测。</p><details><summary>复核入口</summary><p><code>1113-minimal_repair_workflow_cost_batch21/PLAN.md</code></p><p><code>resources/TRAINING_METRIC_SCHEMA_V1.json</code>：11项定义；<code>resources/preprocessing_recovery_v4/COMPLETE.json</code>：新旧任务映射；<code>resources/FINAL_TRAIN_TEST_FROZEN_EVALUATION_DAG_V1.json</code>：最终完整评价依赖。</p><p>两组库：<code>G1_FULL_REFERENCE/library/v1/COMPLETE.json</code>、<code>G2_INITIAL_ONLY/library/v1/COMPLETE.json</code>；各组训练与评价均位于自身<code>workflow_v1</code>。完整更新输入：<code>analysis/report_v3/LATEST_INPUTS.json</code>。</p></details></section><footer>第21批独立报告。所有“待测”保留到正式回执与科学验收齐全，不用队列COMPLETE替代覆盖和协议核查。</footer></main></html>'''
    out=W/'doc/work-output/1113-minimal_repair_workflow_cost_batch21/minimal_workflow_cost.html';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(body)
    print('B21_REPORT_RENDERED',out,'final' if final else 'explicit in-progress draft',flush=True)


if __name__=='__main__':main()
