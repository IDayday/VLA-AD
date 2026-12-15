"""One integrated frontend section: predeclared worst-of-three, all banks retained."""
from report_v1 import *
A9=B16/'stage2_random_group_free_v1'

def select_worst(data):
    row=min(data['models'],key=lambda m:(next(x['ordinary_ePDMS'] for x in m['rows'] if x['population']=='TEST'),m['construction_seed']))
    assert row['construction_seed']==data['worst_display_construction_seed']
    return row

def stage_joint():
    import numpy as np
    os.environ['MPLCONFIGDIR']=str(ROOT/'runtime/mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths=[ROOT/'analysis/FULL_RESULTS_AND_COSTS_V1.json',A9/'analysis/FULL_RESULTS_AND_COSTS_V1.json']
    data=[read(p) for p in paths];assert all(d['status'].startswith('PASS') for d in data)
    worst=[select_worst(d) for d in data];names=['随机配对差分','不限制人数随机分组']
    quality_files=[folder/'analysis/outcomes'/f'C{m["construction_seed"]}.json' for folder,d in zip([ROOT,A9],data) for m in d['models']]
    assert all(p.exists() for p in quality_files),'run outcomes_v1.py for accepted scopes before staging'
    assert (ROOT/'analysis/FRONTEND_GEOMETRY_DIAGNOSTICS_V2.json').exists()
    base=read(B16/'resources/NEW_BASELINE.json');feedback=read(base['feedback']['path']);main=[]
    for pop in ['TRAIN','TUNE','TEST']:
        d=read(Path(base['scorer']['path']).parent/'evaluation'/pop/'COMPLETE.json')
        o=next(v for v in feedback['rows'] if v['population']==pop)
        main.append(dict(population=pop,ordinary_ePDMS=d['ePDMS'],Oracle_ePDMS=o['Oracle_ePDMS'],Base_ePDMS=d['Base_ePDMS']))
    mt=next(r for r in main if r['population']=='TEST');tests=[next(r for r in m['rows'] if r['population']=='TEST') for m in worst]
    out=ROOT/'analysis/report_v2_joint';out.mkdir(parents=True,exist_ok=False)
    archive=ROOT/'provenance/previous_comprehensive_v2.html';archive.parent.mkdir(parents=True,exist_ok=True);assert not archive.exists();shutil.copy2(TARGET,archive)
    previous=ref(TARGET);assert previous['sha256']==ref(archive)['sha256']
    fig,ax=plt.subplots(figsize=(10.3,4.9),constrained_layout=True);x=np.arange(3);width=.33
    ordinary=[mt['ordinary_ePDMS']]+[v['ordinary_ePDMS'] for v in tests];oracle=[mt['Oracle_ePDMS']]+[v['Oracle_ePDMS'] for v in tests]
    for offset,values,color,label in [(-width/2,ordinary,'#286b87','Ordinary selection'),(width/2,oracle,'#95babd','Oracle')]:
        bars=ax.bar(x+offset,values,width,color=color,label=label);ax.bar_label(bars,labels=[f'{v:.3f}' for v in values],padding=4,fontsize=10)
    ax.set_xticks(x,['GT-paired formal main','Random differences\nWorst of 3 banks','Random grouping, free sizes\nWorst of 3 banks'])
    ax.axhline(mt['Base_ePDMS'],color='#b77c54',ls='--',lw=1,label='IL Base');low=max(0,min(80,int(min(ordinary+oracle)//5)*5-5))
    ax.set_ylim(low,100);ax.set_ylabel('TEST ePDMS');ax.legend(loc='lower right');ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.15)
    png=out/'random_frontend_worst_observations.png';fig.savefig(png,dpi=180);plt.close(fig)
    def metric(rows,pop):return next(v for v in rows if v['population']==pop)
    headline=[]
    for name,rows,seed,ci in [('GT配对正式主方法',main,'原主配置',None)]+[(name+'：3库最差观察',m['rows'],m['construction_seed'],m['TEST_session_paired_CI95']) for name,m in zip(names,worst)]:
        t=metric(rows,'TEST');headline.append([name,seed,num(metric(rows,'TRAIN')['ordinary_ePDMS']),num(metric(rows,'TUNE')['ordinary_ePDMS']),num(t['ordinary_ePDMS']),num(t['Oracle_ePDMS']),num(t['ordinary_ePDMS']-mt['Base_ePDMS']),num(t['ordinary_ePDMS']-mt['ordinary_ePDMS']),('—' if ci is None else '['+num(ci[0])+', '+num(ci[1])+']')])
    content='<section id="random-frontends"><h2>随机差分与随机分组：后续训练能否补回前端结构？</h2><p class="evidence">本范围证据生成：'+stamp()+'</p>'
    content+='<p>两项对照分别移除不同结构：第一项把GT优化得到的每条差分改为随机方向与随机幅度，再重新构库；第二项保留正确GT配对与D48，仅将分组改为各样本独立的随机标签，不限制人数。两项都使用固定中心偏置，重新取得自身反馈并完整训练A3与选择器。</p>'
    content+=table(['方案','构库seed','TRAIN普通','TUNE普通','TEST普通','TEST Oracle','TEST ΔBase','TEST Δ主方法','Δ主方法会话95%区间'],headline)
    content+='<p class="note">按预先声明的展示规则，每项正文选三个固定随机库中<strong>普通TEST最低</strong>的那个；同一个库提供全部集合、Oracle、成本与区间，不逐指标拼接最差值。各库内部仍只按完整TUNE选训练轮次。主方法又是历史最高TEST观察，二者差距是有意选择的极端比较，不能当作随机方法的平均表现、无偏优势或训练seed稳定性。会话重采样区间只针对已选模型的场景变化，不修正极端选库偏差或训练随机性。</p>'
    for name,t in zip(names,tests):
        gap=t['ordinary_ePDMS']-mt['ordinary_ePDMS'];ogap=t['Oracle_ePDMS']-mt['Oracle_ePDMS']
        if gap<0 and ogap<0:text=f'{name}的最差库，普通结果比主方法低{num(-gap)}分，Oracle低{num(-ogap)}分。差距已经出现在候选能力上，不能全部归因于选择器。'
        elif gap<0:text=f'{name}的最差库普通结果低{num(-gap)}分，但Oracle没有同步下降；需要将可修复性与选择兑现分开解释。'
        else:text=f'{name}即使取三库最差普通观察，也没有低于主方法；这项实验不支持预期的性能退化，应按真实结果保留。'
        if t['ordinary_ePDMS']>mt['Base_ePDMS']:
            text+=f'该库仍比IL Base高{num(t["ordinary_ePDMS"]-mt["Base_ePDMS"])}分，因此不能解释成这种随机方案完全没有作用；需要分别看它相对Base的收益，以及GT主方法在此之上的增量。'
        content+='<p>'+text+'</p>'
    content+='<figure><img alt="GT主方法与随机差分、人数不受限随机分组各自三库最差观察的TEST普通及Oracle" src="data:image/png;base64,'+base64.b64encode(png.read_bytes()).decode()+'"><figcaption>两个随机柱组各自来自同一最差普通TEST库；Oracle不是另外挑最低的库。全部三个库的成绩保留在下表。</figcaption></figure>'
    for name,d in zip(names,data):
        rows=[]
        for m in d['models']:
            for v in m['rows']:rows.append([m['construction_seed'],v['population'],v['full_TUNE_selected_epoch'],num(v['ordinary_ePDMS']),num(v['Oracle_ePDMS']),num(v['gain']),('正文展示库' if m['construction_seed']==d['worst_display_construction_seed'] else '保留结果')])
        content+='<details><summary>'+name+'：全部三库、三集合与选轮</summary>'+table(['构库seed','集合','TUNE选轮','普通ePDMS','Oracle','ΔBase','展示'],rows)+'<p>三个构库seed为2026111601／02／03，训练seed统一20261027；构库重复不等于训练重复。三库TEST均值'+num(d['TEST_mean'])+'，范围'+num(d['TEST_min'])+'—'+num(d['TEST_max'])+'。</p></details>'
    content+='<details><summary>随机差分到底替换了什么？</summary><p>保留相同2386个TRAIN来源和相同行Base状态；来源名单本身仍来自主方法GT合格筛选，因此不能称完全没有使用GT资产。每条替代差分独立采样384维高斯单位方向，以及独立Uniform(0,2)长度，仅全局中位RMS定标到主方法D0=0.2133620776740851。没有复制或打乱逐例GT方向、幅度、优化端点及分数，也不重新筛选随机向量的ePDMS。</p><p>随机差分重新拟合RMS归一化、非中心SVD的D48；全384维方向先聚类K32，再投影并拟合相同centroid_D0中心偏置。后续方向归一化会消除大部分逐例长度差异，固定中心又把最终偏置定标到相同物理RMS；随机的是构库输入，不再额外把最终专家改为任意力度。</p></details>'
    content+='<details><summary>不限制人数的随机分组，与旧人数匹配分组有何区别？</summary><p>旧对照先保留主簇人数，再随机分配样本；本项每个样本独立、等概率抽0—31标签，不匹配或修补人数，不读取特征或分数分组。三库人数范围分别58—92、60—96、53—94，近似均衡来自均匀随机抽样，并非强制等大。若有空组，预先规定保留Base等效槽，不额外抽样。</p><p>正确同场景GT配对和正式D48完全保留，各组按同一均值方向、D0、alpha2、cap2D0、λ1生成固定偏置，没有MLP。它只检验这种新分组方案，不能与随机差分或最终全维随机偏置混为一项。</p></details>'
    qr=[]
    for label,folder,m in zip(names,[ROOT,A9],worst):
        quality=read(folder/'analysis/outcomes'/f'C{m["construction_seed"]}.json')
        test=next(v for v in quality['rows'] if v['population']=='TEST')
        for g in test['groups']:qr.append([label+' C'+str(m['construction_seed']),g['group'],g['scenes'],num(g['within_group_delta']),num(g['full_population_contribution']),num(test['Base_selected_fraction']*100,2)+'%'])
    content+='<details><summary>最差库的总分损失来自哪些Base分组？</summary>'+table(['对照／库','原Base分组','场景数','组内ΔBase','对整体TEST的贡献','全TEST选择Base比例'],qr)+'<p>分组固定于原IL Base五噪声均分，区分失败、中间与高分场景。组内变化和对全量均值的贡献分别列出，三组贡献相加等于全TEST净收益，不按训练采样比例加权。v2的EC涉及相邻规划，保留Base轨迹的场景也可能因邻居变化而改变分数，因此不能把每个场景的掉分都单独归因于本帧专家。</p></details>'
    geometry=read(ROOT/'analysis/FRONTEND_GEOMETRY_DIAGNOSTICS_V2.json')
    geometry_names={'GT_DIRECTION_CLUSTERS':'正式GT方向分组','SIZE_MATCHED_RANDOM_GROUP':'原匹配人数随机组','RANDOM_DIFFERENCES':'随机配对差分','INDEPENDENT_UNIFORM_RANDOM_GROUP':'不约束人数随机组'}
    gr=[[geometry_names[v['kind']]+(' C'+str(v['construction_seed']) if v['construction_seed'] is not None else ''),str(v['group_min'])+'—'+str(v['group_max']),num(v['adjusted_rand_vs_main'],4),num(v['same_raw_GT_direction_coherence'],4),num(v['final_expert_cosine_q10_median_q90'][1],4),num(v['D48_overlap_with_formal_main'],4)] for v in geometry['rows']]
    content+='<details><summary>随机化是否真正执行到位？几何核查</summary>'+table(['构造','每组人数','与主分组ARI','真实GT方向组内一致性','最终专家两两余弦中位','与主D48重叠'],gr)+'<p>ARI接近0说明分组与原方向分组没有超出随机水平的对应；余弦接近1说明不同专家的方向更相似。组内一致性是在相同真实GT差分上，按各组单位方向均值长度加权求得。子空间重叠为trace(P主 P当前)/48，同一空间为1。新自由分组与旧人数匹配随机分组都已充分打乱，不能仅凭命名宣称前者更乱或一定更差。</p><p>这只是冻结构库后的只读诊断，不使用行为分数挑选库，也不能代替真实Oracle或普通评价。随机差分的方向也可能彼此不同，因此“方向多样”本身不保证候选质量。</p></details>'
    content+='<details><summary>完整训练、科学验收与单套成本</summary><p>各库独立得到115434场景、33候选×五噪声的原G5真实反馈；行为教师32768，DIRECT3训练4轮、global32、LR1e-5、相同重置课程；评分模块在85813真实TRAIN训练4轮，完整TUNE选轮。所有原图／车辆条件、原IL G、编辑掩码和噪声规则相同，正式比较不继承历史A/F。普通选择只用S0信息固定专家用于五噪声；Oracle和普通都重新组合官方混合政策EC。</p>'
    cr=[]
    for name,d in zip(names,data):
        for m in d['models']:cr.append([name+' C'+str(m['construction_seed']),num(m['full_rebuild_allocated_GPU_hours'],2),num(m['A3_and_F_full_training_tasks_GPU_hours'],2),num(sum(v['allocated_prefix_GPU_hours'] for v in m['source_selected_training_prefix']),2),num(m['peak_allocated_GiB'],2)])
    content+=table(['方案／构库seed','完整重建分配卡时','A3＋F全课程任务卡时','选中权重训练前缀卡时','正式峰值GiB'],cr)
    content+='<p>分配卡时不是利用率或账单；任务成本含初始化与内联验证，不冒充纯更新时间。训练前缀截止A3末轮及F选中轮训练完成，含此前验证；若F选中E0，单列初始化／初始验证前缀，不假造更新。峰值取正式训练rank；DSW小批量、16卡工程门和完整正式训练严格分开。首次随机差分构库CPU秒数未采集，随机分组则有独立CPU成本记录。DSW冒烟与复用资产原始成本不混入队列卡时，非科研填充完全另账。</p><p>这两项不能进一步单独归因GT优化、ePDMS筛选、SVD或聚类各自的因果份额，也不能根据最差库声称随机方法必然失败。随机分布与训练预算均在看到结果前固定，未为获得更差结果重抽或削弱训练。</p></details></section>'
    original=archive.read_text();match=re.search(r'<section\b[^>]*\bid=[\"\x27]space[\"\x27][^>]*>',original);assert match
    staged=original[:match.start()]+content+original[match.start():];nav=staged.index('href="#space"');a=staged.rfind('<a',0,nav);assert a>=0
    link='<a href="#random-frontends">随机前端对照</a>';staged=staged[:a]+link+staged[a:]
    section=out/'new_section.html';section.write_text(content);path=out/'ablation_comprehensive.html';path.write_text(staged)
    assert staged.replace(content,'',1).replace(link,'',1)==original
    write(ROOT/'acceptance/REPORT_STAGED_V2.json',dict(status='STAGED_TWO_RANDOM_FRONTEND_CONTROLS_WORST_DISPLAY',time=stamp(),report=ref(path),figure=ref(png),
        analyses=[ref(p) for p in paths],outcome_analyses=[ref(p) for p in quality_files],geometry_diagnostics=ref(ROOT/'analysis/FRONTEND_GEOMETRY_DIAGNOSTICS_V2.json'),previous_formal_report=previous,previous_bytes=ref(archive),new_section=ref(section),new_nav_link=link,
        worst_seeds=[m['construction_seed'] for m in worst],unmodified_prior_content_byte_exact_after_removing_insertions=True))
    print('B16_RANDOM_FRONTENDS_REPORT_STAGED',path,flush=True)

def promote_joint():
    d=read(ROOT/'acceptance/REPORT_STAGED_V2.json');assert ref(TARGET)==d['previous_formal_report']
    report=Path(d['report']['path']);assert ref(report)==d['report'];content=Path(d['new_section']['path']).read_text();old=Path(d['previous_bytes']['path']).read_text();text=report.read_text()
    assert text.replace(content,'',1).replace(d['new_nav_link'],'',1)==old
    a=Document();b=Document();a.feed(old);b.feed(text);assert len(b.ids)==len(set(b.ids)) and set(b.anchors)<=set(b.ids)
    assert all(x in b.images for x in a.images) and len(b.images)==len(a.images)+1
    assert ref(d['geometry_diagnostics']['path'])==d['geometry_diagnostics']
    assert all(ref(v['path'])==v for v in d['outcome_analyses'])
    view=read(ROOT/'acceptance/VISUAL_REVIEW_V2.json');assert view['actual_figure_viewed'] and view['figure']==d['figure']
    for folder,refdata in zip([ROOT,A9],d['analyses']):
        assert ref(refdata['path'])==refdata;result=read(refdata['path']);worst=select_worst(result)
        assert str(worst['construction_seed']) in content
        for m in result['models']:
            for row in m['rows']:assert num(row['ordinary_ePDMS']) in content and num(row['Oracle_ePDMS']) in content
        graph=read(folder/'resources/TASK_GRAPH_V1.json');pool=Path('/mnt/workspace/compute-pool/pools/main')
        assert all(read(pool/'results'/(x+'.json'))['status']=='COMPLETE' for x in graph['tasks'])
        assert read(folder/'acceptance/FULL_WORKFLOW_COMPLETE_V1.json')['status'].startswith('PASS')
    temp=TARGET.with_name(TARGET.name+'.random_frontends.tmp');shutil.copy2(report,temp);os.replace(temp,TARGET)
    value=dict(status='PASS_BATCH16_TWO_RANDOM_FRONTEND_CONTROLS_AND_INTEGRATED_REPORT',time=stamp(),report=ref(TARGET),
        scientific_acceptances=[ref(p/'acceptance/FULL_WORKFLOW_COMPLETE_V1.json') for p in [ROOT,A9]],analyses=d['analyses'],
        previous_report_bytes=d['previous_bytes'],previous_delivery=ref(B16/'resources/BATCH16_FINAL_DELIVERY_V3.json'),staged_report=ref(ROOT/'acceptance/REPORT_STAGED_V2.json'),visual_review=ref(ROOT/'acceptance/VISUAL_REVIEW_V2.json'),geometry_diagnostics=d['geometry_diagnostics'],outcome_analyses=d['outcome_analyses'],
        displayed_worst_construction_seeds=d['worst_seeds'],worst_display_is_TEST_selected_extreme=True,all_six_banks_preserved=True,
        prior_content_and_figures_unchanged=True)
    write(ROOT/'acceptance/FINAL_DELIVERY_V2.json',value);write(A9/'acceptance/FINAL_DELIVERY_V1.json',value);write(B16/'resources/BATCH16_FINAL_DELIVERY_V4.json',value)
    print('B16_RANDOM_FRONTENDS_FINAL_DELIVERY_PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['stage','promote']);a=p.parse_args();stage_joint() if a.mode=='stage' else promote_joint()
