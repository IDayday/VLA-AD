"""Integrate the random-difference control into the existing research narrative.

Stage first, inspect the actual new plot, then promote with source-SHA and
independent full-result checks. Existing figures and sections remain intact.
"""
from pathlib import Path
import os,sys,json,hashlib,datetime,base64,shutil,re,argparse,html
from html.parser import HTMLParser
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent;W=B16.parent
TARGET=W/'doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html'
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(Path(p).resolve()),sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def num(x,n=4):return f'{float(x):.{n}f}'
def table(headers,rows):
    return '<div class="table"><table><thead><tr>'+''.join('<th'+(' style="text-align:left"' if j==0 else '')+'>'+html.escape(str(x))+'</th>' for j,x in enumerate(headers))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td'+(' style="text-align:left"' if j==0 else '')+'>'+html.escape(str(x))+'</td>' for j,x in enumerate(r))+'</tr>' for r in rows)+'</tbody></table></div>'

def stage():
    import numpy as np
    os.environ['MPLCONFIGDIR']=str(ROOT/'runtime/mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    results=read(ROOT/'analysis/FULL_RESULTS_AND_COSTS_V1.json');assert results['status'].startswith('PASS')
    base=read(B16/'resources/NEW_BASELINE.json');main=[];feedback=read(base['feedback']['path'])
    for pop in ['TRAIN','TUNE','TEST']:
        d=read(Path(base['scorer']['path']).parent/'evaluation'/pop/'COMPLETE.json')
        oracle=next(r for r in feedback['rows'] if r['population']==pop)
        main.append(dict(population=pop,ordinary_ePDMS=d['ePDMS'],Oracle_ePDMS=oracle['Oracle_ePDMS']))
    out=ROOT/'analysis/report_v1';out.mkdir(parents=True,exist_ok=False)
    archive=ROOT/'provenance/previous_comprehensive_v1.html';archive.parent.mkdir(parents=True,exist_ok=True);assert not archive.exists();shutil.copy2(TARGET,archive)
    source=ref(TARGET);assert ref(archive)['sha256']==source['sha256']
    testmain=next(r for r in main if r['population']=='TEST');models=results['models']
    vals=[testmain['ordinary_ePDMS']]+[next(r['ordinary_ePDMS'] for r in m['rows'] if r['population']=='TEST') for m in models]
    oraclevals=[testmain['Oracle_ePDMS']]+[next(r['Oracle_ePDMS'] for r in m['rows'] if r['population']=='TEST') for m in models]
    fig,ax=plt.subplots(figsize=(10,4.8),constrained_layout=True);x=np.arange(4);width=.34
    for shift,data,color,label in [(-width/2,vals,'#26708b','Ordinary selection'),(width/2,oraclevals,'#94b7ba','Oracle')]:
        bars=ax.bar(x+shift,data,width,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.3f}' for v in data],padding=4,fontsize=9)
    ax.set_xticks(x,['GT-paired main','Random differences 1','Random differences 2','Random differences 3'])
    ax.axhline(86.30030967784087,color='#bc7953',ls='--',lw=1,label='IL Base')
    low=max(0,min(80,int(min(vals+oraclevals)//5)*5-5));ax.set_ylim(low,100);ax.set_ylabel('TEST ePDMS')
    ax.legend(loc='lower right');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    png=out/'random_pair_difference_comparison.png';fig.savefig(png,dpi=170);plt.close(fig)
    rows=[]
    for title,values in [('GT配对正式主方法',main)]+[(f'随机差分 C{m["construction_seed"]}',m['rows']) for m in models]:
        for r in values:
            rows.append([title,r['population'],num(r['ordinary_ePDMS']),num(r['Oracle_ePDMS']),num(r['ordinary_ePDMS']-next(v['ordinary_ePDMS'] for v in main if v['population']==r['population']))])
    below=all(v<vals[0] for v in vals[1:]);oracle_below=all(v<oraclevals[0] for v in oraclevals[1:])
    if below and oracle_below:conclusion='三个随机差分库的候选上限和普通选择都低于GT配对主方法。这支持GT优化与行为筛选提供了有用的修复经验；差距已出现在候选能力上，不能全部归因于后面的选择器。'
    elif below:conclusion='三个随机差分库的普通选择均低于主方法，但Oracle没有一致下降。需要把候选可修复性与能否正确使用分开，不能只凭普通分差认定随机方向本身完全无效。'
    else:conclusion='随机差分的完整工作流未形成一致退化；这组结果不支持把所有收益都归因于GT差分结构，应结合各库Oracle和普通选择分别判断。'
    costs=[[f'C{m["construction_seed"]}',num(m['full_rebuild_allocated_GPU_hours'],2),num(m['A3_and_F_full_training_tasks_GPU_hours'],2),num(sum(x['allocated_prefix_GPU_hours'] for x in m['source_selected_training_prefix']),2),num(m['peak_allocated_GiB'],2)] for m in models]
    content='<section id="random-pair-difference"><h2>随机差分经过同一构库流程，能否替代GT修复经验？</h2>'
    content+='<p>'+conclusion+'</p><p>此前的独立随机偏置直接改变最终专家；本组把随机性提前到构库输入：每条配对差分的方向和长度都随机，后续重新执行相同的聚类、D48投影、固定中心专家、三步辅助模型与选择器训练。它检验的是GT修复经验相对完整随机构库流程的价值。</p>'
    content+=table(['构库来源','集合','普通ePDMS','Oracle','普通Δ主方法'],rows)
    content+='<p>三随机构库的TEST普通均值为'+num(results['TEST_mean'])+'，范围'+num(results['TEST_min'])+'—'+num(results['TEST_max'])+'。这是三个构库重复、同一个训练seed，不是三个训练seed；所有随机结果均保留，不挑最好随机库。</p>'
    content+='<figure><img alt="同一完整训练流程下，GT配对与三个随机差分库的TEST普通选择和Oracle比较" src="data:image/png;base64,'+base64.b64encode(png.read_bytes()).decode()+'"><figcaption>候选上限与普通选择分别报告。虚线是相同原IL Base；正式主模型保留此前最高TEST观察的历史，随机库各自只按完整TUNE选训练轮次。</figcaption></figure>'
    content+='<details><summary>随机了什么，哪些条件仍保持一致？</summary><p>沿用2386个TRAIN配对来源和相同行Base状态。独立采样384维高斯单位方向与Uniform(0,2)长度，只将全局RMS中位数定标到主方法D0=0.2133620776740851；不复制逐例GT方向、幅度、优化端点或质量分数，不筛随机向量。名单本身仍来自GT优化合格的主方法来源，因此不能称完全不使用任何GT资产。</p><p>方向先在全384维聚类K32，随后投影；D48由随机差分按原RMS归一化、非中心SVD重新拟合。所有专家使用相同centroid_D0、alpha2、cap2D0、λ1与编辑掩码。逐例随机幅度在后续方向归一化中大部分消失，最终专家重新定标到共同物理RMS；这仍是原工作流，不能误说最后32个专家也各自任意随机力度。</p><p>三构库seed为2026111601／02／03；训练seed统一20261027。每库重新计算115434场景33候选×五噪声的真实反馈，独立训练32768教师场景上的四轮DIRECT3辅助模型，以及85813真实TRAIN上的四轮评分网络。普通模型依S0选择一个专家并用于S0—S4，完整TUNE选轮；Oracle与普通分均使用实际混合政策EC。</p></details>'
    content+='<details><summary>每库完整成本与解释边界</summary>'+table(['构库seed','新增全流程分配GPU卡时','A3＋F完整任务卡时','选中权重训练前缀卡时','记录峰值GiB'],costs)
    content+='<p>完整任务卡时包含初始化、内联验证和结束开销，不冒充纯参数更新时间。训练前缀截至A3最终轮与F选中轮训练完成，包含此前内联验证；完整选模课程另列。DSW冒烟与共享输入原始成本未计入这些公共队列卡时，首次CPU构库秒数未采集，不补造数据。峰值是已记录训练rank的最大分配显存。非科研填充不在这些任务或成本内。</p><p>这项整体消融不能进一步单独分离GT轨迹优化、ePDMS筛选、聚类或SVD的因果份额。三次构库仍不代表任意随机分布；一训练seed也不证明训练稳定性。与历史最高TEST主模型的差异不作无偏泛化优势估计。</p></details></section>'
    original=archive.read_text();pattern=r'<section\b[^>]*\bid=[\"\x27]space[\"\x27][^>]*>'
    match=re.search(pattern,original);assert match
    staged=original[:match.start()]+content+original[match.start():]
    nav=staged.index('href="#space"');a=staged.rfind('<a',0,nav);assert a>=0
    staged=staged[:a]+'<a href="#random-pair-difference">随机配对差分</a>'+staged[a:]
    target=out/'ablation_comprehensive.html';target.write_text(staged)
    write(ROOT/'acceptance/REPORT_STAGED_V1.json',dict(status='STAGED_RANDOM_PAIR_DIFF_INTEGRATED_REPORT',time=stamp(),report=ref(target),figure=ref(png),analysis=ref(ROOT/'analysis/FULL_RESULTS_AND_COSTS_V1.json'),previous_formal_report=source,previous_bytes=ref(archive)))
    print('B16_RANDOM_DIFF_REPORT_STAGED',target,flush=True)

class Document(HTMLParser):
    def __init__(self):super().__init__();self.ids=[];self.images=[];self.anchors=[]
    def handle_starttag(self,tag,a):
        a=dict(a)
        if 'id' in a:self.ids.append(a['id'])
        if tag=='img':self.images.append(a['src'])
        if tag=='a':
            assert 'download' not in a
            if a.get('href','').startswith('#'):self.anchors.append(a['href'][1:])

def promote():
    d=read(ROOT/'acceptance/REPORT_STAGED_V1.json');assert ref(TARGET)==d['previous_formal_report']
    staged=Path(d['report']['path']);assert ref(staged)==d['report'];a=Document();b=Document();a.feed(Path(d['previous_bytes']['path']).read_text());b.feed(staged.read_text())
    assert len(b.ids)==len(set(b.ids)) and set(b.anchors)<=set(b.ids)
    assert all(x in b.images for x in a.images) and len(b.images)==len(a.images)+1
    review=read(ROOT/'acceptance/VISUAL_REVIEW_V1.json');assert review['actual_figure_viewed'] and review['figure']==d['figure']
    result=read(ROOT/'analysis/FULL_RESULTS_AND_COSTS_V1.json');text=staged.read_text()
    for m in result['models']:
        for row in m['rows']:assert num(row['ordinary_ePDMS']) in text and num(row['Oracle_ePDMS']) in text
    # Recheck all public terminal states and per-model independent acceptances.
    graph=read(ROOT/'resources/TASK_GRAPH_V1.json');pool=Path('/mnt/workspace/compute-pool/pools/main')
    assert all(read(pool/'results'/(x+'.json'))['status']=='COMPLETE' for x in graph['tasks'])
    temp=TARGET.with_name(TARGET.name+'.random_pair_diff.tmp');shutil.copy2(staged,temp);os.replace(temp,TARGET)
    delivery=dict(status='PASS_BATCH16_ADDITIONAL_RANDOM_PAIR_DIFFERENCE_CORE_ABLATION_AND_INTEGRATED_REPORT',time=stamp(),
        report=ref(TARGET),new_scope=ref(ROOT/'acceptance/FULL_WORKFLOW_COMPLETE_V1.json'),analysis=d['analysis'],
        previous_report_bytes=d['previous_bytes'],previous_delivery=ref(B16/'resources/BATCH16_FINAL_DELIVERY_V3.json'),
        three_construction_seeds_one_training_seed=True,all_previous_figures_preserved=True)
    write(ROOT/'acceptance/FINAL_DELIVERY_V1.json',delivery);write(B16/'resources/BATCH16_FINAL_DELIVERY_V4.json',delivery)
    print('B16_RANDOM_DIFF_INTEGRATED_FINAL_DELIVERY_PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['stage','promote']);a=p.parse_args();stage() if a.mode=='stage' else promote()
