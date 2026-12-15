"""Conservative strict serial latency retry; preserve the failed optimized run."""
from b13_common import *
import argparse
BASE=ROOT/'stage3_selector_control'
COST=BASE/'deployment_serial_v2'


def prepare():
    source=BASE/'deployment_v1/PROTOCOL.json'
    atomic(COST/'PROTOCOL.json',dict(read(source),time=stamp(),source_original_protocol=ref(source),
        allowed_variants=['serial'],same_weights_cases_and_noise=True,
        reason='Optimized candidate batching changed an almost tied FP32 winner; use the already implemented strict serial variant.'),True)


def benchmark(scope):
    import b13_deployment as kernel
    kernel.BASE=COST
    kernel.benchmark(argparse.Namespace(name='RL_LIGHT_K8_L15',scope=scope,variants=['serial']))


def audit():
    import b13_deployment as kernel
    kernel.BASE=COST
    kernel.true_scores(argparse.Namespace(name='RL_LIGHT_K8_L15',scope='formal'))


def report():
    check_code()
    from b13_deployment_summary import summarize
    from b13_report import write,table,e
    from b13_finalize_reports import validate_html
    ordinary=read(BASE/'ACCEPTANCE.json');cost,_=summarize(COST/'formal/RL_LIGHT_K8_L15')
    source=read(ROOT/'stage7_deployment/CORE_ACCEPTANCE.json');core=source['records'][1];original=source['records'][0]
    stats=read(ROOT/'stage2_strength/ACCEPTANCE.json')['summary'];rows=[]
    for pop in ['TRAIN','TUNE','TEST']:
        main=next(r for r in stats if r['dose']=='L15' and r['population']==pop)
        light=ordinary['statistics'][pop];base=main['PDMS_mean']-main['delta_mean']
        rows.append([pop,f'{base:.4f}',f'{light["mean"]:.4f}',f'{light["SD"]:.4f}',f'{light["mean"]-base:+.4f}',f'{main["PDMS_mean"]:.4f}',f'{light["mean"]-main["PDMS_mean"]:+.4f}'])
    sections=[('结论','<p>同正式原生D48／K8／λ1.5专家库，轻量两层注意力读出三seed TEST均值90.5475，正式三步工作流92.4074。两者使用相同真实候选反馈、32768教师／85813评分TRAIN、四轮及完整TUNE选模。结果支持当前三步行为预估有实际价值，不把全部差异仅归因于调用次数或层数。</p>'),
        ('完整普通评价',table(['人口','Base','轻量三seed','轻量SD','轻量ΔBase','正式三步核心','轻量Δ核心'],rows)+'<p>所有主比较为正式核心，不使用E1或另建库。轻量随机初始化、学习率1e−4；三步继承原G与零适配、学习率1e−5。三seed均值不是在线集成。</p>'),
        ('原图参考性能',table(['路线','P50 ms','P95 ms','峰值GiB','重叠P50 ms'],[[name,f'{r["latency_ms"]["P50"]:.2f}',f'{r["latency_ms"]["P95"]:.2f}',f'{r["peak_allocated_GiB"]:.2f}',f'{r["overlap_ms"]["P50"]:.2f}'] for name,r in [('Base',original),('轻量：严格串行',cost),('正式三步',core)]])+'<p>同128场景原图、单场景单卡、32次暖机及五次重复；模型权重、专家和噪声不变。全部九候选始终联合评分，选中后只生成一个原动作分支。性能代表权重按完整TUNE选择，轻量为S20261028／E4，其单模型TEST为90.4694，不能与三seed均值混称。</p>'),
        ('数值验收与限制','<details><summary>为何使用严格串行参照</summary><p>首次优化版在一例场景中，前两候选FP32评分仅差约2.38e−7，候选合批后的舍入使第一名翻转，未通过选择一致性门。该失败结果保留；本轮不改标签、权重或选择规则，改用原已实现的逐候选编码串行路径，完成原图、选择、轨迹及真实PDMS复核。不开展更极端的数值或性能优化。</p><p>串行路径的视觉不重叠，因此这是当前已验收的保守参考，不声称轻量架构的理论最低时延。分段和重叠不能相加代替端到端。</p></details>'),
        ('复核来源','<details><summary>普通结果、协议与实际轨迹验收</summary>'+''.join('<p><code>'+e(p)+'</code></p>' for p in [BASE/'ACCEPTANCE.json',COST/'PROTOCOL.json',COST/'formal/RL_LIGHT_K8_L15/ACCEPTANCE.json',BASE/'deployment_v1/LIGHT_NUMERICAL_TRACE.json'])+'</details>')]
    artifact=write('stage3b_selection_bridge.html','选择侧对照：轻量内部读出与正式三步工作流',sections,finalizing=True,
        notice='三训练种子普通结果及保守原图部署验收完成；主比较始终是正式原生核心。')
    validate_html(artifact['path'])
    registry=ROOT/'resources/REPORT_FINALIZATION_EXTENSIONS.json';d=read(registry)
    assert 'stage3b_selection_bridge.html' not in d['finalized_files']
    d['finalized_files']['stage3b_selection_bridge.html']=dict(artifact=artifact,source=ref(BASE/'ACCEPTANCE.json'),cost=ref(COST/'formal/RL_LIGHT_K8_L15/ACCEPTANCE.json'),code=ref(Path(__file__).resolve()));d['time']=stamp();atomic(registry,d)
    atomic(BASE/'FINAL_DELIVERY.json',dict(status='PASS_B13_LIGHT_VS_THREE_STEP_CONTROL_AND_COST',time=stamp(),report=artifact,
        ordinary=ref(BASE/'ACCEPTANCE.json'),performance=cost,comparison_core=ref(ROOT/'stage7_deployment/CORE_ACCEPTANCE.json'),
        cost_source=ref(COST/'formal/RL_LIGHT_K8_L15/ACCEPTANCE.json'),strict_serial_fallback=True,
        optimized_choice_flip_not_accepted=True,primary_comparison_is_official_native_core=True),True)
    print('LIGHT_STRICT_SERIAL_REFERENCE_FINALLY_ACCEPTED',artifact,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','DSW','formal','audit','report']);a=p.parse_args()
    benchmark(a.action if a.action=='DSW' else 'formal') if a.action in ['DSW','formal'] else globals()[a.action]()
