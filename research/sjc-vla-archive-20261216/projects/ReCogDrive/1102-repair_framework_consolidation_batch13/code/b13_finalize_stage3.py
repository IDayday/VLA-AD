"""Independent all33-model full-population check and completed front-end report."""
from b13_common import *

def main():
    check_code();import numpy as np
    import b13_report as report
    from b13_finalize_reports import validate_html
    base=ROOT/'stage3_ablations/end_to_end';path=base/'FINAL_ACCEPTANCE.json';d=read(path)
    assert d['status']=='PASS_B13_FRONT_END_REQUIRED_END_TO_END_CONTROLS' and d['all_required_repeats_complete']
    checks=[];configs=set();head_sources=set();observed={};meta=read(NV/'resources/DATA.json')
    for name,item in d['libraries'].items():
        assert len(item['models'])==3;assert sorted(m['seed'] for m in item['models'])==[20261026,20261027,20261028]
        observed[name]={p:[] for p in ['TRAIN','TUNE','TEST']}
        for model in item['models']:
            cfg=read(model['config']['path']);assert sha(model['config']['path'])==model['config']['sha256'];assert cfg['K']==8 and cfg['course']=='DIRECT3' and cfg['lambda_fixed']==1.5 and cfg['no_CEM'] and cfg['no_synthetic'];head_sources.add(cfg['native_head_source']);configs.add(model['config']['path'])
            source=read(cfg['behavior_teacher']);raw=np.load(source['components_path'],mmap_mode='r');workflow=Path(cfg['workflow_root']);run=workflow/'scorers'/cfg['name']/'formal';init=read(run/'INITIALIZATION.json');assert init['no_historical_learned_init'] and init['views']=='current front only';curves=[read(run/f'epoch{e}/evaluation/TUNE/COMPLETE.json') for e in range(5)];chosen=max(curves,key=lambda r:(r['PDMS'],-r['epoch']))['epoch'];assert chosen==model['selected_epoch']
            for pop in ['TRAIN','TUNE','TEST']:
                p=run/f'epoch{chosen}/evaluation/{pop}/COMPLETE.json';r=read(p);z=np.load(r['result']['path']);ids=np.array(meta['indices'][pop]);assert np.array_equal(ids,z['indices']);choice=z['scores'].argmax(1);assert np.array_equal(choice,z['choice']);actual=np.asarray(raw[ids,choice,:,0])*100;baseline=np.asarray(raw[ids,0,:,0])*100
                assert np.max(abs(actual-z['selected_per_noise']))<1e-10;assert abs(actual.mean()-r['PDMS'])<1e-10
                expected=next(x for x in model['rows'] if x['population']==pop);assert abs(actual.mean()-expected['PDMS'])<1e-10 and abs(baseline.mean()-expected['Base_PDMS'])<1e-10
                observed[name][pop].append(float(actual.mean()));checks.append(dict(library=name,seed=model['seed'],population=pop,scenes=len(ids),source=ref(p),PDMS=float(actual.mean()),maximum_error=float(np.max(abs(actual-z['selected_per_noise'])))))
        for pop,values in observed[name].items():
            s=item['statistics'][pop];assert abs(np.mean(values)-s['mean'])<1e-10 and abs(np.std(values,ddof=1)-s['training_seed_SD'])<1e-10
    assert len(configs)==33 and len(checks)==99 and len(head_sources)==1
    for group,by_pop in d['construction_groups'].items():
        names=[n for n in observed if n.startswith(group+'_')];assert len(names)==3
        for pop,r in by_pop.items():
            values=[np.mean(observed[n][pop]) for n in names];assert abs(np.mean(values)-r['mean_of_library_training_means'])<1e-10 and abs(np.std(values,ddof=1)-r['construction_seed_SD_of_training_means'])<1e-10
    audit=ROOT/'stage3_ablations/FINAL_NUMERIC_AUDIT.json';atomic(audit,dict(status='PASS_B13_FRONT_33_MODELS_99_FULL_POPULATIONS_INDEPENDENTLY_RECOMPUTED',time=stamp(),checks=checks,construction_and_training_variance_checked=True,source=ref(path)),True)
    contrasts={r['other']:r for r in d['contrasts'] if r['population']=='TEST' and r['other'] in ['E2_RANDOM_GROUPS','E3_SHUFFLED_PAIRS','E4_RANDOM_D48','R6_FIXED_NATIVE_CLUSTERS']}
    table=report.table
    intro='<p><b>有效子空间内的方向结构，能够转化为真实普通收益。</b>固定方向参照比同D48内随机方向平均高0.3254 PDMS；同簇只把两个条件MLP改成固定方向，普通成绩下降0.1112。各随机对照均保留三个构库seed、每库三个训练seed。</p><p>正确配对和方向分组的普通均值优势各约0.19分，明显小于Oracle优势；44会话的描述性区间仍包含零。它们改善修复库能力，但当前证据不足以宣称普通收益在新会话上已经稳定。随机方向也位于已学习的D48，不能把它误称随机384维空间。</p>'
    intro+=table(['比较','TEST普通分差','会话bootstrap 95%区间','结论'],[[r['reference']+' 对 '+r['other'],f"{r['ordinary_PDMS_difference']:+.4f}",f"[{r['descriptive_session_bootstrap95CI'][0]:+.4f}, {r['descriptive_session_bootstrap95CI'][1]:+.4f}]",'均值占优，区间含零' if r['descriptive_session_bootstrap95CI'][0]<=0 else '当前对照支持普通收益'] for r in contrasts.values()])
    intro+='<p>会话区间不等于训练seed置信区间，未校正多重比较。R6与原主库是精确同簇对照；E1是为公平菜单重新拟合的匹配基线，其92.2046不能和原主方法92.4074混作同一库。</p>'
    original=report.write;captured={}
    def wrapper(name,title,sections,**kwargs):
        if name!='stage3_representation_ablations.html':return original(name,title,sections,**kwargs)
        revised=[]
        for heading,body in sections:
            if heading=='研究问题':body='<p>区分修复库有没有好答案，以及普通模型能否正确使用它们。先在真实原G上做配对、空间、专家覆盖和幅度匹配的行为控制，再用各库自己的反馈、同一声明起点重训三步辅助与前视选择器。</p>'
            if heading=='当前证据':heading='修复库能力、空间与配对的行为证据';body='<details><summary>展开完整Oracle控制、教师压缩与参考</summary>'+body+'</details>'
            if heading=='普通模型端到端补全':heading='各自重训后的完整普通评价'
            revised.append((heading,body))
        artifact=original(name,'前端消融：有效方向、干净配对与普通收益',[('结论与核心证据',intro)]+revised,finalizing=True,notice='前端行为控制、11套专家库、33个独立模型及99组完整人口评价已完成并独立验收；其他阶段继续按各自报告推进。');captured.update(artifact=artifact);return artifact
    report.write=wrapper
    try:report.main()
    finally:report.write=original
    validate_html(captured['artifact']['path'])
    registry=ROOT/'resources/REPORT_FINALIZATION_EXTENSIONS.json';record=read(registry) if registry.exists() else dict(finalized_files={})
    record['finalized_files']['stage3_representation_ablations.html']=dict(artifact=captured['artifact'],source=ref(path),numeric_audit=ref(audit),code=ref(Path(__file__).resolve()))
    record.update(status='PASS_B13_COMPLETED_ADDITIONAL_STAGE_REPORTS_FINALIZED',time=stamp(),does_not_claim_whole_batch_complete=True);atomic(registry,record)
    atomic(ROOT/'stage3_ablations/FINAL_ACCEPTANCE.json',dict(status='PASS_B13_ALL_FRONTEND_BEHAVIOR_AND_END_TO_END_DELIVERY',time=stamp(),report=captured['artifact'],numeric_audit=ref(audit),end_to_end=ref(path),all_random_construction_seeds_retained=True,all_required_training_repeats_complete=True),True)
    print('STAGE3_COMPLETE_REPORT_FINALIZED',captured['artifact']['path'],flush=True)

if __name__=='__main__':main()
