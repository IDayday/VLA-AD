"""Reference raw-image costs for frozen large-K representatives, no new model search."""
from b13_common import *
import argparse


def folder(branch):
    return ROOT/'stage8_multi_experts'/branch/'deployment_v1'


def prepare(a):
    check_code()
    out=folder(a.branch)
    target=out/'PROTOCOL.json'
    if target.exists():
        assert read(target)['status']=='FROZEN_B13_RAW_DEPLOYMENT_PROTOCOL'
        return
    source=ROOT/f'stage8_multi_experts/{a.branch}/run_v1/workflow/FINAL_ACCEPTANCE.json'
    final=read(source)
    assert final['status']=='PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS'
    metric='ePDMS' if a.branch=='IL_v2' else 'PDMS'
    entries=[]
    for group in final['groups']:
        model=max(group['models'],key=lambda m:m['TUNE_'+metric])
        cfg=read(model['config']['path']);wf=Path(cfg['workflow_root'])
        score=wf/'scorers'/cfg['name']/'formal'
        epoch=read(score/'COMPLETE.json')['main_epoch']
        common=dict(config=model['config'],auxiliary=ref(wf/'runs'/cfg['name']/'formal/epoch4/weights.pt'),scorer=ref(score/f'epoch{epoch}/weights.pt'),source_selection=ref(source),selected_by='dose and representative by complete TUNE only')
        if not entries:entries.append(dict(common,name=a.branch+'_BASE',Base_only=True))
        entries.append(dict(common,name=f'{a.branch}_K{group["K"]}',Base_only=False))
    assert len(entries)==3
    panel=read(ROOT/'stage7_deployment/PROTOCOL.json')
    atomic(target,dict(panel,time=stamp(),entries=entries,source_large_K=ref(source),metric=metric,branch=a.branch,same_panel_as_core=True),True)


def run(a):
    import b13_deployment as kernel
    kernel.BASE=folder(a.branch)
    kernel.benchmark(a)


def audit(a):
    out=folder(a.branch)
    if a.branch!='IL_v2':
        import b13_deployment as kernel
        kernel.BASE=out
        kernel.true_scores(a)
        return
    check_code();import numpy as np
    from b13_v2_metric import initialize,score
    initialize()
    d=read(out/'formal'/a.name/'COMPLETE.json');z=np.load(d['validation']['path'])
    manifest=read(ROOT/'stage4_v2/full_feedback/v1/CASES.json');cases=manifest['cases']
    maximum=0.;rows=[]
    for j,index in enumerate(z['indices']):
        i=int(index)
        records=[dict(arm=arm,noise=n,trajectory=z[key][j,n].tolist()) for arm,key in [('actual','trajectories'),('reference','reference')] for n in range(5)]
        measured=score(dict(case=cases[i],records=records));lookup={(r['arm'],r['noise']):r for r in measured};errors=[]
        for n in range(5):
            actual=lookup['actual',n];reference=lookup['reference',n]
            for key in ['conditional_ePDMS','outgoing_EC_score_change','selection_objective']:
                errors.append(abs(actual[key]-reference[key]))
            for key in ['no_at_fault_collisions','drivable_area_compliance']:
                assert actual['components'][key]==reference['components'][key]
        error=max(errors);assert error<.001,(i,error)
        maximum=max(maximum,error);rows.append(dict(index=i,maximum_ePDMS_error=error))
    atomic(out/'formal'/a.name/'ACCEPTANCE.json',dict(status='PASS_B13_RAW_END_TO_END_AND_TRUE_EPDMS',time=stamp(),scenes=len(rows),rows=rows,maximum_ePDMS_error=maximum,maximum_PDMS_error=maximum,latency=ref(out/'formal'/a.name/'COMPLETE.json'),source_images_not_features=True,metric='ePDMS',conditional_actual_vs_reference_only=True,not_a_new_full_population_policy_score=True),True)


def summary(a):
    check_code()
    from b13_deployment_summary import summarize
    records=[]
    for entry in read(folder(a.branch)/'PROTOCOL.json')['entries']:
        record,_=summarize(folder(a.branch)/'formal'/entry['name']);records.append(record)
    assert len({r['hardware']['device'] for r in records})==1
    base=records[0]['latency_ms']['P50']
    for record in records:
        record['additional_P50_ms']=record['latency_ms']['P50']-base
        record['P50_factor_vs_own_Base']=record['latency_ms']['P50']/base
        if a.branch=='RL_v1':
            core=read(ROOT/'stage7_deployment/CORE_ACCEPTANCE.json')['records'][1]
            record['additional_P50_ms_vs_core_K8']=record['latency_ms']['P50']-core['latency_ms']['P50']
            record['P50_factor_vs_core_K8']=record['latency_ms']['P50']/core['latency_ms']['P50']
    atomic(folder(a.branch)/'ACCEPTANCE.json',dict(status='PASS_B13_MULTIK_RAW_COST_AND_OUTPUT_PARITY',time=stamp(),branch=a.branch,records=records,protocol=ref(folder(a.branch)/'PROTOCOL.json'),only_current_front=True,raw_image_input=True,all_candidates_jointly_scored=True,no_extra_full_G_candidate_generation=True,not_extreme_engineering_optimization=True),True)
    print('MULTIK_RAW_COST_ACCEPTED',a.branch,[(r['name'],r['latency_ms']) for r in records],flush=True)


def dispatch(a):
    check_code();code=Path(__file__).parent;tasks=[];branch=a.branch
    final=ROOT/f'stage8_multi_experts/{branch}/run_v1/workflow/FINAL_ACCEPTANCE.json'
    prefix='b13_r085_multi_cost_'+branch
    tasks.append(submit(prefix+'_prepare',code/'b13_multi_deployment.py',['prepare','--branch',branch],cpu=8,needs=[need(final,'PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS')],priority=84))
    gates=[]
    for name in [branch+'_BASE',branch+'_K16',branch+'_K32']:
        common=['--branch',branch,'--name',name]
        tasks.append(submit(prefix+'_'+name+'_DSW',code/'b13_multi_deployment.py',['run',*common,'--scope','DSW'],gpu=1,cpu=12,needs=[need(folder(branch)/'PROTOCOL.json','FROZEN_B13_RAW_DEPLOYMENT_PROTOCOL')],priority=85))
        tasks.append(submit(prefix+'_'+name+'_timing',code/'b13_multi_deployment.py',['run',*common],gpu=1,cpu=16,needs=[need(folder(branch)/'DSW'/name/'COMPLETE.json','PASS_B13_RAW_DEPLOYMENT_DSW')],priority=86))
        status='PASS_B13_RAW_END_TO_END_AND_TRUE_EPDMS' if branch=='IL_v2' else 'PASS_B13_RAW_END_TO_END_AND_TRUE_PDMS'
        tasks.append(submit(prefix+'_'+name+'_audit',code/'b13_multi_deployment.py',['audit',*common],cpu=16,needs=[need(folder(branch)/'formal'/name/'COMPLETE.json','COMPLETE_B13_RAW_DEPLOYMENT_AWAIT_TRUE_SCORE_AUDIT')],priority=84))
        gates.append(need(folder(branch)/'formal'/name/'ACCEPTANCE.json',status))
    tasks.append(submit(prefix+'_summary',code/'b13_multi_deployment.py',['summary','--branch',branch],cpu=16,needs=gates,priority=84))
    atomic(ROOT/f'resources/submissions/r085_multi_cost_{branch}.json',dict(time=stamp(),tasks=tasks,main_raw_reference_reused=True),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','audit','summary','dispatch']);p.add_argument('--branch',choices=['RL_v1','IL_v2','IL_v1'],required=True);p.add_argument('--name');p.add_argument('--scope',default='formal');a=p.parse_args()
    {'prepare':prepare,'run':run,'audit':audit,'summary':summary,'dispatch':dispatch}[a.action](a)
