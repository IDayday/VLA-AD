"""Full-TUNE-only conditional calibration, same minimum six-segment course."""
from vp_common_v2 import *
import argparse

def schedule(exp,number,after=()):
    from vp_dispatch_v2 import submit,evaluation
    spec=read(ROOT/'resources/conditional_models'/f'{exp}.json')
    train=submit(f'b16_vlm_{exp.lower()}_train_s{number:02d}_v1','vp_train_calibration_v1.py',['pool','--experiment',exp,'--segment',number],16,64,512,
        after=after,requirements=[(Path(spec['gate']),'PASS_VLM_ACTUAL16_ENGINEERING'),
          (ROOT/'acceptance/FULL_SFT_CALIBRATION_DSW_V1.json','PASS_PAIRED_FULL_SFT_LOWLR_WARMUP_DSW'),
          (ROOT/'resources/conditional_models'/f'{exp}_ACTIVATED.json','ACTIVATED_BY_TRAIN_FULL_TUNE_ONLY')])
    stages=evaluation(exp,number,'TUNE',train)
    review=submit(f'b16_vlm_{exp.lower()}_review_s{number:02d}_v1','vp_review_calibration_v1.py',['--experiment',exp,'--segment',number],0,4,8,after=[stages[-1]])
    return dict(train=train,evaluation=stages,review=review)

def main(a):
    cfg=read(ROOT/'configs'/f'{a.experiment}.json');rows=[]
    for s in range(a.segment+1):
        p=ROOT/'evaluation'/a.experiment/f'segment{s:02d}/TUNE/COMPLETE.json';d=read(p)
        assert d['scenes']==17475 and d['exact_actual_policy_joint_EC'];rows.append(dict(segment=s,ePDMS=d['ePDMS'],source=ref(p)))
    best=max(rows,key=lambda x:(x['ePDMS'],-x['segment']));last=rows[-3:]
    change=last[-1]['ePDMS']-last[0]['ePDMS'] if len(last)==3 else 999
    spread=max(x['ePDMS'] for x in last)-min(x['ePDMS'] for x in last)
    rising=len(last)==3 and change>.01 and last[-1]['ePDMS']>=max(x['ePDMS'] for x in last[:-1])
    finished=len(rows)>=cfg['first_segments']
    decision='CONTINUE_INITIAL_COURSE' if not finished else 'NEEDS_AGENT_DECAY_TAIL_REVIEW' if rising else 'COMPLETE_TUNE_SELECTED' if spread<.03 or best['segment']<a.segment-1 else 'NEEDS_AGENT_PLATEAU_REVIEW'
    receipt=dict(status=decision,experiment=a.experiment,rows=rows,best=best,E0_TUNE=90.68569827006704,
        updated_best_below_E0=best['ePDMS']<90.68569827006704,last_three_change=change,last_three_spread=spread,
        TEST_not_read=True,first_course_complete=finished,conditional_parent=cfg['conditional_parent'],time=stamp())
    save(ROOT/'selection'/a.experiment/f'REVIEW_s{a.segment:02d}.json',receipt)
    save(ROOT/'selection'/a.experiment/'BEST_TUNE.json',receipt,replace=True)
    if not finished:schedule(a.experiment,a.segment+1,[os.environ['COMPUTE_POOL_TASK_ID']] if os.getenv('COMPUTE_POOL_TASK_ID') else [])
    elif decision=='COMPLETE_TUNE_SELECTED':
        from vp_dispatch_v2 import submit,evaluation
        for population in ['TRAIN','TEST']:evaluation(a.experiment,best['segment'],population,f"b16_vlm_{a.experiment.lower()}_train_s{best['segment']:02d}_v1")
        final=submit(f'b16_vlm_{a.experiment.lower()}_final_accept_v1','vp_final_accept_v2.py',['--experiment',a.experiment],0,8,32,
            requirements=[(ROOT/'evaluation'/a.experiment/f"segment{best['segment']:02d}/{pop}/COMPLETE.json",'PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION') for pop in ['TRAIN','TEST']])
        submit(f'b16_vlm_{a.experiment.lower()}_quality_v2','vp_quality_v2.py',['--experiment',a.experiment],0,8,24,after=[final])
    print('CONDITIONAL_CALIBRATION_FULL_TUNE_REVIEW',a.experiment,a.segment,decision,best['ePDMS'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--segment',type=int,required=True);main(p.parse_args())
