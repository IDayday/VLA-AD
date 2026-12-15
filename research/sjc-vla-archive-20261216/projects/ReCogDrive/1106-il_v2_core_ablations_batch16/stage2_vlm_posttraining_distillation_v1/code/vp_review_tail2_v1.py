"""Second finite three-segment tail; full TUNE only, preserved history and initialization."""
from vp_common_v2 import *
import argparse

def schedule(exp,number,tail_path,after=()):
    from vp_dispatch_v2 import submit,evaluation
    train=submit(f'b16_vlm_{exp.lower()}_train_s{number:02d}_tail2_v1','vp_train_tail2_v1.py',
        ['pool','--experiment',exp,'--segment',number,'--tail-config',str(tail_path)],16,64,512,after=after,
        requirements=[(ROOT/'acceptance/SECOND_DECAY_TAIL_DSW_V1.json','PASS_SECOND_DECAY_TAIL_DSW_STATE_RESTORE')])
    evaluated=evaluation(exp,number,'TUNE',train)
    review=submit(f'b16_vlm_{exp.lower()}_review_s{number:02d}_tail2_v1','vp_review_tail2_v1.py',
        ['--experiment',exp,'--segment',number,'--tail-config',str(tail_path)],0,4,8,after=[evaluated[-1]])
    return dict(train=train,evaluation=evaluated,review=review)

def main(a):
    cfg=read(ROOT/'configs'/f'{a.experiment}.json');tail=read(a.tail_config);rows=[]
    assert tail['experiment']==a.experiment and tail['start_segment']==9 and tail['segments']==3 and 9<=a.segment<=11
    for s in range(a.segment+1):
        p=ROOT/'evaluation'/a.experiment/f'segment{s:02d}/TUNE/COMPLETE.json';d=read(p)
        assert d['scenes']==17475 and d['exact_actual_policy_joint_EC']
        rows.append(dict(segment=s,ePDMS=d['ePDMS'],source=ref(p)))
    best=max(rows,key=lambda x:(x['ePDMS'],-x['segment']));last=rows[-3:]
    change=last[-1]['ePDMS']-last[0]['ePDMS'];spread=max(x['ePDMS'] for x in last)-min(x['ePDMS'] for x in last)
    rising=change>.01 and last[-1]['ePDMS']>=max(x['ePDMS'] for x in last[:-1])
    decision='CONTINUE_DECLARED_DECAY_TAIL' if a.segment<11 else 'NEEDS_AGENT_TAIL_LIMIT_REVIEW' if rising else 'COMPLETE_TUNE_SELECTED'
    receipt=dict(status=decision,experiment=a.experiment,rows=rows,best=best,E0_TUNE=90.68569827006704,
        updated_best_below_E0=best['ePDMS']<90.68569827006704,last_three_change=change,last_three_spread=spread,
        TEST_not_read=True,first_course_complete=True,conditional_tail=ref(a.tail_config),time=stamp())
    save(ROOT/'selection'/a.experiment/f'REVIEW_tail2_s{a.segment:02d}.json',receipt)
    save(ROOT/'selection'/a.experiment/'BEST_TUNE.json',receipt,replace=True)
    if a.segment<11:
        schedule(a.experiment,a.segment+1,Path(a.tail_config),[os.environ['COMPUTE_POOL_TASK_ID']] if os.getenv('COMPUTE_POOL_TASK_ID') else [])
    elif decision=='COMPLETE_TUNE_SELECTED':
        from vp_dispatch_v2 import submit,evaluation
        chosen=best['segment'];suffix='tail2_v1' if chosen>=9 else 'tail_v1' if chosen>=6 else 'v1'
        source=f'b16_vlm_{a.experiment.lower()}_train_s{chosen:02d}_{suffix}'
        for population in ['TRAIN','TEST']:evaluation(a.experiment,chosen,population,source)
        submit(f'b16_vlm_{a.experiment.lower()}_final_accept_v1','vp_final_accept_v2.py',['--experiment',a.experiment],0,8,32,
            requirements=[(ROOT/'evaluation'/a.experiment/f'segment{chosen:02d}/{pop}/COMPLETE.json','PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION') for pop in ['TRAIN','TEST']])
    print('CONDITIONAL_TAIL_TUNE_REVIEW',a.experiment,a.segment,decision,best['ePDMS'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--segment',type=int,required=True);p.add_argument('--tail-config',required=True);main(p.parse_args())
