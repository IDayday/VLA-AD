"""Full-TUNE-only review; finite continued segments, never read TEST to select."""
from vp_common_v2 import *
import argparse
def main(a):
    cfg=read(ROOT/'configs'/f'{a.experiment}.json');rows=[]
    for s in range(a.segment+1):
        p=ROOT/'evaluation'/a.experiment/f'segment{s:02d}/TUNE/COMPLETE.json'
        if p.exists():
            d=read(p);assert d['scenes']==17475 and d['exact_actual_policy_joint_EC'];rows.append(dict(segment=s,ePDMS=d['ePDMS'],source=ref(p)))
    assert len(rows)==a.segment+1
    best=max(rows,key=lambda x:(x['ePDMS'],-x['segment']))
    minimum=cfg['first_segments'];finished=len(rows)>=minimum
    last=rows[-3:];change=last[-1]['ePDMS']-last[0]['ePDMS'] if len(last)==3 else 999
    rising=len(last)==3 and change>.01 and last[-1]['ePDMS']>=max(x['ePDMS'] for x in last[:-1])
    spread=max(x['ePDMS'] for x in last)-min(x['ePDMS'] for x in last)
    # If still rising after the declared decay course, the agent inspects and
    # freezes an appropriate new tail rather than silently training at minimum LR.
    if not finished:decision='CONTINUE_INITIAL_COURSE'
    elif rising:decision='NEEDS_AGENT_DECAY_TAIL_REVIEW'
    elif spread<.03 or best['segment']<a.segment-1:decision='COMPLETE_TUNE_SELECTED'
    else:decision='NEEDS_AGENT_PLATEAU_REVIEW'
    receipt=dict(status=decision,experiment=a.experiment,rows=rows,best=best,E0_TUNE=90.68569827006704,updated_best_below_E0=best['ePDMS']<90.68569827006704,last_three_change=change,last_three_spread=spread,TEST_not_read=True,first_course_complete=finished,time=stamp())
    path=ROOT/'selection'/a.experiment/f'REVIEW_s{a.segment:02d}.json';save(path,receipt)
    save(ROOT/'selection'/a.experiment/'BEST_TUNE.json',receipt,replace=True)
    from vp_dispatch_v2 import segment,evaluation,submit
    gates=read(ROOT/'resources/FORMAL_GATES_V1.json');gate=Path(gates[a.experiment])
    if decision=='CONTINUE_INITIAL_COURSE':segment(a.experiment,a.segment+1,gate,after=[os.environ['COMPUTE_POOL_TASK_ID']] if os.getenv('COMPUTE_POOL_TASK_ID') else [])
    elif decision=='COMPLETE_TUNE_SELECTED':
        source=f"b16_vlm_{a.experiment.lower()}_train_s{best['segment']:02d}_v1"
        for pop in ['TRAIN','TEST']:evaluation(a.experiment,best['segment'],pop,source)
        submit(f'b16_vlm_{a.experiment.lower()}_final_accept_v1','vp_final_accept_v2.py',['--experiment',a.experiment],0,8,32,requirements=[(ROOT/'evaluation'/a.experiment/f"segment{best['segment']:02d}/{p}/COMPLETE.json",'PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION') for p in ['TRAIN','TEST']])
    print('FULL_TUNE_REVIEW',a.experiment,a.segment,decision,best['ePDMS'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--segment',type=int,required=True);main(p.parse_args())
