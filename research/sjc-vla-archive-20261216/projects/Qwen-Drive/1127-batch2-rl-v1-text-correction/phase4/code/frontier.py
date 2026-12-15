"""Rank confirmed candidate behaviors against the closest officially tested offline repair."""
import math
import numpy as np
from state import DATA,WORK3,read,write,case,SEEDS
from reference_feedback import reference_for
from summary import allowed_review_option

def geometry(token, roster):
    output=DATA/'steering'/f'{token}.json'
    guide=DATA/'reference-tests'/f'{token}.json'
    if not guide.exists():return
    gx=read(guide)
    if gx['status']!='validated':return
    e=read(WORK3/'evidence'/token/'ready.json')
    _,ref=reference_for(e)
    p=gx['parent']
    cache=read(Path(p)/'inference.json')['runs'] if p!='original' else e['trajectories']
    best=gx['closest_tested_passing'];a=best['longitudinal_fraction'];b=best['lateral_and_yaw_fraction']
    if a==b==0:return
    teacher={};risk={}
    anchor=np.array(ref['submitted'])
    for s in map(str,SEEDS):
        old=np.array(cache[s]['submitted_trajectory'])
        along=np.column_stack((np.cos(old[:,2]),np.sin(old[:,2])));left=np.column_stack((-along[:,1],along[:,0]))
        delta=anchor[:,:2]-old[:,:2]
        teacher[s]=old[:,:2]+a*np.sum(delta*along,axis=1)[:,None]*along+b*np.sum(delta*left,axis=1)[:,None]*left
        risk[s]=1. if (p=='original' and e['scores'][s]['score']<.7) or (p!='original' and read(Path(p)/'decision.json')['scores'][s]['score']<.7) else .25
    # Compact comparisons in native ego coordinates for the human writer; the final action validation uses the official executed path.
    review=read(Path(roster[token]['prior_review']))
    ranked=[]
    for jobs,prior in [(WORK3/'jobs'/token,True),(DATA/'jobs'/token,False)]:
        for path in jobs.glob('*/decision.json'):
            d=read(path)
            if prior and not allowed_review_option({'format':'v3','path':str(path.parent),**d},review):continue
            if not prior:
                q=DATA/'audit'/token/f'{path.parent.name}.json'
                if q.exists() and read(q)['verdict']=='exclude':continue
            plan=read(path.with_name('inference.json'))['runs']; diff={};dist={}
            for s in map(str,SEEDS):
                arr=np.array(plan[s]['submitted_trajectory']);res=teacher[s]-arr[:,:2]
                tang=np.column_stack((np.cos(arr[:,2]),np.sin(arr[:,2])));normal=np.column_stack((-tang[:,1],tang[:,0]))
                dist[s]=float(np.linalg.norm(res,axis=1).mean())
                diff[s]=[[round(float(u),2),round(float(v),2)] for u,v in zip(np.sum(res*tang,axis=1)[1::2],np.sum(res*normal,axis=1)[1::2])]
            err=sum(risk[s]*dist[s] for s in risk)/sum(risk.values())
            ranked.append({'path':str(path.parent),'text':d['style']['corrected'],'seed_score':{s:round(d['scores'][s]['score'],3) for s in risk},'safe':d['safe'],
                           'weighted_mean_distance_m':round(err,4),'target_minus_candidate_at_seconds_1_2_3_4_forward_left_m':diff})
    by_motion=sorted(ranked,key=lambda x:(not x['safe'],x['weighted_mean_distance_m']))[:3]
    write(output,{'token':token,'trajectory_reference':gx['reference'],'offline_test':best,'seed_weights':risk,'closest_existing_texts':by_motion})
if __name__=='__main__':
    from pathlib import Path
    roster=read(DATA/'roster.json')
    for t in roster:geometry(t,roster)
