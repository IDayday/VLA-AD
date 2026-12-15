"""Retrieve officially successful maneuvers whose visible context and measured motion resemble the target."""
from collections import Counter
from functools import lru_cache
import math,re
import numpy as np
from state import DATA,WORK3,SEEDS,MAIN_SEED,read,write,case
from reference_feedback import reference_for
STOP={'the','an','a','at','and','to','of','is','in','it','on','as','for','with','by','into','before','from','along','through','follow','following','keep','while','road','vehicle','traffic','drive','speed','route','my','your','the','this','ahead','lanes','lane'}
SYN={'bollards':'posts','bollard':'posts','post':'posts','curbs':'curb','kerb':'curb','cars':'car','taxicab':'taxi','cab':'taxi','pedestrians':'pedestrian','people':'pedestrian','cyclists':'cyclist','crossings':'crosswalk','trucks':'truck','sedans':'sedan','turning':'turn','greenery':'grass','straighten':'straight','minivans':'minivan','parked':'parking','planters':'planter','markers':'posts','shuttles':'shuttle'}
def terms(v):return {SYN.get(w,w) for w in re.findall(r'[a-z]+',v.lower()) if w not in STOP}
def motion(x,b):
    d=x[:,:2]-b[:,:2];axis=np.stack([np.cos(b[:,2]),np.sin(b[:,2])],axis=1)
    return np.column_stack(((d*axis).sum(1),(d*np.stack([-axis[:,1],axis[:,0]],axis=1)).sum(1)))[1::2].flatten()
@lru_cache(maxsize=700)
def evidence(t):return read(WORK3/'evidence'/t/'ready.json')
def signature(t):
    e=evidence(t);card=DATA/'cards'/f'{t}.json';fact=read(card)['fact'] if card.exists() else ''
    q=case(t)['query']
    orig=e['reasoning']; return dict(nav=e['input']['navigation'],log=q['log_name'],frame=q['frame_index'],orig=orig,
        facts=terms(orig+' '+fact),speed=math.hypot(*e['ego_velocity'][-1][:2]),fact=fact)
def main():
    registry=read(DATA/'accepted-pairs.json');roster=read(DATA/'roster.json')
    sources={}
    for t,p in registry.items():
        e=evidence(t);cc=p['chosen'];d=Path(cc['path']);k=str(MAIN_SEED)
        if cc['format']=='v1':arr=read(d/f'{MAIN_SEED}.inference.json')['submitted_trajectory']
        else:arr=read(d/'inference.json')['runs'][k]['submitted_trajectory']
        z=signature(t);z.update(text=cc['style']['corrected'],delta=motion(np.array(arr),np.array(e['trajectories'][k]['submitted_trajectory'])),mean=cc['mean'],source=t)
        z['keywords']=terms(z['orig']+' '+z['text']+' '+z['fact']);sources[t]=z
    freq=Counter(w for z in sources.values() for w in z['keywords'])
    idf=lambda w:1+math.log((len(sources)+1)/(freq[w]+1))
    for t in roster:
        if t in registry:continue
        e=evidence(t);z=signature(t);g=DATA/'reference-tests'/f'{t}.json'
        if not g.exists():continue
        ref=read(g)
        if ref['status']!='validated':continue
        _,raw=reference_for(e);k=str(MAIN_SEED);base=np.array(e['trajectories'][k]['submitted_trajectory']);parent=ref['parent']
        a=ref['closest_tested_passing']['longitudinal_fraction'];b=ref['closest_tested_passing']['lateral_and_yaw_fraction']
        start=base if parent=='original' else np.array(read(Path(parent)/'inference.json')['runs'][k]['submitted_trajectory'])
        axis=np.stack([np.cos(start[:,2]),np.sin(start[:,2])],axis=1);left=np.stack([-axis[:,1],axis[:,0]],axis=1)
        dx=np.array(raw['submitted'])[:,:2]-start[:,:2];xy=start[:,:2]+a*(dx*axis).sum(1)[:,None]*axis+b*(dx*left).sum(1)[:,None]*left
        goal=motion(xy,base);rank=[]
        for s,d in sources.items():
            if d['nav']!=z['nav']:continue
            shared=z['facts']&d['keywords']; ww=sum(idf(w) for w in shared)/max(sum(idf(w) for w in z['facts']|d['keywords']),1)
            if len(shared)<2:continue
            norm=np.linalg.norm(goal)*np.linalg.norm(d['delta']); cosine=float(np.dot(goal,d['delta'])/norm) if norm>1e-6 else 0.
            gap=abs(z['frame']-d['frame']) if z['log']==d['log'] else 9999
            speed=math.exp(-abs(z['speed']-d['speed'])/4)
            score=.46*ww+.18*max(cosine,0)+.10*speed+.26*math.exp(-gap/14)
            rank.append(dict(token=s,text=d['text'],source_original=d['orig'],source_visible_fact=d['fact'],source_mean=d['mean'],
                             observed_motion_cosine=round(cosine,3),visible_terms=sorted(shared),frame_gap=gap if gap<9999 else None,score=round(score,4)))
        rank.sort(key=lambda d:-d['score'])
        write(DATA/'donors'/f'{t}.json',dict(token=t,current_fact=z['fact'],target_action_components=goal.tolist(),options=rank[:4]))
if __name__=='__main__':
    from pathlib import Path
    main()
