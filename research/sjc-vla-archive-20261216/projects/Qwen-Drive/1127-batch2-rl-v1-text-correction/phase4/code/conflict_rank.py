"""Rank grounded text by continuous scene-specific conflict and boundary margins even when all scores stay low."""
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import time,math
import numpy as np
from state import DATA,WORK3,read,write,submit,case,exclusive
from screen_search import acceptance_state,key,fixed,submitted
from refine_search import source_valid
from boundary_search import engine,geometry

OFFSETS=np.array([0,3,6,9])
@lru_cache(24)
def objects(t,k):
    cache,area,diag=geometry(t)
    entries=diag.get(k,{}).get('simulation',{}).get('events',[])
    output={}
    for entity in {e['track_token'] for e in entries}:
        polys=np.zeros((41,4,4,2));valid=np.zeros((41,4),bool)
        for i in range(41):
            for j,lag in enumerate(OFFSETS):
                ob=cache.observation[i+int(lag)]
                if entity not in ob.tokens:continue
                p=np.asarray(ob[entity].exterior.coords)[:-1,:2]
                if p.shape==(4,2):polys[i,j]=p;valid[i,j]=True
        if valid.any():output[entity]=(polys,valid)
    return output
def sat(a,b):
    edges=np.concatenate((np.roll(a,-1,axis=-2)-a,np.roll(b,-1,axis=-2)-b),axis=-2)
    lengths=np.maximum(np.linalg.norm(edges,axis=-1),1e-8)
    n=np.stack((-edges[...,1],edges[...,0]),axis=-1)/lengths[...,None]
    p=np.einsum('...vi,...ai->...va',a,n);q=np.einsum('...vi,...ai->...va',b,n)
    return np.maximum(p.min(-2)-q.max(-2),q.min(-2)-p.max(-2)).max(-1)
def features(t,k,plan,m):
    import shapely
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex as I
    eng=engine();cache,area,_=geometry(t)
    val=pdm_score(cache,Trajectory(np.asarray(plan),TrajectorySampling(num_poses=8,interval_length=.5)),eng.sampling,eng.simulator,eng.scorer)
    assert abs(val.score-m['score'])<1e-7
    s=eng.scorer;corners=s._ego_coords[1,:,:4,:];cost={};count=0
    if m['drivable_area_compliance']<1:
        pts=shapely.points(corners);outside=~shapely.covers(area,pts)
        if outside.any():
            cost['offroad_m']=float(shapely.distance(pts[outside],area).max());count+=int(outside.any(axis=1).sum())
    if min(m['no_at_fault_collisions'],m['time_to_collision_within_bound'])<1:
        objs=objects(t,k);states=s._states[1];speed=np.hypot(states[:,I.VELOCITY_X],states[:,I.VELOCITY_Y])
        yaw=states[:,I.HEADING];vec=speed[:,None]*np.column_stack((np.cos(yaw),np.sin(yaw)))
        ego=corners[:,None,:,:]+vec[:,None,None,:]*OFFSETS[None,:,None,None]*.1
        for tr,(b,valid) in objs.items():
            g=sat(ego,b);bad=valid&(g<=0)&((speed[:,None]>.05)|(OFFSETS[None,:]==0))
            if bad.any():cost['overlap_'+tr]=float((-g[bad]).max());count+=int(bad.any(axis=1).sum())
        if not any(j.startswith('overlap_') for j in cost):cost['unidentified_conflict']=3.
    if not cost and m['score']<.7:cost['other_score_deficit']=max(0,.7-m['score'])
    return cost,count
def analyze(src,root,t):
    out=src/'continuous-conflicts.json'
    if out.exists():return
    cfg=fixed(src/'batch.json');fresh,meta,_=source_valid(cfg)
    if not fresh:write(out,{'status':'superseded'});return
    scores=fixed(src/'screen-scores.json')['results'];plans=fixed(src/'screen-actions.json')['runs'];prior=submitted(t)
    rank=[]
    for o in cfg['options']:
        k=o['key'];v=scores[k]
        if o['text'] in prior or not v['safe'] or v['accepted'] or ('action' in o and o['action'] not in meta.get('actions',[])):continue
        counts=0;costs={};worst=0
        for seed,m in v['scores'].items():
            if m['score']>=.7:continue
            geom,n=features(t,seed,plans[k][seed],m);costs[seed]=geom;counts+=n
            worst=max(worst,max(geom.values(),default=0.))
        rank.append((worst,counts,-v['mean'],k,o,costs))
    rank.sort(key=lambda x:x[:4])
    if not rank:write(out,{'status':'no_new_options'});return
    env=DATA/'exact-boundaries'/f'{t}.json'
    old=fixed(env) if env.exists() else {}
    bound=old.get('closest',[{}])[0].get('max_depth_m',0)
    # The exact path can differ at bfloat16 precision. Recheck near the worst boundary, including score-zero texts.
    opts=[q[4] for q in rank[:6] if q[0]<=max(.30,min(.85,bound+.03))]
    dst=root/t/key(str(src))
    if opts:
        write(dst/'batch.json',{'token':t,'source_batch':str(src),'options':opts});(dst/'native-tree').touch()
        write(DATA/'screen-incoming'/f'conflict-{time.time_ns()}-{t}-{dst.name}.json',str(dst))
    write(out,{'status':'ranked','best':[{'key':q[3],'worst_margin_m':q[0],'outside_or_overlap_seed_frames':q[1],'by_seed':q[5]} for q in rank[:5]],
               'screened_options':len(rank),'exact_recheck_count':len(opts)})
def promote(p,done):
    end=p/'promotion.json'
    if end.exists():return
    b=fixed(p/'batch.json');t=b['token'];source=Path(b['source_batch']);fresh,meta,_=source_valid(fixed(source/'batch.json'));r=read(p/'screen-scores.json')['results'];sent=[]
    if fresh and t not in done:
        for o in [o for o in b['options'] if r[o['key']]['accepted']][:3]:
            f=DATA/'conflict-proposals'/t/f'{o["key"]}.json';write(f,dict(token=t,text=o['text'],method='local_conflict_search',parent=str(source),evidence=meta['evidence'],
                strategy='依每粒原冲突对象的投影重叠、实际车体越界深度和持续帧排序，在相同语言意图中复查近边界解。'))
            try:sent.append(submit(t,f))
            except ValueError as e:
                if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
    write(end,{'official_requests':sent,'screened':len(r),'hits':sum(v['accepted'] for v in r.values())})
def main():
    engine();root=DATA/'screen/local-conflict';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,_=acceptance_state();done.update(read(DATA/'accepted-pairs.json'))
        for p in root.glob('*/*/screen-scores.json'):promote(p.parent,done)
        waiting=len(list((DATA/'screen-incoming').glob('conflict-*.json')))
        if waiting<4:
            todo=[]
            for group in ('search','sequence'):
                for f in (DATA/'screen'/group).glob('*/*/promotion.json'):
                    p=f.parent;t=p.parent.name
                    if t in done or (p/'continuous-conflicts.json').exists():continue
                    env=DATA/'response-envelope'/f'{t}.json'
                    if not env.exists():continue
                    h=fixed(env)
                    if h['n_seeds_ever_high']>2:continue
                    prior=list((root/t).glob('*/batch.json'))
                    todo.append((len(prior),h['n_seeds_ever_high']==0,-h['upper_mean'],str(p),t))
            for _,_,_,ps,t in sorted(todo)[:5]:
                analyze(Path(ps),root,t)
        time.sleep(8)
if __name__=='__main__':
    with exclusive(DATA/'conflict-rank.lock',wait=True):main()
