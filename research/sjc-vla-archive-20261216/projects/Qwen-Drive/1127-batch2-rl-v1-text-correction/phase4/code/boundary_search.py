"""Use full-horizon corner penetration and conflict separation to rank screened near misses."""
import sys,time,math,lzma,pickle
import numpy as np
from functools import lru_cache
from state import DATA,WORK3,case,read,write,submit,exclusive
from screen_search import acceptance_state,submitted
from scoring import Scoring
import importlib.util
spec=importlib.util.spec_from_file_location('mapcorners',DATA/'diagnostics-7/map-corners.py')
mapcorners=importlib.util.module_from_spec(spec);spec.loader.exec_module(mapcorners)

@lru_cache(maxsize=1)
def engine():return Scoring()
@lru_cache(maxsize=3)
def geometry(t):
    import shapely
    engine()
    with lzma.open(case(t)['scoring']['cache_v1'],'rb') as f:cache=pickle.load(f)
    area=mapcorners.frozen_area(cache);shapely.prepare(area)
    ttc=WORK3/'ttc'/f'{t}.json'
    return cache,area,read(ttc)['by_seed'] if ttc.exists() else {}

def sat_margin(a,b):
    a=np.asarray(a)[:,:2];b=np.asarray(b)[:,:2]
    edges=np.concatenate([np.roll(a,-1,axis=0)-a,np.roll(b,-1,axis=0)-b])
    norms=np.linalg.norm(edges,axis=1); edges=edges[norms>1e-6]/norms[norms>1e-6,None]
    normals=np.column_stack((-edges[:,1],edges[:,0]))
    av=a@normals.T;bv=b@normals.T
    gaps=np.maximum(av.min(0)-bv.max(0),bv.min(0)-av.max(0))
    return float(np.max(gaps))

def margin(t,seed,plan,reported):
    eng=engine();cache,area,diagnosis=geometry(t)
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex as I
    import shapely
    m=pdm_score(cache,Trajectory(np.asarray(plan),TrajectorySampling(num_poses=8,interval_length=.5)),eng.sampling,eng.simulator,eng.scorer)
    assert abs(m.score-reported['score'])<1e-8
    scorer=eng.scorer; coords=scorer._ego_coords[1,:,:4,:]; risk={}
    if m.drivable_area_compliance<1:
        points=shapely.points(coords); outside=~shapely.covers(area,points)
        if outside.any():risk['DAC']=float(np.max(shapely.distance(area,points[outside])))
    if m.no_at_fault_collisions<1:
        collision=scorer.time_to_at_fault_collision(1)
        if np.isfinite(collision):
            step=int(round(collision*10));obs=cache.observation[step]
            for idx in obs.query(scorer._ego_polygons[1,step],predicate='intersects'):
                key=obs.tokens[idx]
                if key in cache.observation.collided_track_ids or cache.observation.red_light_token in key:continue
                risk['NC']=max(risk.get('NC',0.),-sat_margin(coords[step],np.asarray(obs[key].exterior.coords)[:-1]))
    if m.time_to_collision_within_bound<1:
        # Re-evaluate the first actual TTC time against publicly inspectable baseline target identities.
        # Other targets can occur, so missing overlap is recorded as unknown.
        base=diagnosis.get(seed,{}).get('simulation',{}).get('events',[])
        tracks={e['track_token'] for e in base}
        first=scorer.time_to_ttc_infraction(1)
        if tracks and np.isfinite(first):
            step=int(round(10*first));state=scorer._states[1,step]
            vel=math.hypot(state[I.VELOCITY_X],state[I.VELOCITY_Y])
            vec=np.array([math.cos(state[I.HEADING]),math.sin(state[I.HEADING])])*vel
            for delta in [0,3,6,9]:
                ob=cache.observation[step+delta]
                for tr in tracks:
                    if tr not in ob.tokens:continue
                    g=sat_margin(coords[step]+vec*(delta*.1),np.asarray(ob[tr].exterior.coords)[:-1])
                    if g<=1e-6:risk['TTC_first_overlap']=max(risk.get('TTC_first_overlap',0.),max(0,-g))
    return risk

def process(folder,done,roster):
    end=folder/'margin-ranking.json'
    if end.exists() or not (folder/'promotion.json').is_file():return
    cfg=read(folder/'batch.json');t=cfg['token']
    if t in done:write(end,{'status':'already_accepted_or_awaiting_audit'});return
    sequence=folder.parent.parent.name=='sequence'
    src=DATA/('sequences' if sequence else 'cards')/f'{t}.json'
    meta=read(src)
    if sequence:
        from screen_search import key
        import json
        if key(json.dumps(meta,ensure_ascii=False,sort_keys=True))!=cfg['sequence_sha']:write(end,{'status':'revised_action_specification'});return
    elif cfg['fact']!=meta['fact']:write(end,{'status':'revised_fact'});return
    metrics=read(folder/'screen-scores.json')['results'];actions=read(folder/'screen-actions.json')['runs'];used=submitted(t)
    ranks=[]
    for o in cfg['options']:
        text=o['text'];k=o['key'];v=metrics[k]
        if text in used or not v['safe'] or v['accepted'] or (not sequence and o['action'] not in meta['actions']):continue
        if v['above70']<1 or v['mean']<.56:continue
        bad=[s for s,m in v['scores'].items() if m['score']<.7]
        distances={s:margin(t,s,actions[k][s],v['scores'][s]) for s in bad}
        if not all(distances.values()):continue
        worst=max(max(d.values()) for d in distances.values())
        ranks.append((worst,-v['above70'],-v['mean'],k,o,distances))
    ranks.sort(key=lambda x:x[:4])
    promoted=[]
    for w,_,_,k,o,dist in ranks[:2]:
        if w>.25:continue
        p=DATA/'boundary-proposals'/t/f'{k}.json'
        write(p,dict(token=t,text=o['text'],evidence=meta['evidence'],parent=str(folder),method='boundary_ranked',strategy=f'近阈值候选按全时域越界深度或原冲突框投影重叠度排名，近似回放最差局部值 {w:.3f} m，再以原噪声正式重放。',diagnostic=dist))
        try:promoted.append(submit(t,p))
        except ValueError as exc:
            if 'duplicate' not in str(exc) and 'target reached' not in str(exc):raise
    write(end,{'status':'ranked','checked':len(ranks),'official_requests':promoted,'candidates':[dict(key=v[3],penetration_m=v[0],metrics=v[5]) for v in ranks]})
if __name__=='__main__':
    # Initialize the official v1 runtime before addressing simulator-dependent modules.
    engine()
    roster=read(DATA/'roster.json')
    with exclusive(DATA/'boundary-search.lock',wait=True):
        while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
            done,_=acceptance_state()
            for group in ('search','sequence'):
                for f in (DATA/'screen'/group).glob('*/*/promotion.json'):process(f.parent,done,roster)
            time.sleep(10)
