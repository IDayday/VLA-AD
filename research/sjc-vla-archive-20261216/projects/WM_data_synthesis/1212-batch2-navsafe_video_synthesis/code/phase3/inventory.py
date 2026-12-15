"""Build source-role candidates and audit frozen decisions. Never use evaluation logs as inputs."""
from common import *
from collections import defaultdict
from itertools import chain
import numpy as np
import shapely
from concurrent.futures import ThreadPoolExecutor
from prepare_inputs import visible_exposures

def stats(poses):
    p=np.array(poses)
    d=np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)
    return dict(length=float(d.sum()),end_speed=float(d[-5:].sum()/.5),
                turn=float(np.rad2deg(np.unwrap(p[:,2])[-1]-p[0,2])),stopped=bool(d[-5:].sum()<.25))

def role(code,c,ctx):
    k=GROUP[code]
    if k==4:return 'real_first'
    if code=='V-8':return 'replace_conflicting_navigation'
    if k<3:return 'replan'
    if ctx is None:return 'replace_source'
    tags=' '.join(c['tags'])
    if code=='C-2':ok=ctx['junction'] and ctx['turn_deg']>32 and ('starting_left_turn' in tags or c['command']==0)
    elif code=='C-5':ok=ctx['junction'] and abs(ctx['turn_deg'])>24
    elif code=='C-4':ok=ctx['active_vehicles']>=4
    elif code=='V-1':ok=bool('traffic_light' in tags or 'stop_sign' in tags)
    elif code=='V-2':ok=ctx['junction'] and ('unprotected' in tags or 'all_way_stop' in tags or 'yield' in tags)
    elif code=='V-9':ok=ctx['junction'] and (ctx['front'] or ctx['active_vehicles']>=3)
    elif code=='C-8':ok='on_carpark' in tags
    else:ok=False
    if ok:return 'replan'
    if code in ('V-10','V-3'):return 'replace_actor_role'
    return 'replace_source'

def audit(pair):
    c,ctx=pair
    code=c['event']['kind']
    status=role(code,c,ctx)
    raw=stats(c['original_poses_local']);final=stats(c['poses_local'])
    line=shapely.LineString(np.array(c['original_poses_local'])[:,:2])
    deviation=float(shapely.distance(shapely.points(np.array(c['poses_local'])[:,:2]),line).max())
    views={cam:read(TASK/'data/staged'/c['sample_id']/(cam+'.json'))['projection_xyxy'] for cam in c['proposed_render_views']}
    visibility=visible_exposures(views,max_overlap=.35 if code=='C-4' else .6)
    if min(visibility)<2:status='replace_visibility'
    return dict(sample_id=c['sample_id'],token=c['token'],category=code,group=GROUP[code],action=status,
                source=raw,prior=final,proposal=c['event']['choice'],max_path_gap_m=deviation,
                actor_exposures=visibility.tolist(),actual_roles=ctx['roles'] if ctx else [])

def contexts():
    for file in sorted((ROOT/'roles').glob('*.jsonl')):yield from lines(file)

def summarize(rows):
    return dict(n=len(rows),raw_stop=sum(r['source']['stopped'] for r in rows),
                prior_stop=sum(r['prior']['stopped'] for r in rows),
                induced_stop=sum(r['prior']['stopped'] and not r['source']['stopped'] for r in rows),
                prior_half_distance=sum(r['prior']['length']<r['source']['length']*.5 for r in rows),
                over_20cm=sum(r['max_path_gap_m']>.20 for r in rows),
                median_distance_m={k:float(np.median([r[k]['length'] for r in rows])) for k in ('source','prior')},
                over_30deg={k:sum(abs(r[k]['turn'])>30 for r in rows) for k in ('source','prior')},
                actions=Counter(r['action'] for r in rows),modes=Counter(r['proposal'] for r in rows))

def main():
    previous=read(SOURCE)
    tokens={r['token'] for r in previous}
    features={r['token']:r for r in contexts() if r['token'] in tokens}
    print('ROLE_MATCH',len(features),flush=True)
    with ThreadPoolExecutor(6) as pool:
        rows=list(pool.map(audit,[(r,features.get(r['token'])) for r in previous]))
    emit(REC/'audit-7000.jsonl',rows)
    save_json(REC/'audit-7000.json',dict(overall=summarize(rows),categories={c:summarize([r for r in rows if r['category']==c]) for c in ORDER}))
    keep=[dict(c,reused_geometry=True,stage3_source='prior_edit') for c,r in zip(previous,rows,strict=True) if r['action']=='replan']
    emit(ROOT/'reuse.jsonl',keep)
    print('AUDITED',summarize(rows),flush=True)

if __name__=='__main__':main()
