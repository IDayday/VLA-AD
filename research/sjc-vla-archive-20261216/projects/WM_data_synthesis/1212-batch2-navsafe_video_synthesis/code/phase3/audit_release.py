"""Recompute label outcomes directly from 65 saved poses, on matched edits and per category."""
from common import *
from inventory import stats
from collections import defaultdict
import numpy as np
import shapely,csv

def audit(r,old,weights,bank):
    key=r['sample_id']
    label=stats(r['poses_local'])
    human=stats(r['original_poses_local'])
    old_stats=old[key]['prior'] if r['stage3_source']=='prior_edit' else None
    path=shapely.LineString(np.array(r['original_poses_local'])[:,:2])
    gap=float(shapely.distance(shapely.points(np.array(r['poses_local'])[:,:2]),path).max())
    m=r['selected']
    d=m['native_metrics']
    maneuver=m.get('maneuver') or {}
    if r['event']['kind']=='C-2' and (r['command']!=0 or human['turn']<=30):raise ValueError(key)
    return dict(id=key,source=r['stage3_source'],city=r['map'],session=r['session'],code=r['event']['kind'],
                weight=weights[key],wm=bool(r['actors']),method=m['family'],prior=old_stats,now=label,human=human,
                deviation=gap,offset=abs(maneuver.get('offset_m',0.)),rejoined=maneuver.get('rejoined',False),
                min_gap=m['min_edit_margin_m'],keeper=d['lane_keeping'],score=d['pdm_score'],comfort=d['history_comfort'],
                template=r['event'].get('road_feature') or r['event'].get('choice'),
                references=list(bank.get(key,{}).values()),actors=[a.get('ref') for a in r['actors']])

def describe(rows):
    if not rows:return dict(n=0)
    def motion(group,mode):
        data=[x[mode] for x in group]
        return dict(stops=sum(d['stopped'] for d in data),turns=sum(abs(d['turn'])>30 for d in data),
                    median_m=float(np.median([d['length'] for d in data])),
                    shortened_by_half=sum(d['length']<r['human']['length']*.5 for d,r in zip(data,group)))
    edited=[r for r in rows if r['wm']]
    curved=[r for r in rows if r['offset']>0]
    paired=[r for r in rows if r['prior']]
    matches={}
    if paired:
        matches=dict(n=len(paired),prior=motion(paired,'prior'),new=motion(paired,'now'),
            stopped_to_motion=sum(r['prior']['stopped'] and not r['now']['stopped'] for r in paired),
            motion_to_stopped=sum(not r['prior']['stopped'] and r['now']['stopped'] for r in paired))
    sessions=Counter(r['session'] for r in rows)
    return dict(n=len(rows),planned_mass=sum(r['weight'] for r in rows),sources=Counter(r['source'] for r in rows),
                edits=len(edited),cities=Counter(r['city'] for r in rows),sessions=len(sessions),
                max_per_session=max(sessions.values()),human=motion(rows,'human'),new=motion(rows,'now'),
                paired=matches,over_20cm=sum(r['deviation']>.20 for r in rows),lateral=len(curved),
                rejoined=sum(r['rejoined'] for r in curved),over_2_5m=sum(r['offset']>=2.5 for r in curved),
                lateral_margin_min=min((r['min_gap'] for r in curved),default=None),
                lateral_lane_soft_penalty=sum(r['keeper']<1. for r in curved),
                native_lane_soft_penalty=sum(r['keeper']<1. for r in rows),history_comfort_penalty=sum(r['comfort']<1. for r in rows),
                methods=Counter(r['method'] for r in rows),templates=Counter(r['template'] for r in edited),
                references=Counter(item for r in edited for item in r['references']))

def main():
    base=ROOT/'release'
    old={r['sample_id']:r for r in lines(REC/'audit-7000.jsonl')}
    freq={s['sample_id']:s['mass'] for s in lines(base/'sampling-pool.jsonl')}
    bank=read(ROOT/read(base/'preparation.json')['render_folder']/'combined/appearance-assignments.json')
    data=[audit(c,old,freq,bank) for c in lines(base/'combined.jsonl')]
    overall=describe(data);edits=describe([r for r in data if r['wm']])
    real=describe([r for r in data if not r['wm']])
    assert len(data)==len(freq) and edits['n']==len(bank)
    by={c:describe([r for r in data if r['code']==c]) for c in ORDER}
    if not all(by[c]['n'] for c in ORDER):raise ValueError('Missing category')
    totals=defaultdict(Counter)
    for r in data:
        for key in ('session','city','code','source'):totals[key][r[key]]+=r['weight']
    peak={k:dict(total=len(v),maximum=v.most_common(1)) for k,v in totals.items()}
    emit(base/'label-audit.jsonl',data)
    save_json(REC/'label-audit.json',dict(scope='Pre-render label audit. Paired numbers use the same insertion, location and time.',
        definitions=dict(stops='last 500 ms average speed < 0.5 m/s',turns='absolute net heading change > 30 degrees',
             lateral='explicit lateral candidate',over_20cm='maximum 2D distance to original polyline > 20 cm',
             planned_mass='added sampling pool only, before visual QA and training'),overall=overall,
        edits=edits,real=real,category=by,concentration=peak))
    with (REC/'categories.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow('排名 二级类别 基线DS 入选总数 待生成 原始实录 真实重标 预计采样占比 末段近停 净转向超过30度 横移避让 避让回归 配对数 旧标签近停 新标签近停'.split())
        for rank in read(RANK)['ranking']:
            c=rank['category'];b=by[c];p=b['paired']
            w.writerow([rank['rank'],c,rank['mean_ds'],b['n'],b['edits'],b['sources']['real'],b['sources']['relabel'],
                 f"{100*b['planned_mass']:.3f}%",b['new']['stops'],b['new']['turns'],b['lateral'],b['rejoined'],
                 p.get('n',0),p.get('prior',{}).get('stops',''),p.get('new',{}).get('stops','')])
    print('PAIRED',edits['paired'])
    print('LABELS',overall['new'],'EDITED',edits['new'],'WEIGHTS',peak)

if __name__=='__main__':main()
