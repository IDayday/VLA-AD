"""Allocate 125 per added event without modifying the earlier 6,000 inputs."""
import argparse,json
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np

from deficit_windows import nearest
from extension_windows import BASE,CODES,ROOT
from geometry import save_json,read_db,NAV
from prepare_inputs import TASK,resolve_staged_id
from rebalance import rebalance
from source_spacing import case_spacing, BACKFILL_GAP_US,CROSS_CATEGORY_GAP_US
from event_motion import actor_pose


@lru_cache(maxsize=4)
def signs(location):
    with read_db(next((NAV/'maps'/location).glob('*/map.gpkg'))) as db:
        return {str(key):limit for key,limit in db.execute('SELECT lane_fid,speed_limit_mps FROM lanes_polygons WHERE speed_limit_mps IS NOT NULL')}


def check_semantics(row):
    event=row['event']
    code=event['kind']
    actor=row['actors'][0]
    if code=='V-5':
        limit=signs(row['map']).get(event['speeding_lane'])
        if not limit or abs(limit-event['posted_mps'])>1e-5:return False
        times=np.arange(-1.5,.001,.1)
        xy=actor_pose(actor,times)[:,:2]
        speeds=np.linalg.norm(np.diff(xy,axis=0),axis=1)*10
        return bool(np.sum(speeds>limit*1.1)>=5)
    if code=='V-6':return 0<event['headway_s']<1.3 and event['lead_after_mps']>0
    if code=='C-1':return event['brake_start_s']<0 and event['lead_after_mps']==0
    if code=='V-9':return ('junction_entry_m' in event or 'cross_lane' in event) and actor['motion']=='static'
    if code=='I-1':return actor['motion']=='static' and actor['category']!='vehicle'
    if code in ('V-7','C-3','V-3'):
        if not event['adjacent_lane'] or abs(event['start_offset_m'])<2.6:return False
        peak=abs(event['peak_offset_m'])
        return (peak<.3 if code=='V-3' else peak>1.4 if code=='C-3' else .6<peak<=1.4)
    return False


def main():
    args=argparse.ArgumentParser()
    args.add_argument('output',type=Path)
    args.add_argument('--audit',action='append',type=Path,default=[])
    args.add_argument('--partial',action='store_true')
    args=args.parse_args()
    out=args.output.resolve()
    out.mkdir(exist_ok=True,parents=True)
    old=json.loads((BASE/'scenes-for-training.json').read_text())
    required={r['category']:r['planned_samples'] for r in json.loads((TASK/'inputs/navsafe-ranking-7000.json').read_text())['ranking']}
    if Counter(r['event']['kind'] for r in old)!={code:n for code,n in required.items() if code not in CODES}:
        raise ValueError('Earlier allocation does not match the frozen ranking')
    reserved=defaultdict(list)
    for row in old:reserved[row['session']].append(row['t0_us'])
    for seq in reserved.values():seq.sort()
    rejected=set((TASK/'records/rejected-source-tokens.txt').read_text().split())
    banned={f['sample_id'] for audit in args.audit for f in json.loads(audit.read_text())['failures']}
    pool={c:{} for c in CODES}
    close=set()
    drop=Counter()
    for file in sorted(ROOT.glob('*/native/*.json')):
        if file.stem not in CODES:continue
        for row in json.loads(file.read_text()):
            code=file.stem
            if row['event']['kind']!=code or not row['selected'].get('native_metrics'):raise ValueError(file)
            if row['token'] in rejected or row['sample_id'] in banned:continue
            gap=nearest(reserved[row['session']],row['t0_us'])
            if gap<BACKFILL_GAP_US:continue
            if not check_semantics(row):
                drop[code]+=1
                continue
            if gap<CROSS_CATEGORY_GAP_US:close.add(row['sample_id'])
            pool[code].setdefault(row['token'],{k:v for k,v in row.items() if k not in ('candidates','candidate_poses')})
    candidates={code:list(rows.values()) for code,rows in pool.items()}
    strata=[]
    for code,group in candidates.items():
        for key,cap in [('map',8),('layout',8 if code=='I-1' else 10)]:
            cells=defaultdict(set)
            for r in group:
                name=r[key] if key=='map' else r['event']['road_feature']
                cells[name].add(r['sample_id'])
            for name,ids in cells.items():
                if len(ids)>=3:strata.append((ids,min(len(ids)//3,cap),125))
    chosen,cities,solver=rebalance(candidates,CODES,125,[],set(),close_to_frozen=close,strata=strata)
    delta=[resolve_staged_id(r) for c in CODES for r in chosen[c]]
    combined=old+delta
    if len({r['token'] for r in combined})!=len(combined):raise ValueError('Duplicate training decision')
    gaps=case_spacing(combined)
    counts=Counter(r['event']['kind'] for r in combined)
    passed=counts==required
    stats=dict(status='PASS' if passed else 'PARTIAL',selected=len(combined),by_category=counts,
               candidate_counts={c:len(rows) for c,rows in candidates.items()},semantics_excluded=drop,
               primary_samples=sum(r['allocation_spacing_us']!=BACKFILL_GAP_US for r in combined),
               cross_category_backfill_samples=sum(r['allocation_spacing_us']==BACKFILL_GAP_US for r in combined),
               pairs_under_4s=len(gaps),extension_solver=solver,extension_by_city=cities,
               extension_layouts={c:Counter(r['event']['road_feature'] for r in chosen[c]) for c in CODES})
    print(stats['status'],len(combined),stats['candidate_counts'],{c:counts[c] for c in CODES},flush=True)
    save_json(out/'capacity.json',stats)
    if not passed and not args.partial:return
    save_json(out/'delta.json',delta)
    if passed:
        save_json(out/'selected.spacing.json',gaps)
        save_json(out/'selected.json',combined)
        save_json(out/'selected.summary.json',stats)


if __name__=='__main__':main()
