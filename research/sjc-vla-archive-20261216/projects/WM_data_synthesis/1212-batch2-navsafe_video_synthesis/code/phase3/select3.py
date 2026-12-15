"""Prioritize verified driving behaviour, preserving observed task diversity."""
import argparse
from collections import defaultdict
from bisect import insort
from common import *
from deficit_windows import nearest
from source_spacing import case_spacing
from planner import HARD
from plan_expert import ego_boxes,footprints
from event_motion import actor_pose
import shapely
import numpy as np

def terminal_exclusion(row):
    """Stress-test the cropped end of a label, never append these poses to training."""
    if not row['actors']:return None
    m=row['selected']
    poses=np.asarray(row['poses_local'])
    v=np.linalg.norm(poses[-1,:2]-poses[-3,:2])/.2
    if v<.15:return None
    end=poses[-1]
    # 0.3s at terminal speed, then 3 m/s² braking, capped at 1.6s of extrapolation.
    t=np.arange(0.,1.601,.05)
    brake=np.minimum(np.maximum(0.,t-.3),v/3.)
    ds=v*np.minimum(t,.3)+v*brake-1.5*brake**2
    curv=np.clip(np.diff(np.unwrap(poses[-4:,2])).sum()/max(.5,v*.3),-.18,.18)
    a=end[2]+ds*curv/2.
    path=np.c_[end[0]+ds*np.cos(a),end[1]+ds*np.sin(a),end[2]+ds*curv]
    boxes=ego_boxes(path)
    for actor in row['actors']:
        last=actor_pose(actor,np.array([6.1,6.4]))
        vel=(last[1,:2]-last[0,:2])/.3
        predicted=np.repeat(last[1:2],len(t),axis=0)
        predicted[:,:2]+=t[:,None]*vel
        other=footprints(predicted,*actor['size'][:2])
        gaps=shapely.distance(boxes,other)
        if gaps.min()<.3 and gaps.min()<gaps[0]-.05:return 'terminal_braking_margin'
        if m['family']=='resume' and np.linalg.norm(vel)<.35 and gaps[0]<5.:
            s=np.linspace(0.,8.,41)
            probe=ego_boxes(np.c_[end[0]+s*np.cos(end[2]),end[1]+s*np.sin(end[2]),np.full_like(s,end[2])])
            if np.any(shapely.intersects(probe,other[0])):return 'restart_into_blockage'
    return None

def quality(row):
    c=row['event']['kind'];m=row['selected'];raw=np.array(row['original_poses_local'])
    turn=np.rad2deg(np.unwrap(raw[:,2])[-1]-raw[0,2])
    base=np.linalg.norm(np.diff(raw[:,:2],axis=0),axis=1).sum()
    if not all(m['native_metrics'].get(k)==1 for k in HARD):return 'native'
    if m['peak_accel_mps2']>4.251 or m['peak_jerk_mps3']>9.001:return 'comfort'
    if c=='C-2' and (turn<30 or row['command']!=0):return 'left_turn_required'
    if c in ('C-2','C-5','V-8','V-2') and abs(turn)>32 and row['command']!=(0 if turn>0 else 2):return 'turn_instruction'
    if c=='V-8' and abs(m['turn_deg'])<25:return 'restriction_lost_turn'
    if c in ('V-3','V-10') and m['progress_m']<.36*base:return 'entry_lost'
    if c=='V-6' and m['end_mps']<.5 and row['event'].get('lead_after_mps',0)>1.5:return 'stopped_despite_moving_lead'
    if c=='C-8' and 'on_carpark' not in row['tags']:return 'parking_task'
    if m.get('maneuver'):
        x=m['maneuver']
        if row.get('original_min_edit_gap_m',0)>.75:return 'gratuitous_deviation'
        if m['min_edit_margin_m']<.55 or m['native_metrics']['pdm_score']<.63:return 'weak_lateral'
        if not x.get('rejoined') and not x.get('target_lane'):return 'unfinished_nudge'
    return terminal_exclusion(row)

def utility(row):
    m=row['selected'];src=row['stage3_source']
    progress=min(1.,m['progress_m']/max(.1,row['progress_m']))
    turn=abs(m['turn_deg'])>=30
    fam=m['family']
    score=1.25*m['native_metrics']['pdm_score']+.45*progress
    score+=.48*turn+.40*(fam in ('headway','recover','resume','start'))+.2*(src=='new_edit')
    if m.get('maneuver'):score+=.9+(.75 if m['maneuver']['rejoined'] else 0.)
    return score

def pick(rows,blocked=()):
    by=defaultdict(list)
    hist=Counter();seen=set()
    excluded=set(blocked)
    demo=read(ROOT/'demo/selected.json')[0]['sample_id']
    for row in rows:
        key=row['sample_id']
        if key==demo or key in excluded:hist['held_out_or_rejected']+=1;continue
        if key in seen:raise ValueError('duplicate edit')
        seen.add(key)
        status=quality(row)
        if status:hist[status]+=1;continue
        code=row['event']['kind']
        by[code].append(row)
    limits={'I-3':375,'I-2':350,'I-1':240,'R-1':310,'C-2':305,'C-5':275,'V-8':220}
    bins=defaultdict(list)
    for c,group in by.items():
        for x in group:bins[c,x['map']].append(x)
    # Round robin across cities in each class. First pass selects a 4s independent subset.
    queues={}
    from itertools import zip_longest
    for c in by:
        parts=[sorted(v,key=utility,reverse=True) for (code,_),v in bins.items() if code==c]
        queues[c]=[r for batch in zip_longest(*parts) for r in batch if r]
    times=defaultdict(list);same=defaultdict(list)
    got=defaultdict(list);used=set()
    templates=Counter()
    def take(gap,cap):
        deferred=defaultdict(list)
        for level in zip_longest(*[queues.get(c,[]) for c in ORDER]):
            for r in level:
                if r is None or r['token'] in used:continue
                if len(used)>=4200:return
                c=r['event']['kind']
                t=r['t0_us'];s=r['session']
                template=(c,r['event'].get('road_feature'))
                if template==('C-7','temporary_single_width_meeting') and templates[template]>=90:
                    hist['repeated_blocked_meeting']+=1
                    continue
                if nearest(same[s,c],t)<7e6:continue
                if len(got[c])>=cap.get(c,300) or nearest(times[s],t)<gap:
                    deferred[c].append(r);continue
                got[c].append(dict(r,allocation_spacing_us=gap))
                templates[template]+=1
                used.add(r['token']);insort(times[s],t);insort(same[s,c],t)
        queues.clear();queues.update(deferred)
    take(4000000,limits)
    take(4000000,{c:425 for c in ORDER})
    take(2000000,{c:425 for c in ORDER})
    result=[r for c in ORDER for r in got[c]]
    return result,hist

def report(rows):
    def stat(group):
        if not group:return dict(count=0)
        chosen=[r['selected'] for r in group]
        return dict(count=len(group),sources=Counter(r['stage3_source'] for r in group),
            modes=Counter(m['family'] for m in chosen),stopped=sum(m['end_mps']<.5 for m in chosen),
            net_turns=sum(abs(m['turn_deg'])>=30 for m in chosen),lateral=sum(bool(m.get('maneuver')) for m in chosen),
            returned=sum(bool(m.get('maneuver',{}) and m['maneuver']['rejoined']) for m in chosen),
            median_progress=float(np.median([m['progress_m'] for m in chosen])),
            median_native=float(np.median([m['native_metrics']['pdm_score'] for m in chosen])))
    by={code:stat([r for r in rows if r['event']['kind']==code]) for code in ORDER}
    return dict(overall=stat(rows),categories=by,groups=Counter(GROUP[r['event']['kind']] for r in rows),
                cities=Counter(r['map'] for r in rows),intervals=Counter(r['allocation_spacing_us'] for r in rows))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='selection');p.add_argument('--exclude',type=Path)
    args=p.parse_args()
    dest=ROOT/args.out;dest.mkdir(exist_ok=True,parents=True)
    rows=list(lines(ROOT/'experts/accepted.jsonl'))
    for file in sorted((ROOT/'clearance').glob('*.jsonl')):
        rows.extend(lines(file))
    reject=[] if not args.exclude else read(args.exclude)
    chosen,dropped=pick(rows,reject)
    exceptions=case_spacing(chosen)
    blocked_sessions=banned()
    if any(r['session'] in blocked_sessions for r in chosen):raise ValueError('Evaluation data leakage')
    emit(dest/'edits.jsonl',chosen)
    paired=[r for r in chosen if r['stage3_source']=='prior_edit']
    past={r['sample_id']:r for r in lines(REC/'audit-7000.jsonl')}
    summary=report(chosen)
    old=[past[r['sample_id']]['prior'] for r in paired]
    summary.update(pool=len(rows),pairs_under_4s=len(exceptions),rejections=dropped,
        matched=dict(n=len(paired),earlier_stopped=sum(r['stopped'] for r in old),
                     earlier_turns=sum(abs(r['turn'])>=30 for r in old),new=report(paired)['overall']))
    save_json(dest/'selection.json',summary)
    print(summary['overall'],summary['matched'],flush=True)
if __name__=='__main__':main()
