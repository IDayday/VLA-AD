"""Evaluation-only spatial comparison at matched arclength after warm-up."""
import pickle
import numpy as np
from geometry import NAV
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from common import *

def body(points,angle):
    c,s=np.cos(angle),np.sin(angle)
    return (points-points[:1])@np.array([[c,-s],[s,c]])

def coords(stations,reference,t):
    return np.column_stack([np.interp(t,stations,column) for column in reference.T])

def by_log(job):
    log,items=job
    with (NAV/'test_navsim_logs/test'/f'{log}.pkl').open('rb') as f:frames=pickle.load(f)
    times=np.array([int(r['timestamp']) for r in frames])
    xy=np.array([f['ego2global_translation'][:2] for f in frames])
    w,x,y,z=np.asarray([r['ego2global_rotation'] for r in frames]).T
    yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(z*z+y*y)))
    rows=[]
    for ref,category,folder in items:
        key=ref['token']
        r=read(folder/key/'plan_records.json')
        reason=read(folder/key/'accepted.json')['termination']
        data=r['executed']
        ex=np.array([s['position'][:2]for s in data])
        theta=np.unwrap([s['heading']for s in data])
        t0=ref['t_start_us']
        t=np.array([s['t_s']for s in data])
        src=(times-t0)*1e-6
        obs=dict(token=key,category=category,reason=reason)
        i0=int(r['handoff_frame'])
        if src[0]>.3 or src[-1]<t[i0]+2.:
            rows.append(dict(obs,status='missing_source_window'));continue
        fresh=np.arange(0,min(20.,src[-1])+.0001,.1)
        human=coords(src,xy,fresh)
        htheta=np.interp(fresh,src,yaw)
        warm=np.linalg.norm(body(human[:i0+1],htheta[0])-body(ex[:i0+1],theta[0]),axis=1)
        obs['warmup_alignment_m']=float(max(warm))
        if max(warm)>.6:
            rows.append(dict(obs,status='warmup_mismatch'));continue
        human=body(human[i0:],htheta[i0]); drive=body(ex[i0:],theta[i0])
        arc=lambda a:np.r_[0.,np.linalg.norm(np.diff(a,axis=0),axis=1).cumsum()]
        human_d=arc(human);d=arc(drive)
        if d[-1]<2. or human_d[-1]<d[-1]-.6:
            rows.append(dict(obs,status='unmatched_progress'));continue
        centre=coords(human_d,human,d)
        heading=np.interp(d,human_d,htheta[i0:])-htheta[i0]
        side=(drive-centre)[:,1]*np.cos(heading)-(drive-centre)[:,0]*np.sin(heading)
        error=np.abs(side)
        first=next((j for j in range(len(side)-2) if min(error[j:j+3])>=.8),None)
        obs.update(status='matched',source_turn_deg=float(np.rad2deg(heading[-1])),
                    executed_turn_deg=float(np.rad2deg(theta[-1]-theta[i0])),
                    terminal_lateral_m=float(side[-1]),max_lateral_m=float(max(error)),
                    sustained_08m_lead_s=None if first is None else float(t[-1]-t[first+i0]))
        rows.append(obs)
    return rows

def main():
    rank=read(RANK)
    jobs=defaultdict(list)
    folder=Path(read(rank['official_receipt'])['output'])
    for r in rank['ranking']:
        for ref in r['reference_scenes']:jobs[ref['log']].append((ref,r['category'],folder))
    with ThreadPoolExecutor(4) as pool:
        all_rows=[r for result in pool.map(by_log,jobs.items()) for r in result]
    assert len(all_rows)==280
    emit(REC/'spatial-traces.jsonl',all_rows)
    def stats(rows):
        matched=[r for r in rows if r['status']=='matched']
        return dict(total=len(rows),valid=len(matched),status=Counter(r['status'] for r in rows),
          median_final_absolute_lateral_m=float(np.median([abs(r['terminal_lateral_m']) for r in matched])) if matched else None,
          drift_08m_1s_before_end=sum((r['sustained_08m_lead_s'] or 0)>=1 for r in matched),
          smaller_net_heading_change_gt15=sum(abs(r['source_turn_deg'])-abs(r['executed_turn_deg'])>15 for r in matched))
    result=dict(overall=stats(all_rows),by_reason={k:stats([r for r in all_rows if r['reason']==k]) for k in {r['reason'] for r in all_rows}},
                c2=stats([r for r in all_rows if r['category']=='C-2']),
                caveat='Diagnostic only. Matched distance from handoff, not matched time or a required trajectory. Deviations can be intentional. Only grouped aggregate findings may guide data design.')
    save_json(REC/'spatial-diagnosis.json',result)
    print(result['by_reason']['off_drivable'],result['c2'])
if __name__=='__main__':main()
