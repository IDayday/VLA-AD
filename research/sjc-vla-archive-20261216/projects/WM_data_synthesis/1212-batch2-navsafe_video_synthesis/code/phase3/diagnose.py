"""Reproduce the held-out diagnosis from frozen receipts without invoking the simulator."""
from collections import Counter,defaultdict
import numpy as np
from common import *

def freeze():
    paths=[SOURCE,BASE/'camera-edits.jsonl',BASE/'appearance-assignments.json',OLD/'selected.json',OLD/'ready.json',RANK,
           *sorted((OLD/'batch').glob('*.json*')),*sorted((OLD/'smoke').glob('*.json*')),
           *sorted((TASK/'code').glob('*.py')),*sorted((TASK/'code').glob('*.sh'))]
    files={str(path.relative_to(TASK)):digest(path) for path in paths}
    proof=REC/'frozen.json'
    if proof.exists() and read(proof)['sha256']!=files:raise ValueError('Earlier batch changed')
    if not proof.exists():save_json(proof,dict(sha256=files,episodes=7000,submitted=False))
    if files[str(SOURCE.relative_to(TASK))]!=read(BASE/'extension-audit.json')['verified_training_sha256']:raise ValueError('Snapshot mismatch')

def episode(folder,code,item):
    t=item['token']
    p=folder/t
    meta=read(p/'accepted.json')
    m=read(p/'navsafe_metrics.json')
    plans=read(p/'plan_records.json')
    if meta['token']!=t or meta['variant']!='plain' or meta['seed']!=20261121 or abs(meta['driving_score']-item['driving_score'])>1e-6:raise ValueError(t)
    if meta['termination']!=m['termination']['reason']:raise ValueError(t)
    steps={x['frame']:x for x in plans['executed'] if x['frame']>=plans['handoff_frame']}
    end=max(steps)
    dt=plans['sim_dt']
    window=[s for j,s in steps.items() if j>=end-round(2/dt)]
    turn=float(np.ptp(np.unwrap([s['heading'] for s in window]))*180/np.pi)
    errors=[]
    for pred in plans['predictions']:
        k=pred['frame']
        if pred['is_warmup'] or k not in steps or k<end-round(2/dt):continue
        gap=round(.5/dt)
        if k+gap not in steps or len(pred['selected_world'])<=gap:continue
        target=np.array(pred['selected_world'][gap][:2])
        actual=np.array(steps[k+gap]['position'][:2])
        yaw=steps[k]['heading']
        e=actual-target
        errors.append(dict(frame=k,position_m=float(np.linalg.norm(e)),lateral_m=float(abs(e@[-np.sin(yaw),np.cos(yaw)]))))
    return dict(category=code,token=t,DS=meta['driving_score'],termination=meta['termination'],detail=m['termination'].get('detail'),
                end=end,window_s=round(dt*(len(window)-1),3),heading_span_deg=turn,speed_end_mps=steps[end]['speed_mps'],
                max_lateral_05s=max((e['lateral_m'] for e in errors),default=None),checks=errors)
def main():
    freeze()
    rank=read(RANK)
    campaign=read(rank['official_receipt'])
    folder=Path(campaign['output'])
    rows=[episode(folder,r['category'],s) for r in rank['ranking'] for s in r['reference_scenes']]
    assert len({r['token'] for r in rows})==280 and abs(np.mean([r['DS'] for r in rows])-campaign['mean_driving_score'])<1e-8
    loss=sum(100-r['DS'] for r in rows)
    def group(subset):
        valid=[r for r in subset if r['max_lateral_05s'] is not None]
        return dict(n=len(subset),DS=float(np.mean([r['DS'] for r in subset])),
                loss_share_pct=100*sum(100-r['DS'] for r in subset)/loss,
                terminations=Counter(r['termination'] for r in subset),
                full_2s=sum(r['window_s']>=2 for r in subset),heading_span_gt30=sum(r['heading_span_deg']>30 for r in subset),
                matched=len(valid),max_lat_gt_05=sum(r['max_lateral_05s']>.5 for r in valid),
                median_max_lat_m=float(np.median([r['max_lateral_05s'] for r in valid])) if valid else None)
    output=dict(checkpoint=campaign['checkpoint'],seed=campaign['seed'],overall=group(rows),
                ended={k:group([r for r in rows if r['termination']==k]) for k in sorted({r['termination'] for r in rows})},
                categories={c:group([r for r in rows if r['category']==c]) for c in ORDER},
                caveat='Last up to two seconds after handoff. A 0.5 s plan/execution difference also reflects replanning, reference frames and controller effects. End reasons do not identify the initial mistake.')
    emit(REC/'navsafe-280.jsonl',rows)
    save_json(REC/'navsafe-diagnosis.json',output)
    print(output['overall'],flush=True)
if __name__=='__main__':main()
