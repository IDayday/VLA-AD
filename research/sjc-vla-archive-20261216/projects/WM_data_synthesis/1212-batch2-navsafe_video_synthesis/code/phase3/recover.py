"""Search for second choices when the original winner failed the horizon-end check."""
from common import *
import solve,planner
from select3 import terminal_exclusion,quality
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
import argparse,sys,time,traceback
OUT=ROOT/'recovery'
base_replay=planner.replay

def replay(h,case,scene_data,signal,poses,info):
    failed,gap=base_replay(h,case,scene_data,signal,poses,info)
    if failed:return failed,gap
    label=poses[::2]
    v=np.linalg.norm(np.diff(label[:,:2],axis=0),axis=1)*10.
    resumed=min(v[:-3])<.2 and v[-2:].mean()>.15
    reason=terminal_exclusion(dict(case,poses_local=label,selected={'family':'resume' if resumed else 'other'}))
    return reason,gap

def run(batch):
    planner.replay=replay
    out=[]
    for c in batch:
        try:
            chosen,meta=solve.evaluate(c)
            if chosen:
                error=quality(chosen)
                if error:chosen=None;meta['reason']=error
            out.append(dict(key=c['sample_id'],accepted=chosen,report=meta))
        except (KeyError,RuntimeError,AssertionError,ValueError,OSError) as err:
            out.append(dict(key=c['sample_id'],accepted=None,report={'reason':str(err)[:150],'trace':traceback.format_exc()[-250:]}))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    sig={x.name:digest(x) for x in [Path(__file__),Path(planner.__file__),Path(solve.__file__),Path(__file__).with_name('select3.py')]}
    selected={r['sample_id'] for r in lines(ROOT/'picked/edits.jsonl')}
    original={r['sample_id']:r for r in lines(ROOT/'edited-inputs.jsonl')}
    cases=[];counts=Counter()
    for r in lines(ROOT/'experts/accepted.jsonl'):
        key=r['sample_id'];code=r['event']['kind']
        if key in selected or code in ('I-3','I-2','I-1','C-7'):continue
        if quality(r) not in ('terminal_braking_margin','restart_into_blockage'):continue
        counts[code]+=1;cases.append(original[key])
    cases.sort(key=lambda r:(r['map'],r['log'],r['t0_us']))
    config=dict(scripts=sig,ordered=[c['sample_id'] for c in cases],counts=counts)
    if (OUT/'config.json').exists() and read(OUT/'config.json')!=config:raise ValueError('Rerun settings differ')
    save_json(OUT/'config.json',config)
    print('SECOND_CHOICE',len(cases),counts,flush=True)
    todo=[(k,cases[k:k+6]) for k in range(0,len(cases),6) if not (OUT/f'part-{k:04d}.json').exists()]
    with ProcessPoolExecutor(a.workers) as pool:
        for (k,batch),done in zip(todo,pool.map(run,[b for k,b in todo]),strict=True):
            save_json(OUT/f'part-{k:04d}.json',done)
            print('FALLBACK',k+len(batch),len(cases),sum(r['accepted'] is not None for r in done),flush=True)
    allrows=[r for f in sorted(OUT.glob('part-*.json')) for r in read(f)]
    if [r['key'] for r in allrows]!=config['ordered']:raise ValueError('Incomplete fallback')
    good=[r['accepted'] for r in allrows if r['accepted']]
    emit(OUT/'accepted.jsonl',good)
    report=dict(probed=len(cases),accepted=len(good),by_code=Counter(r['event']['kind'] for r in good),
        rejected=Counter(r['report'].get('reason','unknown') for r in allrows if not r['accepted']),
        stopped=sum(r['selected']['end_mps']<.5 for r in good))
    save_json(OUT/'summary.json',report)
    print('RECOVERED',report,flush=True)
if __name__=='__main__':main()
