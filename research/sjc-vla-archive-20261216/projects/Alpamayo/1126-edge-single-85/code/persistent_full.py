"""Run an entire NAVTEST configuration with a resident model per worker and 32 concurrent CPU scorers."""
from collections import defaultdict
from pathlib import Path
import os
import pickle
import sys
import time
import statistics
import numpy as np
import pandas as pd
from checkpoint import TASK,read,save,digest,checked,verify,now
from native_cohorts import REC,SEEDS
from persistent_launch import EXEC,WORK,start
from persistent_bench import telemetry
from persistent_score import StreamScores,CODE
from native_outcomes import produced

BASE='v018-stock-wide'
FINAL='v023-stock-rig-motion'
KEYS=('token','frame_index','raw_path','sensor_root')
def prepare():
    cat=read(REC/'cohorts/nativefull/MANIFEST.json')
    cases=[]
    for f,h in cat['parts'].items():
        p=REC/'cohorts/nativefull'/f;assert digest(p)==h;cases.extend(read(p))
    cases.sort(key=lambda c:(c['log_name'],c['frame_index']))
    assert len(cases)==len({c['token'] for c in cases})==12146 and all(c['endpoint'] for c in cases)
    for f,body in [('full-score-locators.json',cases),('full-observation-locators.json',[{k:c[k] for k in KEYS} for c in cases])]:
        dest=EXEC/f
        if dest.exists():assert read(dest)==body
        else:save(dest,body);dest.chmod(0o444)
def seeds_for(n):
    assert read(REC/'FREEZE.json')['winner']==FINAL and n in (BASE,FINAL)
    return SEEDS[:1] if n==BASE else SEEDS
def adopt(name,preds,seeds):
    if name!=BASE:return 0
    count=0
    full_manifest=digest(EXEC/'full-observation-locators.json')
    for part in sorted((TASK/'work/nativefull'/name).glob('part-*')):
        if not (part/'INFERRED.json').exists():continue
        rc=read(part/'INFERRED.json')
        assert rc['name']==name and rc['seeds']==SEEDS and rc['archive']==digest(checked(name)/'CHECKPOINT.json') and rc['candidate_count']==1
        for f in sorted((part/'predictions').glob('*.json')):
            old=read(f);idx=[old['seeds'].index(s) for s in seeds]
            assert old['archive']==rc['archive'] and old['token']==f.stem and old['manifest']==rc['manifest']
            out=dict(old,manifest=full_manifest,seeds=seeds,
                     plans=[old['plans'][i] for i in idx],frozen_source_sha256=digest(f))
            dest=preds/f.name
            if dest.exists():assert read(dest)==out
            else:save(dest,out)
            count+=1
    return count
def run(name,pilot=False):
    verify(name);seeds=seeds_for(name);bench=read(EXEC/'PERFORMANCE.json')
    lanes=bench['chosen_lanes'];assert lanes in (1,2,4) and bench['status']=='accepted'
    if not pilot:assert read(EXEC/'PIPELINE-VALIDATED.json')['status']=='accepted'
    mode='pipeline-pilot' if pilot else 'full'
    folder=WORK/('pipeline-pilot' if pilot else name);preds=folder/'predictions';preds.mkdir(exist_ok=True,parents=True)
    loc=EXEC/(mode+'-observation-locators.json');cases=read(EXEC/(mode+'-score-locators.json'))
    expected={c['token'] for c in cases};archive=digest(checked(name)/'CHECKPOINT.json')
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(set(devices))==len(devices)==16
    cores=sorted(os.sched_getaffinity(0));assert len(cores)>=160
    gpu_cores=cores[:-32];ranks=len(devices)*lanes
    if pilot:
        # Already completed camera trajectories let the CPU score immediately while GPUs handle the remaining scenes.
        refs={f.stem:f for part in ('part-00','part-01') for f in (TASK/'work/native384'/name/part/'predictions').glob('*.json')}
        for c in cases[:128]:
            f=refs[c['token']];raw=read(f);assert raw['archive']==archive and raw['seeds']==seeds
            save(preds/f.name,dict(raw,manifest=digest_cached(loc),frozen_source_sha256=digest(f)))
        reused=128
    else:reused=adopt(name,preds,seeds)
    opened=time.time()
    scores=StreamScores(cases,folder,preds,archive,seeds,cores[-32:])
    workers=[];samples=[];overlap=False;peak_scores=0
    sys.path.insert(0,str(TASK.parents[1]/'compute-pool'));from poollib.monitor import progress
    try:
        for rank in range(ranks):
            workers.append(start(name,loc,preds,folder/'timings'/f'worker-{rank:02}.json',seeds,rank,ranks,
                                 devices[rank%16],gpu_cores[rank::ranks]))
        while True:
            failed=[(i,p.returncode) for i,p in enumerate(workers) if p.poll() not in (None,0)]
            if failed:raise RuntimeError(f'GPU worker failed: {failed}')
            done={f.name[:-5] for f in os.scandir(preds) if f.name.endswith('.json') and not f.name.startswith('.')}
            assert done<=expected
            scores.advance(done)
            running=sum(p.poll() is None for p in workers)
            overlap |= bool(running and 0<scores.finished and len(done)<len(cases))
            peak_scores=max(peak_scores,scores.finished if running and len(done)<len(cases) else 0)
            snapshots=telemetry()
            samples.append(dict(t=time.time(),complete=len(done),scored_blocks=scores.finished,live_gpu_workers=running,
                    active_score_batches=len(scores.pending),util=np.mean([x[1] for x in snapshots]) if snapshots else None,
                    max_memory_mib=max((x[2] for x in snapshots),default=None)))
            save(folder/'PROGRESS.json',dict(utc=now(),latest=samples[-1],target=len(cases),seed_count=len(seeds)))
            progress(len(done),len(cases),f'{name} native trajectories; {scores.finished} CPU batches scored')
            if not running:
                assert done==expected
                if not scores.ready and not scores.pending:break
            time.sleep(5)
    finally:
        for p in workers:
            if p.poll() is None:p.terminate()
        for p in workers:p.wait()
        scores.close()
    times=[read(folder/'timings'/f'worker-{r:02}.json') for r in range(ranks)]
    assert len({s['device'] for s in times})==16
    assert sum(x['assigned'] for x in times)==len(cases)
    missing={}
    for c in cases:
        o=read(preds/(c['token']+'.json'))
        assert (o['token'],o['archive'],o['manifest'],o['seeds'],o['candidate_count'])==(c['token'],archive,digest_cached(loc),seeds,1)
        _,absent=produced(o,seeds)
        if absent:missing[c['token']]=sorted(absent)
    assert scores.finished==2*((len(cases)+7)//8) and overlap
    events=sorted([(start,1) for _,_,start,_ in scores.spans]+[(end,-1) for _,_,_,end in scores.spans])
    active=concurrent=0
    for _,inc in events:
        active+=inc;concurrent=max(concurrent,active)
    save(folder/'SCORE-WORKERS.json',dict(spans=scores.spans,maximum_actively_scoring=concurrent,
         unique_v1=len({pid for pid,v,_,_ in scores.spans if v==1}),unique_v2=len({pid for pid,v,_,_ in scores.spans if v==2})))
    save(folder/'NATIVE-NO-OUTPUT.json',dict(status='counted',requested=len(cases)*len(seeds),missing=missing,produced=len(cases)*len(seeds)-sum(map(len,missing.values()))))
    save(folder/'TELEMETRY.json',samples)
    save(folder/'COMPUTED.json',dict(status='accepted',utc=now(),name=name,archive=archive,seeds=seeds,scenes=len(cases),
         occupied_elapsed_s=time.time()-opened,lanes=lanes,physical_gpus=16,persistent_processes=ranks,model_loads_this_attempt=ranks,
         cpu_score_processes=32,observed_peak_active_score_processes=concurrent,score_blocks_completed_during_inference=peak_scores,score_and_gpu_overlapped=overlap,scored_blocks=scores.finished,
         already_computed_reference_scenes=reused,native_missing=sum(map(len,missing.values())),telemetry=digest(folder/'TELEMETRY.json')))
from functools import lru_cache
digest_cached=lru_cache(maxsize=8)(digest)

def aggregate(name,v):
    folder=WORK/name;rc=read(folder/'COMPUTED.json');seeds=seeds_for(name)
    assert rc['status']=='accepted' and rc['seeds']==seeds and rc['scenes']==12146
    cases=read(EXEC/'full-score-locators.json');logs={c['token']:c['log_name'] for c in cases}
    sys.path.insert(0,str(CODE));from score import runtime;from contract import WORK as baseline_work
    runtime(v);os.environ['NAVSIM_EXP_ROOT']=str(folder/f'scorer-cache-{v}')
    from aggregate import official_v2
    df=pd.concat((pd.read_pickle(p) for p in sorted((folder/f'scores-v{v}').glob('block-*.pkl'))),ignore_index=True)
    assert len(df)==len(cases)*len(seeds) and not df.duplicated(['seed','token']).any()
    rows=[];ec={}
    for seed in seeds:
        group=df.loc[df.seed==seed].copy()
        assert set(group.token)==set(logs)
        group=(official_v2(group)[0] if v==2 else group).set_index('token')
        original=pd.read_csv(baseline_work/'summary'/f'v{v}/edge-single'/f'TEST-{seed}.csv',dtype={'token':str}).set_index('token').loc[group.index]
        if v==2:
            assert np.array_equal(group.two_frame_extended_comfort.notna(),original.two_frame_extended_comfort.notna())
            ec[seed]=int(group.two_frame_extended_comfort.notna().sum())
        keep=['score','no_at_fault_collisions','drivable_area_compliance','ego_progress','time_to_collision_within_bound']
        group=group[keep].copy();group['log']=pd.Series(logs);group['seed']=seed;group['legacy_original']=original.score
        assert group.score.between(0,1).all() and group.log.notna().all();rows.append(group.reset_index())
    result=pd.concat(rows,ignore_index=True);dest=TASK/'records'/name/'persistent-full';dest.mkdir(parents=True,exist_ok=True)
    csv=dest/f'v{v}-paired.csv';tmp=csv.with_suffix('.tmp');result.to_csv(tmp,index=False);tmp.replace(csv)
    by=result.groupby('seed').score.mean()*100
    save(dest/f'v{v}.json',dict(status='accepted',name=name,archive=rc['archive'],seeds=seeds,score=float(by.mean()),
        by_seed=by.to_dict(),endpoints=len(cases),rows=len(result),csv=digest(csv),extended_comfort_applicable=ec))
def accept(name):
    dest=TASK/'records'/name/'persistent-full';seeds=seeds_for(name)
    agg={str(v):read(dest/f'v{v}.json') for v in (1,2)}
    for v,rr in agg.items():
        assert rr['csv']==digest(dest/f'v{v}-paired.csv') and rr['endpoints']==12146 and rr['seeds']==seeds
    rc=read(WORK/name/'COMPUTED.json')
    save(dest/'ACCEPTED.json',dict(status='accepted',name=name,stage='persistent-full',archive=rc['archive'],scores={v:r['score'] for v,r in agg.items()},
        by_seed={v:r['by_seed'] for v,r in agg.items()},seeds=seeds,endpoints=12146,logs=136,sessions=44,rows_per_protocol=12146*len(seeds),
        physical_gpus=16,performance_receipt=digest(WORK/name/'COMPUTED.json'),manifest=digest(EXEC/'full-observation-locators.json')))
if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='prepare':prepare()
    elif op=='run':run(*args)
    elif op=='aggregate':aggregate(args[0],int(args[1]))
    elif op=='accept':accept(*args)
