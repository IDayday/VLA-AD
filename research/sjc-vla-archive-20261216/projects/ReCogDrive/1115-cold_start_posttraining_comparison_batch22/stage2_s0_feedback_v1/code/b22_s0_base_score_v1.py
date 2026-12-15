"""Actually simulate only the newly generated Base S0; bounded CPU futures."""
from b21_common_v1 import *
import argparse,concurrent.futures,multiprocessing,pickle,lzma,resource


def initialize(scope):
    from b21_native_setup_v1 import native_setup
    native_setup('S0_Base_scoring/'+scope+'/'+str(os.getpid()),'v2')
    import numpy as np
    import b13_v2_metric as metric
    metric.initialize()
    global META,CASES,LOOKUP,PATHS,OPENED,SCOPE
    META=read(NV/'resources/DATA.json')
    CASES=read(W/'1113-minimal_repair_workflow_cost_batch21/resources/PHYSICAL_INPUTS_V1.json')
    CASES=read(CASES['cases']['path'])['cases'];SCOPE=scope;OPENED={};LOOKUP={};PATHS=[]
    if scope=='formal':
        d=read(ROOT/'shared_prefix/raw_v2/COMPLETE.json');PATHS=d['shards']
        mapping=np.load(d['mapping'],mmap_mode='r')
        LOOKUP={i:tuple(map(int,mapping[i])) for i in META['indices']['TRAIN']}
    else:
        for p in sorted((ROOT/'engineering/minimal_prefix_DSW_v1/shard000').glob('rank*/COMPLETE.json')):
            d=read(p);slot=len(PATHS);PATHS.append(str(p.parent))
            LOOKUP.update({i:(slot,j) for j,i in enumerate(d['indices'])})


def one(index):
    import numpy as np
    import b13_v2_metric as metric
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    row=CASES[index];token=row['token'];out=ROOT/'shared_prefix/Base_S0'/SCOPE/'TRAIN'/token
    if (out/'COMPLETE.json').exists():
        d=read(out/'COMPLETE.json');assert d['index']==index and d['noises']==1
        return dict(index=index,new_scoring=False,CPU_seconds=0.)
    start=time.perf_counter();cpu=time.process_time();slot,offset=LOOKUP[index]
    if slot not in OPENED:OPENED[slot]=np.load(Path(PATHS[slot])/'trajectories.npy',mmap_mode='r')
    plans=OPENED[slot][offset];assert plans.shape==(1,8,3) and np.isfinite(plans).all()
    with lzma.open(row['cache'],'rb') as stream:cache=pickle.load(stream)
    value,states=pdm_score(cache,Trajectory(plans[0].astype(np.float32)),metric.SAMPLING,metric.SIM,metric.SCORER,metric.TRAFFIC)
    record=value.iloc[0].to_dict();record.update(token=token,log_name=cache.log_name,
        frame_type=cache.scene_type,start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=states)
    assert np.isfinite(states).all()
    error=None
    if SCOPE!='formal':
        expected=metric.raw('TRAIN',token)[0]
        error=max(float(abs(np.asarray(record[k])-np.asarray(expected[k])).max()) for k in
            ['ego_simulated_states','weighted_metrics','weighted_metrics_array','multiplicative_metrics_prod'])
        assert error<1e-10,(index,error)
    out.mkdir(parents=True,exist_ok=True);path=out/'RAW.pkl'
    with path.open('xb') as f:pickle.dump([record],f,protocol=4)
    save(out/'COMPLETE.json',dict(status='COMPLETE_B22_S0_ACTUALLY_SIMULATED_BASE',time=stamp(),index=index,
        token=token,raw=ref(path),cache=row['cache'],noises=1,actual_noise_indices=[0],
        actual_pdm_score_calls=1,CPU_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-start,
        engineering_reference_error=error,no_previous_multinoise_labels_used_in_production=True))
    return dict(index=index,new_scoring=True,CPU_seconds=time.process_time()-cpu)


def main(a):
    data=read(NV/'resources/DATA.json');ids=data['indices']['TRAIN']
    if a.scope=='DSW':ids=ids[:4]
    ids=ids[a.shard::a.shards]
    folder=ROOT/'shared_prefix/Base_S0'/a.scope/'shards'/f'shard{a.shard:03d}'
    assert not (folder/'COMPLETE.json').exists();start=time.perf_counter();rows=[];todo=iter(ids)
    with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),
            initializer=initialize,initargs=(a.scope,)) as pool:
        pending={pool.submit(one,i):i for i in [next(todo,None) for _ in range(min(2*a.workers,len(ids)))] if i is not None}
        last=time.monotonic()
        while pending:
            done,_=concurrent.futures.wait(pending,timeout=30,return_when=concurrent.futures.FIRST_COMPLETED)
            if done:last=time.monotonic()
            assert time.monotonic()-last<600,'no_completed_S0_Base_case_for_ten_minutes'
            for f in done:
                i=pending.pop(f);result=f.result();assert result['index']==i;rows.append(result)
                nxt=next(todo,None)
                if nxt is not None:pending[pool.submit(one,nxt)]=nxt
            save(folder/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(ids),bounded_pending=len(pending)),replace=True)
            progress(len(rows),len(ids),'B22_S0_Base_official_scoring')
    assert sorted(x['index'] for x in rows)==sorted(ids)
    save(folder/'COMPLETE.json',dict(status='COMPLETE_B22_S0_BASE_SCORING_SHARD',time=stamp(),scope=a.scope,
        indices=ids,scenes=len(ids),noises=1,actual_new_pdm_calls=sum(x['new_scoring'] for x in rows),
        wall_seconds=time.perf_counter()-start,workers=a.workers,
        measured_case_CPU_seconds=sum(x['CPU_seconds'] for x in rows),
        parent_and_reaped_children_CPU_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime+
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
        source_new_S0_prefix=True,no_five_noise_simulation=True))
    print('B22_S0_BASE_SCORING_SHARD_COMPLETE',a.scope,a.shard,len(ids),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',choices=['DSW','formal'],default='DSW')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--workers',type=int,default=13)
    main(p.parse_args())
