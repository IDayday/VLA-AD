"""Independently meter official Base scoring, not treat cached failure labels as free."""
from b21_native_setup_v1 import *
import argparse, concurrent.futures, multiprocessing, pickle, lzma, resource


def initialize(scope):
    native_setup('Base_scoring/'+scope+'/'+str(os.getpid()), 'v2')
    import numpy as np
    import b13_v2_metric as metric
    metric.initialize()
    global META, PREFIX, MAPPING, OPENED, SCOPE, PREFIX_REFERENCE
    META=read(NV/'resources/DATA.json')
    PREFIX_REFERENCE=ref(ROOT/'shared_prefix/raw_v2/COMPLETE.json');PREFIX=read(PREFIX_REFERENCE['path'])
    MAPPING=np.load(PREFIX['mapping'],mmap_mode='r');OPENED={};SCOPE=scope


def one(index):
    import numpy as np
    import b13_v2_metric as metric
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    row=META['rows'][index];token=row['token'];start=time.perf_counter();cpu=time.process_time()
    previous=read(NV/'il_baseline/scores/TRAIN'/token/'COMPLETE.json')
    shard,offset=map(int,MAPPING[index]);assert shard>=0
    if shard not in OPENED:
        OPENED[shard]=np.load(Path(PREFIX['shards'][shard])/'trajectories.npy',mmap_mode='r')
    plans=OPENED[shard][offset]
    cache=pickle.load(lzma.open(previous['cache'],'rb'))
    expected=metric.raw('TRAIN',token);raw=[];maximum=0.
    for noise,plan in enumerate(plans):
        value,states=pdm_score(cache,Trajectory(np.asarray(plan,dtype=np.float32)),metric.SAMPLING,metric.SIM,metric.SCORER,metric.TRAFFIC)
        record=value.iloc[0].to_dict()
        record.update(token=token,log_name=cache.log_name,frame_type=cache.scene_type,
            start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=states)
        for key in ['ego_simulated_states','weighted_metrics','weighted_metrics_array','multiplicative_metrics_prod']:
            a=np.asarray(record[key]);b=np.asarray(expected[noise][key]);error=float(abs(a-b).max())
            assert error<1e-10,(index,noise,key,error);maximum=max(maximum,error)
        raw.append(record)
    folder=ROOT/'shared_prefix'/('Base_scoring_v1' if SCOPE=='formal' else 'Base_scoring_DSW_v1')/'TRAIN'/token
    folder.mkdir(parents=True,exist_ok=False)
    path=folder/'RAW.pkl';path.write_bytes(pickle.dumps(raw,protocol=4))
    save(folder/'COMPLETE.json',dict(status='COMPLETE_B21_INDEPENDENT_FIVE_NOISE_BASE_SCORING',
        time=stamp(),index=index,token=token,raw=ref(path),cache=previous['cache'],scenes=1,noises=5,
        maximum_reference_error=maximum,seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
        original_raw_prefix=PREFIX_REFERENCE,engineering_only=SCOPE!='formal'))
    return dict(index=index,maximum_reference_error=maximum,CPU_seconds=time.process_time()-cpu)


def main(a):
    meta=read(NV/'resources/DATA.json');ids=meta['indices']['TRAIN'][:4] if a.scope=='DSW' else meta['indices']['TRAIN']
    out=ROOT/'shared_prefix'/('Base_scoring_v1' if a.scope=='formal' else 'Base_scoring_DSW_v1')
    assert not (out/'COMPLETE.json').exists();start=time.perf_counter();rows=[]
    with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),
            initializer=initialize,initargs=(a.scope,)) as pool:
        for number,result in enumerate(pool.map(one,ids,chunksize=8),1):
            rows.append(result)
            if number%256==0 or number==len(ids):progress(number,len(ids),'B21_independent_Base_official_scoring')
    assert sorted(x['index'] for x in rows)==sorted(ids)
    save(out/'COMPLETE.json',dict(status='PASS_B21_INDEPENDENT_BASE_CPU_SCORING_COST_AND_PARITY',time=stamp(),
        scope=a.scope,scenes=len(ids),noises=5,workers=a.workers,all_records_recomputed=True,
        maximum_reference_error=max(x['maximum_reference_error'] for x in rows),GPU_count=0,
        wall_seconds=time.perf_counter()-start,CPU_seconds=sum(x['CPU_seconds'] for x in rows),
        parent_and_children_CPU_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime+
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
        actual_execution_can_overlap_GT_replay=True,
        cold_start_dependency='Base scoring and S0 failure identification precede GT optimization in the logical cold-start DAG',
        engineering_only=a.scope!='formal'))
    print('B21_BASE_CPU_SCORING_READY',a.scope,len(ids),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',choices=['DSW','formal'],default='DSW');p.add_argument('--workers',type=int,default=4);main(p.parse_args())
