"""Native deterministic plans into unchanged project one-stage NAVSIM-v2 metrics."""
from s215_common_v1 import *
import argparse,concurrent.futures,lzma,multiprocessing,pickle,traceback

def initialize(scope):
    setup('metric/'+scope+'/'+str(os.getpid()),'metric')
    from nv2_common import scoring,sampling
    global SIM,SCORER,TRAFFIC,SAMPLING
    SIM,SCORER,TRAFFIC=scoring();SAMPLING=sampling()

def cases_for(scope):
    import numpy as np
    source=read(OUT/('generation/DSW/rank00/COMPLETE.json' if scope=='DSW' else 'generation/formal/COMPLETE.json'))
    z=np.load(source['arrays']['path']);data=read(NV/'resources/DATA.json')
    result=[]
    for index,plan in zip(z['indices'],z['selected']):
        case=data['rows'][int(index)]
        result.append(dict(index=int(index),token=case['token'],plan=plan,
            cache=str(read(NV/f'results/TEST/case{index:06d}/COMPLETE.json')['cache']),
            scope=scope))
    return result

def score_case(case):
    import numpy as np
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    folder=OUT/'metric'/case['scope']/'cases'/case['token'];done=folder/'COMPLETE.json'
    if done.exists():
        record=read(done);assert record['index']==case['index'] and ref(record['raw']['path'])==record['raw'];return record
    with lzma.open(case['cache'],'rb') as f:cache=pickle.load(f)
    assert getattr(cache,'token',case['token'])==case['token']
    plan=case['plan'];assert plan.shape==(8,3) and np.isfinite(plan).all()
    value,states=pdm_score(cache,Trajectory(plan),SAMPLING,SIM,SCORER,TRAFFIC)
    assert np.isfinite(value['pdm_score']).all() and np.isfinite(states).all()
    row=value.iloc[0].to_dict();row.update(token=case['token'],log_name=cache.log_name,
        frame_type=cache.scene_type,start_time=cache.timepoint.time_s,valid=True,
        ego_simulated_states=states,mode='DRIVOR_NATIVE_NAV2',index=case['index'])
    folder.mkdir(parents=True,exist_ok=True);raw=folder/'RAW.pkl'
    assert not raw.exists(),'Unaccepted partial RAW must be preserved and audited before retry'
    temp=raw.with_suffix('.tmp');temp.write_bytes(pickle.dumps(row,protocol=pickle.HIGHEST_PROTOCOL));os.replace(temp,raw)
    record=dict(status='COMPLETE_S215_OFFICIAL_V2_SINGLE_SCENE',token=case['token'],index=case['index'],
        raw=ref(raw),cache=case['cache'],plan_sha256=hashlib.sha256(plan.tobytes()).hexdigest(),
        traffic='LogReplayTrafficAgents',original_human_filter=True)
    save(done,record);return record

def worker(a):
    setup('metric_parent/'+a.scope+'/'+str(a.shard),'metric')
    cases=cases_for(a.scope)[a.shard::a.shards]
    folder=OUT/'metric'/a.scope/f'worker{a.shard:02d}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETE.json').exists():return
    start=time.monotonic();done=0
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,
            mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(a.scope,)) as pool:
        queue=iter(cases);pending=set()
        for _ in range(min(2*a.workers,len(cases))):pending.add(pool.submit(score_case,next(queue)))
        while pending:
            complete,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in complete:
                f.result();done+=1
                item=next(queue,None)
                if item is not None:pending.add(pool.submit(score_case,item))
            d=dict(done=done,total=len(cases),seconds=time.monotonic()-start)
            p=folder/'LIVE.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d));tmp.replace(p)
            progress(done,len(cases),'S215_official_v2_TEST_metric')
    save(folder/'COMPLETE.json',dict(status='COMPLETE_S215_OFFICIAL_METRIC_SHARD',scenes=done,
        shard=a.shard,shards=a.shards,seconds=time.monotonic()-start,
        engineering_only=a.scope=='DSW',one_deterministic_prediction_per_scene=True))
    print('S215_OFFICIAL_METRIC_SHARD_DONE',a.scope,a.shard,done,flush=True)

def merge(a):
    setup('metric_merge/'+a.scope,'metric')
    import numpy as np,pandas as pd
    from nv2_common import sampling
    from nv2_fast_ec import aggregate
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
    from nv2_accept import formula
    assert a.scope=='formal'
    cases=cases_for(a.scope);assert len(cases)==12146
    records=[]
    for c in cases:
        r=read(OUT/'metric'/a.scope/'cases'/c['token']/'COMPLETE.json')
        assert ref(r['raw']['path'])==r['raw'] and r['index']==c['index']
        with open(r['raw']['path'],'rb') as f:records.append(pickle.load(f))
    frame=pd.DataFrame(records);assert len(frame)==frame['token'].nunique()==12146
    mapping=infer_start_adjacent_mapping(frame)
    final=compute_final_scores(aggregate(mapping,frame,sampling())).sort_values('token')
    assert final['valid'].all() and np.isfinite(final['score']).all()
    error=float(abs(formula(final)-final['score']).max());assert error<1e-12
    fields=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance',
        'traffic_light_compliance','time_to_collision_within_bound','ego_progress',
        'lane_keeping','history_comfort','two_frame_extended_comfort']
    metrics={k:dict(mean=float(final[k].mean()) if final[k].notna().any() else None,
                   valid=int(final[k].notna().sum())) for k in fields}
    base=[]
    for noise in range(5):
        b=pd.read_csv(NV/f'il_baseline/summary/TEST/IL_BASE_S{noise}.csv',float_precision='round_trip').sort_values('token')
        assert b['token'].tolist()==final['token'].tolist();base.append(b['score'].to_numpy())
    base_mean=np.mean(base,axis=0);value=float(100*final['score'].mean());bv=float(100*base_mean.mean())
    delta=100*(final['score'].to_numpy()-base_mean)
    sessions=np.asarray(read(NV/'resources/DATA.json')['sessions'])[final['index'].to_numpy(dtype=int)]
    names,inv=np.unique(sessions,return_inverse=True);counts=np.bincount(inv);sums=np.bincount(inv,weights=delta)
    rng=np.random.default_rng(110815);boot=rng.multinomial(len(names),np.full(len(names),1/len(names)),4000)
    ci=np.quantile((boot@sums)/(boot@counts),[.025,.975]).tolist()
    folder=OUT/'summary/TEST';folder.mkdir(parents=True,exist_ok=True);csv=folder/'DRIVOR_NATIVE_NAV2.csv'
    assert not csv.exists();final.to_csv(csv,index=False)
    result=dict(status='PASS_S215_COMPLETE_NATIVE_DRIVOR_NAV2_OFFICIAL_TEST',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),scenes=12146,missing=0,
        ePDMS=value,IL_BASE_mean5=bv,delta_IL_BASE=value-bv,session_bootstrap95_delta_IL_BASE=ci,
        main_method=91.03649903172263,delta_main=value-91.03649903172263,
        metrics=metrics,adjacent_pairs=len(mapping),EC_available=int(final['two_frame_extended_comfort'].notna().sum()),
        formula_maximum_error=error,CSV=ref(csv),generation=ref(OUT/'generation/formal/COMPLETE.json'),
        deterministic_one_prediction_not_five_noises=True,native_four_views=True,native_candidates=64,
        zero_adaptation=True,traffic='LogReplayTrafficAgents',official_v2_configuration=True,
        different_sensor_configuration_from_single_front_main=True)
    save(folder/'COMPLETE.json',result)
    print('S215_TEST_ACCEPTED',json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','merge']);p.add_argument('--scope',choices=['DSW','formal'],default='formal')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--workers',type=int,default=8)
    a=p.parse_args();globals()[a.action](a)
