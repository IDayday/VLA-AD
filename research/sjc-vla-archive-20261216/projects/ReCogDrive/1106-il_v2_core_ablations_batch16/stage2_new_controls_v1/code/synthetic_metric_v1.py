"""Official six component feedback on actual fresh IL G plans; synthetic rules explicit."""
from s215_common_v1 import *
import argparse,concurrent.futures,lzma,multiprocessing,pickle

def initialize():
    setup('synthetic_components/'+str(os.getpid()),'metric')
    from nv2_common import scoring
    global SIM,SCORER,TRAFFIC
    SIM,SCORER,TRAFFIC=scoring()

def one(job):
    domain,token,scope=job;import numpy as np,pandas as pd
    from navsim.common.dataclasses import Trajectory
    from navsim.common.enums import SceneFrameType
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
    from nv2_common import sampling
    from nv2_fast_ec import aggregate
    gpath=ROOT/'synthetic_generation_v1'/scope/domain/'cases'/token/'COMPLETE.json'
    cpath=ROOT/'synthetic_cache_v1'/scope/domain/token/'COMPLETE.json'
    generation=read(gpath);cacheproof=read(cpath);assert generation['raw']==cacheproof['raw']
    parent=ROOT/'synthetic_feedback_v1' if scope=='formal' else ROOT/'synthetic_feedback_v1/DSW'
    out=parent/domain/'cases'/token
    if (out/'COMPLETE.json').exists():return ref(out/'COMPLETE.json')
    assert ref(generation['arrays']['path'])==generation['arrays'] and ref(cacheproof['cache']['path'])==cacheproof['cache']
    with lzma.open(cacheproof['cache']['path'],'rb') as f:cache=pickle.load(f)
    assert cache.scene_type==SceneFrameType.SYNTHETIC and cache.human_trajectory is None
    z=np.load(generation['arrays']['path']);plans=z['G5_actual'];count=len(plans)
    assert count==(33 if domain=='SimScale' else 1)
    fields=['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound',
        'ego_progress','driving_direction_compliance','history_comfort']
    components=np.empty((count,5,6),np.float64);scores=np.empty((count,5),np.float64)
    weighted=np.empty((count,5,5),np.float64);states=np.empty((count,5,41,11),np.float64)
    for k in range(count):
        for noise in range(5):
            frame,state=pdm_score(cache,Trajectory(plans[k,noise]),sampling(),SIM,SCORER,TRAFFIC)
            row=frame.iloc[0].to_dict();components[k,noise]=[row[key] for key in fields]
            # pdm_score jointly scores its PDM reference at slot 0 and our actual
            # model trajectory at slot 1; only the latter is the candidate label.
            weighted[k,noise]=SCORER._weighted_metrics[:,1].copy();states[k,noise]=state
            row.update(token=token,log_name=cache.log_name,frame_type=cache.scene_type,start_time=cache.timepoint.time_s,
                valid=True,ego_simulated_states=state)
            single=pd.DataFrame([row]);scores[k,noise]=100*compute_final_scores(aggregate(infer_start_adjacent_mapping(single),single,sampling()))['score'].iloc[0]
    assert np.isfinite(components).all() and components.min()>=0 and components.max()<=1
    assert np.isfinite(scores).all() and np.isfinite(states).all()
    out.mkdir(parents=True,exist_ok=True);path=out/'ACTUAL_V2_COMPONENTS.npz';assert not path.exists()
    np.savez(path,components=components,valid=np.ones_like(components,dtype=bool),
        singleton_ePDMS=scores,weighted_metrics=weighted,states=states)
    save(out/'COMPLETE.json',dict(status='COMPLETE_CURRENT_IL_SYNTHETIC_OFFICIAL_V2_FEEDBACK',domain=domain,token=token,
        generation=ref(gpath),cache=ref(cpath),arrays=ref(path),head_order=fields,candidates=count,noises=5,
        frame_type='SYNTHETIC',no_original_only_human_exemption=True,
        all_six_heads_supported_by_actual_v2_four_second_window=True,
        singleton_no_EC_by_official_isolated_scene_rule=True,Base_S0=float(scores[0,0]),Base_mean5=float(scores[0].mean()),
        eligible_S0_failure_for_pair_optimization=bool(scores[0,0]<70),no_old_RL_scores=True,engineering_only=scope!='formal'))
    return ref(out/'COMPLETE.json')

def worker(a):
    setup('synthetic_metric_parent/'+a.domain,'metric');g=read(ROOT/'synthetic_generation_v1'/a.scope/a.domain/'COMPLETE.json')
    jobs=[(a.domain,read(r['path'])['token'],a.scope) for r in g['records']][a.shard::a.shards];records=[]
    with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
        for r in pool.map(one,jobs):records.append(r);progress(len(records),len(jobs),'synthetic_six_component_labels_'+a.domain)
    parent=ROOT/'synthetic_feedback_v1' if a.scope=='formal' else ROOT/'synthetic_feedback_v1/DSW'
    save(parent/a.domain/f'part{a.shard:02d}.json',dict(status='COMPLETE_SYNTHETIC_V2_LABEL_SHARD',
        shard=a.shard,shards=a.shards,domain=a.domain,scenes=len(jobs),records=records))
    print('SYNTHETIC_V2_COMPONENT_SHARD_READY',a.domain,a.shard,len(records),flush=True)

def merge(a):
    import numpy as np
    records=[]
    for part in range(a.shards):records+=read(ROOT/'synthetic_feedback_v1'/a.domain/f'part{part:02d}.json')['records']
    generation=read(ROOT/'synthetic_generation_v1/formal'/a.domain/'COMPLETE.json');assert len(records)==generation['scenes']
    by={read(r['path'])['token']:r for r in records};assert len(by)==len(records)
    ordered=[by[read(r['path'])['token']] for r in generation['records']]
    values=np.asarray([read(r['path'])['Base_S0'] for r in ordered]);n=len(values)
    save(ROOT/'synthetic_feedback_v1'/a.domain/'COMPLETE.json',dict(status='READY_FULL_CURRENT_IL_SYNTHETIC_OFFICIAL_COMPONENT_LABELS',
        domain=a.domain,scenes=n,records=ordered,generation=ref(ROOT/'synthetic_generation_v1/formal'/a.domain/'COMPLETE.json'),
        source_uniform_before_current_IL_outcome=True,Base_S0_groups=dict(failure_lt70=int((values<70).sum()),
            middle_70_90=int(((values>=70)&(values<90)).sum()),high_ge90=int((values>=90).sum())),
        exact_official_v2_synthetic_rules=True,not_mixed_with_real_population_metrics=True))
    print('SYNTHETIC_LABEL_POPULATION_READY',a.domain,n,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','merge']);p.add_argument('--domain',choices=['enterprise','SimScale'],required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--scope',choices=['DSW','formal'],default='formal');a=p.parse_args();globals()[a.action](a)
