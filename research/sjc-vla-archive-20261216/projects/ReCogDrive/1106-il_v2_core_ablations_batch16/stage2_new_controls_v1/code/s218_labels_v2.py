"""Official final TLC/LK labels from immutable main G5 feedback; no G inference."""
from s215_common_v1 import *
import argparse,copy,concurrent.futures,lzma,multiprocessing,pickle
EXTRA=ROOT/'S218_v2_component_alignment'

def initialize():
    setup('S218_labels/'+str(os.getpid()),'metric')
    from nv2_common import scoring
    global SIM,SCORER,TRAFFIC,BASE,META,RAWROOT
    SIM,SCORER,TRAFFIC=scoring();BASE=read(B16/'resources/NEW_BASELINE.json')
    META=read(read(B16/'resources/PHYSICAL_INPUTS.json')['cases']['path'])
    RAWROOT=Path(BASE['feedback']['path']).parents[3]/'formal/cases'

def raw_tlc(cache,states):
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex
    SCORER._reset(states,cache.observation,cache.centerline,cache.route_lane_ids,cache.drivable_area_map,None)
    SCORER._calculate_traffic_light_compliance()
    return SCORER._multi_metrics[MultiMetricIndex.TRAFFIC_LIGHT_COMPLIANCE].copy()

def human_tlc(cache):
    from navsim.common.enums import SceneFrameType
    if not (SCORER._config.human_penalty_filter and cache.scene_type==SceneFrameType.ORIGINAL):return None
    assert cache.human_trajectory is not None,'Original-scene human reference genuinely missing'
    from navsim.evaluate.pdm_score import transform_trajectory,get_trajectory_as_array
    from nv2_common import sampling
    p=transform_trajectory(cache.human_trajectory,cache.ego_state)
    states=get_trajectory_as_array(p,sampling(),cache.ego_state.time_point)
    simulated=SIM.simulate_proposals(states[None],cache.ego_state)
    return float(raw_tlc(cache,simulated)[0])

def row_labels(index,force_all=False,cache_override=None):
    import numpy as np
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex
    case=META['cases'][index];receipt_path=RAWROOT/case['token']/'COMPLETE.json';d=read(receipt_path)
    dose=d['doses'].index(BASE['dose']);assert d['index']==index and d['K']==32
    with np.load(d['arrays']['path']) as z:
        components=z['components'][dose];weighted=z['weighted_metrics'][dose];product=z['multiplicative'][dose]
        assert np.array_equal(weighted[...,WeightedMetricIndex.HISTORY_COMFORT],components[...,5])
        lk=weighted[...,WeightedMetricIndex.LANE_KEEPING].copy();denom=components[...,0]*components[...,1]*components[...,4]
        identifiable=denom>0
        if force_all:identifiable[:]=False
        tlc=np.full((33,5),np.nan,np.float64);tlc[identifiable]=product[identifiable]/denom[identifiable]
        unknown=~identifiable;stats=dict(index=index,token=case['token'],reconstructed=int(identifiable.sum()),
            state_recomputed=0,official_no_red_condition=0,human_TLC_override=False,
            raw_receipt_sha256=sha(receipt_path),raw_arrays_sha256=d['arrays']['sha256'])
        if unknown.any():
            cache=cache_override
            if cache is None:
                with lzma.open(case['cache'],'rb') as f:cache=pickle.load(f)
            red=cache.observation.red_light_token
            has_red=any(any(t.startswith(red) for t in cache.observation[j].tokens) for j in range(41))
            if not has_red:
                # This is a known official predicate, not filling an unknown label.
                tlc[unknown]=1.;stats['official_no_red_condition']=int(unknown.sum())
            else:
                states=z['states'][dose];assert states.dtype==np.float64
                tlc[unknown]=raw_tlc(cache,states[unknown]);stats['state_recomputed']=int(unknown.sum())
                human=human_tlc(cache);stats['human_raw_TLC']=human
                if human==0.:tlc[unknown]=1.;stats['human_TLC_override']=True
    values=np.stack([tlc,lk],-1);valid=np.isfinite(values)
    assert np.all((values[valid]>=0)&(values[valid]<=1))
    assert np.all((tlc[np.isfinite(tlc)]==0)|(tlc[np.isfinite(tlc)]==1))
    assert values.shape==(33,5,2)
    return index,values.astype(np.float32),valid,stats

def pilot():
    initialize();import numpy as np
    from nv2_common import sampling
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    checks=[];fixture=None
    for i in read(EXTRA/'DSW_LABEL_CASES_V1.json')['indices']:
        _,labels,mask,stats=row_labels(i);assert mask.all()
        case=META['cases'][i];d=read(RAWROOT/case['token']/'COMPLETE.json');dose=d['doses'].index(BASE['dose'])
        with lzma.open(case['cache'],'rb') as f:cache=pickle.load(f)
        with np.load(d['arrays']['path']) as z:plans=z['trajectories'][dose].copy()
        actual=np.empty((33,5,2),np.float32)
        for k in range(33):
            for n in range(5):
                value,_=pdm_score(cache,Trajectory(plans[k,n]),sampling(),SIM,SCORER,TRAFFIC)
                actual[k,n]=[value.iloc[0]['traffic_light_compliance'],value.iloc[0]['lane_keeping']]
        assert np.array_equal(labels,actual),(i,float(abs(labels-actual).max()))
        _,all_state_labels,all_state_mask,state_stats=row_labels(i,force_all=True,cache_override=cache)
        assert all_state_mask.all() and np.array_equal(all_state_labels,actual),(i,'forced official state path mismatch')
        checks.append(dict(index=i,token=case['token'],all165_TLC_and_LK_exact=True,
            tlc_failures=int((actual[...,0]==0).sum()),lk_failures=int((actual[...,1]==0).sum()),methods=stats,forced_state_methods=state_stats,forced_official_state_path_exact=True))
        if fixture is None and np.any(actual[...,0]==0):
            k,n=map(int,np.argwhere(actual[...,0]==0)[0]);fake=copy.deepcopy(cache)
            fake.human_trajectory=Trajectory(plans[k,n])
            _,forced,_,forced_stats=row_labels(i,force_all=True,cache_override=fake)
            value,_=pdm_score(fake,Trajectory(plans[k,n]),sampling(),SIM,SCORER,TRAFFIC)
            expected=float(value.iloc[0]['traffic_light_compliance'])
            assert forced_stats['human_TLC_override'] and forced[k,n,0]==expected==1.
            fixture=dict(index=i,candidate=k,noise=n,original_real_TLC=0.,
                engineering_human_override_TLC=expected,fast_and_full_official_exact=True,
                engineering_fixture_only_never_a_production_label=True)
        print('S218_DSW_LABELS_EXACT',i,stats['state_recomputed'],flush=True)
    assert fixture is not None,'Need explicit filtered-human TLC branch coverage before formal labels'
    save(EXTRA/'DSW_LABEL_ACCEPTANCE_V2.json',dict(status='PASS_S218_TLC_LK_FINAL_OFFICIAL_LABEL_AND_FORCED_STATE_EQUIVALENCE_DSW',
        cases=checks,human_filter_fixture=fixture,actual_G_trajectories_reused=True,no_G_regeneration=True,
        old_main_feedback=BASE['feedback'],enum='WeightedMetricIndex.LANE_KEEPING',
        no_zero_product_division_or_fake_safe_label=True,source=ref(Path(__file__))))
    print('S218_OFFICIAL_LABEL_DSW_GATE_PASS',flush=True)

def worker(a):
    setup('S218_label_parent/'+str(a.shard),'metric');import numpy as np
    assert read(EXTRA/'DSW_LABEL_ACCEPTANCE_V2.json')['status'].startswith('PASS')
    ids=np.arange(115434)[a.shard::a.shards];out=EXTRA/'labels_v1'/f'part{a.shard:02d}';out.mkdir(parents=True,exist_ok=False)
    labels=np.empty((len(ids),33,5,2),np.float32);mask=np.empty(labels.shape,bool);stats=[]
    with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
        pending={};queue=iter(enumerate(ids))
        for _ in range(min(2*a.workers,len(ids))):
            j,i=next(queue);pending[pool.submit(row_labels,int(i))]=j
        while pending:
            complete,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in complete:
                j=pending.pop(future);index,y,m,s=future.result();assert index==ids[j]
                labels[j]=y;mask[j]=m;stats.append(s)
                item=next(queue,None)
                if item is not None:
                    jj,ii=item;pending[pool.submit(row_labels,int(ii))]=jj
            progress(len(stats),len(ids),'S218_official_TLC_LK_labels')
    p=out/'LABELS.npz';np.savez(p,indices=ids,labels=labels,valid=mask)
    save(out/'COMPLETE.json',dict(status='COMPLETE_S218_OFFICIAL_EXTRA_COMPONENT_LABEL_SHARD',
        scenes=len(ids),shard=a.shard,shards=a.shards,arrays=ref(p),stats=stats,
        baseline=ref(B16/'resources/NEW_BASELINE.json'),DSW_gate=ref(EXTRA/'DSW_LABEL_ACCEPTANCE_V2.json')))
    print('S218_LABEL_SHARD_DONE',a.shard,len(ids),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pilot','worker']);p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=8);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    pilot() if a.action=='pilot' else worker(a)
