"""Measure physical distances in pinned NAVSIM ego and traffic playback."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from post_interpolation_enriched import K, M, SCALE, TASK, atomic_file, bind, digest, read, unchanged
from post_interpolation_enriched_eval import ROOT as STUDY, read_scores

sys.path.insert(0,str(TASK/'src'))
from score_candidates import CandidateScorer
import score_navsim as native


ROOT=STUDY/'traffic-separation'
SOURCE=STUDY/'A'
PLAN=TASK/'research/edge-source-traffic-separation.md'
GTRS=TASK/'runtime/edge-external/gtrs-appended-teacher'
SEED=271639
NEAR=10.
NATURAL=(80,48)
ENRICHED=(120,90)
TICKS=(0,3,6,9)
engine=None


def lock():
    prior=SOURCE/'enriched-accepted.json'
    if read(prior)['geometry']!=bind(SOURCE/'geometry.json'):
        raise ValueError('Original source comparisons are no longer the accepted cohort')
    unchanged(ROOT/'frozen.json',{'implementation':bind(Path(__file__)),'plan':bind(PLAN),'source':bind(prior),
              'roster_seed':SEED,'native_input':bind(native.BINDING) if native.BINDING.is_relative_to(TASK) else digest(native.BINDING),
              'natural_caps':list(NATURAL),'near_caps':list(ENRICHED),'near_dynamic_initial_m':NEAR,
              'fixed_projection_sec':[k/10 for k in TICKS]})
    return bind(ROOT/'frozen.json')


def initial(case):
    import shapely
    from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES

    cache=engine.get_cache(case)
    ego=cache.ego_state.car_footprint.oriented_box.geometry
    now=cache.observation.detections_tracks[0].tracked_objects.tracked_objects
    boxes=[a.box.geometry for a in now if a.tracked_object_type in AGENT_TYPES and not a.box.geometry.intersects(ego)]
    return float(np.min(shapely.distance(ego,boxes))) if boxes else np.inf


def thin(candidates,tokens,recordings,maximum,salt):
    def order(value):
        return sha256(f'{SEED}/{salt}/{value}'.encode()).digest()
    groups=defaultdict(list)
    for i in candidates:
        groups[recordings[i]].append(i)
    groups=[sorted(groups[rec],key=lambda i:order(tokens[i])) for rec in sorted(groups,key=order)]
    return [g[j] for j in range(max(map(len,groups),default=0)) for g in groups if j<len(g)][:maximum]


def select(data,dist,smoke):
    roles=data['role']
    choices=np.zeros((len(dist),2),bool)
    for j in range(2):
        for k,(valid,caps) in enumerate(((data['natural'],NATURAL),(dist<=NEAR,ENRICHED))):
            raw=np.flatnonzero(valid&(roles==j))
            order=thin(raw,data['tokens'],data['recordings'],min(caps[j],2) if smoke else caps[j],2*j+k)
            choices[order,k]=True
    return choices


def project_distance(coords,state,obstacles):
    import shapely
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import coords_array_to_polygon_array
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

    speed=np.hypot(state[...,StateIndex.VELOCITY_X],state[...,StateIndex.VELOCITY_Y])
    angle=state[...,StateIndex.HEADING]
    velocity=np.stack((np.cos(angle)*speed,np.sin(angle)*speed),axis=-1)
    result=np.full((len(state),2,len(TICKS)),np.inf)
    for i,offset in enumerate(TICKS):
        polygons=coords_array_to_polygon_array(coords+velocity[...,None,:]*(offset/10.))
        # t=0 is the common observation. Only outcome time steps enter this distance.
        for t in range(1,coords.shape[1]-offset):
            for k,boxes in enumerate(obstacles[t+offset]):
                if boxes:
                    d=shapely.distance(polygons[:,t,None],np.asarray(boxes,dtype=object)[None,:]).min(axis=1)
                    result[:,k,i]=np.minimum(result[:,k,i],d)
    return result


def geometry(payload):
    case,poses,original=payload
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import state_array_to_coords_array
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex
    from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES

    cache=engine.get_cache(case)
    actual=engine.score_batch(cache,poses,len(poses))
    fields=[engine.names.index(key) for key in M]
    error=float(np.max(np.abs(actual[:,fields]-original)))
    if error>1e-6:
        raise ValueError(f'Native NC/TTC/progress changed at {case["token"]}, error {error}')
    progress=engine.scorer._progress_raw[1:].copy()
    reference=[engine.states(cache,engine.transform(engine.trajectory(plan,engine.input_sampling),cache.ego_state)) for plan in poses]
    states=engine.simulated(cache,reference)
    if states.shape[:2]!=(len(poses),41) or engine.sampling.interval_length!=.1:
        raise ValueError('The physical probe uses exactly the native v2 4s/10Hz states')
    coords=state_array_to_coords_array(states,engine.scorer._vehicle_parameters)
    traffic=engine.traffic.simulate_environment(states[0],cache)
    if len(traffic)!=41:
        raise ValueError('Traffic and ego are not synchronized on the same horizon')
    obstacles=[]
    for frame in traffic:
        objects=frame.tracked_objects.tracked_objects
        obstacles.append(([a.box.geometry for a in objects if a.tracked_object_type in AGENT_TYPES],
                          [a.box.geometry for a in objects if a.tracked_object_type not in AGENT_TYPES]))
    dist=project_distance(coords,states,obstacles)
    speeds=np.hypot(states[...,StateIndex.VELOCITY_X],states[...,StateIndex.VELOCITY_Y])
    stationary=(speeds[:,1:]<.5).mean(1)
    return dist,progress,stationary,error,len({t for v in traffic for a in v.tracked_objects.tracked_objects
                                             if a.tracked_object_type in AGENT_TYPES for t in [a.track_token]})


def w4s(data,indices,output):
    tokens=data['tokens'][indices]
    table={t:i for i,t in enumerate(tokens)}
    result=np.empty((len(tokens),K,2),np.float64)
    pending=set(table)
    trust={}
    for d in sorted(SCALE.glob('part-[0-9][0-9]')):
        orig=d/'native-v2/tokens.npy'
        labels=d/'teacher-complete.json'
        logits=d/'teacher-logits.npy'
        ids=np.load(orig,allow_pickle=False).astype(str)
        rows=np.array([j for j,t in enumerate(ids) if t in pending],int)
        if not len(rows):
            continue
        keys=ids[rows]
        packed=read(labels)
        if packed['logits_sha256']!=digest(logits) or packed['actions_sha256']!=read(d/'complete.json')['actions_sha256']:
            raise ValueError('The source World4Scorer must be for the identical 64 original physical commands')
        target=np.array([table[t] for t in keys])
        slots=data['slots'][indices[target]]
        columns=[packed['logit_names'].index(k) for k in M[:2]]
        full=np.load(logits,allow_pickle=False,mmap_mode='r')
        x=full[rows[:,None],slots][...,columns]
        result[target]=-np.logaddexp(0.,-x)
        pending.difference_update(keys)
        trust[d.name]=bind(labels)
    if pending or not np.isfinite(result).all():
        raise ValueError('Source W4S continuous NC and TTC are incomplete')
    return np.concatenate((result,result),axis=1),trust


def gtrs(tokens,physical):
    bank=GTRS/'roster.json'
    accepted=GTRS/'source-scored.json'
    proof=read(accepted)
    proposal=read(bank)['rows']
    if proof['roster']!=digest(bank):
        raise ValueError('Original GTRS trajectories and scores must use a signed same roster')
    seen={}
    for key,v in proof['scenes'].items():
        selected=proposal[int(key)]
        if v['token']!=selected['raw']['token'] or v['group']!=selected['group']:
            raise ValueError('GTRS source frame identity mismatch')
        if selected['group']=='original-navtrain':
            fields=[proof['components'].index(k) for k in M[:2]]
            p=np.array(v['component_probabilities'])[:,fields]
            seen[v['token']]=np.asarray(selected['poses'],np.float32),np.log(np.clip(p,1e-9,1.))
    values=np.full((len(tokens),2*K,2),np.nan)
    for i,token in enumerate(tokens):
        if token not in seen:
            continue
        poses,probs=seen[token]
        for j,plan in enumerate(physical[i]):
            exact=np.flatnonzero(np.equal(poses,plan).all(axis=(1,2)))
            if len(exact)>1 and not np.equal(probs[exact],probs[exact[0]]).all():
                raise ValueError('Same signed GTRS physical trajectory has contradictory values')
            if len(exact):
                values[i,j]=probs[exact[0]]
    return values,bind(accepted)


def measure(smoke):
    global engine
    signed=lock()
    dest=ROOT/('engineering' if smoke else 'formal')
    dest.mkdir(exist_ok=True,parents=True)
    with np.load(SOURCE/'commands.npz',allow_pickle=False) as raw:
        data={k:raw[k] for k in raw.files}
    raw_score=read_scores(SOURCE,'v2',data,False)
    fields=np.concatenate(raw_score[:2],axis=1)
    poses=np.concatenate((data['poses'][:,:K],data['poses'][:,K:][:,::-1]),axis=1)
    all_cases=native.load_cohort(native.BINDING.read_bytes(),'TRAIN')
    engine=CandidateScorer(2,dest/'clearance-native-v2')
    cache=[all_cases[t] for t in data['tokens']]
    if smoke:
        flags=np.zeros(len(cache),bool)
        for i in (0,1):
            flags[np.flatnonzero((data['role']==i)&data['natural'])[:8]]=True
        initial_distance=np.full(len(cache),np.inf)
        initial_distance[flags]=[initial(cache[j]) for j in np.flatnonzero(flags)]
        reduced={**data,'natural':data['natural']&flags}
        choice=select(reduced,initial_distance,True)
    else:
        with ProcessPoolExecutor(12,mp_context=multiprocessing.get_context('fork')) as pool:
            initial_distance=np.array(list(pool.map(initial,cache,chunksize=6)))
        choice=select(data,initial_distance,False)
    idx=np.flatnonzero(choice.any(1))
    if not len(idx):
        raise ValueError('The traffic observations are absent from the actual source cache')
    output=dest/'roster.json'
    locks={name:data[name][idx].tolist() for name in ('tokens','recordings','role')}
    locks.update(registration=signed,source_positions=idx.tolist(),membership=choice[idx].tolist(),
                 near_initial_scan_total=int(len(initial_distance)) if not smoke else int(flags.sum()),
                 near_exists_in_previous_pool=int((initial_distance<=NEAR).sum()))
    unchanged(output,locks)
    jobs=[(cache[j],poses[j],fields[j]) for j in idx]
    if smoke:
        measured=list(map(geometry,jobs))
    else:
        with ProcessPoolExecutor(12,mp_context=multiprocessing.get_context('fork')) as pool:
            measured=list(pool.map(geometry,jobs,chunksize=2))
    dist,progress,stationary,parity,counts=[np.asarray(v) for v in zip(*measured,strict=True)]
    valid=np.arange(K)[None]<data['counts'][idx,None]
    valid=np.concatenate((valid,valid),axis=1)
    w4s_values,teacher=w4s(data,idx,dest)
    gtrs_values,gtrs_proof=gtrs(data['tokens'][idx],poses[idx])
    measurements=dest/'tracks.npz'
    contents={'tokens':data['tokens'][idx],'recordings':data['recordings'][idx],'role':data['role'][idx],
              'membership':choice[idx],'valid':valid,'native':fields[idx],
              'distance_m':dist,'route_progress_m':progress,'stopped_fraction':stationary,
              'w4s_log_scores':w4s_values,'gtrs_log_scores':gtrs_values,'initial_distance_m':initial_distance[idx],
              'native_parity_error':parity,'logged_dynamic_tracks':counts}
    if not measurements.exists():
        atomic_file(measurements,lambda f:np.savez_compressed(f,**contents))
    else:
        with np.load(measurements,allow_pickle=False) as old:
            if any(not np.array_equal(old[k],v,equal_nan=True) if v.dtype.kind=='f' else not np.array_equal(old[k],v)
                   for k,v in contents.items()):
                raise ValueError('The physical outcomes changed between exact reruns')
    p={'roster':bind(output),'native_input':raw_score[2],'measurements':bind(measurements),'w4s_sources':teacher,
       'gtrs_source':gtrs_proof,'real_scenes':len(idx),'maximum_NATIVE_score_error':float(max(parity)),
       'dynamic_t0_near':int((initial_distance[idx]<=NEAR).sum()),'GTRS_exact_original_actions':int((valid[:,:K]&np.isfinite(gtrs_values[:,:K,0])).sum()),
       'GTRS_exact_actual_commands':int((valid[:,K:]&np.isfinite(gtrs_values[:,K:,0])).sum())}
    unchanged(dest/'measured.json',p)
    print({k:v for k,v in p.items() if k!='w4s_sources'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','measure'))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    lock() if args.phase=='prepare' else measure(args.smoke)
