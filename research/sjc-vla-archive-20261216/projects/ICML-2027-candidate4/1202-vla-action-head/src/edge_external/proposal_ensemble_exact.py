"""Recertify the six-proposal HUG actor on every NAVTEST frame in service precision."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
import multiprocessing
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

from gtrs_teacher_source import TASK, digest, read, verify, write
from source_clearance_screen import recording_bootstrap

NAME = 'proposal-ensemble-se2-mean'
SINGLE = 'single-proposal-bc-mean-a33'
OLD = TASK/'runtime/edge-external/proposal-ensemble'
OUT = TASK/'runtime/edge-external/proposal-ensemble-exact-cpu'
PROOF = OLD/'policies'/NAME/'same-actor-proof.json'
ENTRY = PROOF.with_name('hug-entry.json')
MANIFEST = OUT/'frozen-policy.json'
NAV = OUT/'official/TEST'
SPEC = TASK/'src/edge_hugsim/actor.py'
ROWS = 12146
DEVICE = 'cpu'


def stamp(path):
    return {'path': str(path.relative_to(TASK)), 'sha256': digest(path)}


def load_actor():
    config = read(ENTRY)
    plugin, checkpoint = (Path(config[k]) for k in ('plugin','weights'))
    for p, k in ((plugin,'plugin_sha256'),(checkpoint,'weights_sha256')):
        verify(p,config[k])
    spec = spec_from_file_location('frozen_custom_edge_head',plugin)
    implementation = module_from_spec(spec)
    spec.loader.exec_module(implementation)
    return implementation.load_policy(checkpoint,device=torch.device(DEVICE)), implementation


def freeze():
    OUT.mkdir(exist_ok=True,parents=True)
    NAV.mkdir(exist_ok=True,parents=True)
    proof = read(PROOF)
    verify(ENTRY,proof['exact_hug_entry']['sha256'])
    frozen = read(ENTRY)
    for path,key in ((Path(frozen['plugin']),'plugin_sha256'),(Path(frozen['weights']),'weights_sha256')):
        verify(path,frozen[key])
    old = OLD/'official/TEST'
    verify(old/f'{NAME}.json',proof['prediction_sha256'])
    for protocol,item in proof['native_receipts'].items():
        verify(old/f'native-{protocol}/complete.json',item)
    result={
        'actor':stamp(Path(frozen['plugin'])),'weights':stamp(Path(frozen['weights'])),
        'HUG_actual_actor_call':stamp(SPEC),'HUG_entry':stamp(ENTRY),'previous_proof':stamp(PROOF),
        'unchanged_old_forecast':stamp(old/f'{NAME}.json'),'expected_frames':ROWS,
        'service':{'device':'CPU head, causal packaged BF16 feature, original FP32 state','batch':1,
                   'torch_threads':1,'numpy_lib_threads':1},
        'original_export':{'batch':48,'torch_threads':6},
        'prediction_change_threshold_m':.01,
    }
    if MANIFEST.exists() and read(MANIFEST)!=result:
        raise ValueError('Recertification sources changed')
    if not MANIFEST.exists():
        write(MANIFEST,result)


def observations():
    for folder in ('edge_proposals','edge_evening','edge_full_controls'):
        sys.path.insert(0,str(TASK/'src'/folder))
    from full_eval import external_observation

    data,aux,binding = external_observation('sft-g2','TEST')
    old = read(OLD/'official/TEST/exports.json')
    if (len(data.tokens)!=ROWS or aux.shape!=(ROWS,24) or aux.dtype!=np.float32
            or binding!=old['causal_features'] or len(set(data.tokens))!=ROWS):
        raise ValueError('Service recertification was given a changed camera/state population')
    return data,torch.from_numpy(aux),binding


@contextmanager
def trace_candidate_ids(module):
    trace=[]
    original=module.within_head

    def stamped(poses,scores,reference):
        chosen=original(poses,scores,reference)
        rows=np.arange(len(poses))
        utility=scores.mean(-1)
        loss=(scores[rows,utility.argmax(1)][:,None]-scores).max(-1)
        diff=poses-reference[:,None]
        yaw=np.abs(np.arctan2(np.sin(diff[...,2]),np.cos(diff[...,2]))).mean(-1)
        cost=np.linalg.norm(diff[...,:2],axis=-1).mean(-1)+1.5*yaw+1e-7*(1-utility)
        slot=np.where(loss<=module.RULE['epsilon']+1e-8,cost,np.inf).argmin(1)
        if not np.array_equal(chosen,poses[rows,slot]):
            raise ValueError('Trace did not reproduce the immutable actor hard slot')
        trace.append(slot.astype(np.uint8))
        return chosen

    module.within_head=stamped
    try:
        yield trace
    finally:
        module.within_head=original


def evaluate(actor,module,data,aux,ids,bs):
    forecasts,slots=[],[]
    # The gathered buffers preserve input order; one prediction invocation per HUG service decision.
    feature=data.gather(ids)
    with trace_candidate_ids(module) as trace,torch.inference_mode():
        for start in range(0,len(ids),bs):
            part=slice(start,start+bs)
            trace.clear()
            forecast=actor(feature['z'][part],feature['query'][part],aux[ids[part]]).numpy()
            if len(trace)!=6 or forecast.shape!=(len(ids[part]),8,3) or not np.isfinite(forecast).all():
                raise ValueError('The immutable six-source service emitted an invalid complete plan/slot')
            forecasts.append(forecast)
            slots.append(np.stack(trace,axis=1))
    return np.concatenate(forecasts),np.concatenate(slots)


def worker(ids):
    torch.set_num_threads(1)
    data,aux,_=observations()
    actor,implementation=load_actor()
    x,y=evaluate(actor,implementation,data,aux,ids,1)
    return ids,x,y


def export(smoke=False):
    freeze()
    start=monotonic()
    data,aux,binding=observations()
    original=read(OLD/f'official/TEST/{NAME}.json')
    if set(original)!=set(data.tokens):
        raise ValueError('Original proposal ensemble evaluated a changed token set')
    maximum=48 if smoke else ROWS
    all_rows=np.arange(maximum)
    calls=min(12,max(2,len(os.sched_getaffinity(0))-2))
    if smoke:
        fresh=[worker(all_rows)]
        calls=1
    else:
        with ProcessPoolExecutor(max_workers=calls,mp_context=multiprocessing.get_context('spawn')) as pool:
            fresh=list(pool.map(worker,np.array_split(all_rows,calls)))
    actual=np.full((maximum,8,3),np.nan,np.float32)
    actual_slots=np.full((maximum,6),255,np.uint8)
    for ids,plan,slots in fresh:
        actual[ids]=plan
        actual_slots[ids]=slots
    if not np.isfinite(actual).all() or (actual_slots>=64).any():
        raise ValueError('Incomplete singleton service coverage')
    torch.set_num_threads(6)
    actor,implementation=load_actor()
    old_plans,old_slots=[],[]
    for offset in range(0,maximum,48):
        ids=all_rows[offset:offset+48]
        t,s=evaluate(actor,implementation,data,aux,ids,48)
        old_plans.append(t)
        old_slots.append(s)
    batched,slots=np.concatenate(old_plans),np.concatenate(old_slots)
    archived=np.array([original[t] for t in data.tokens[:maximum]],np.float32)
    err=np.linalg.norm(actual[...,:2]-archived[...,:2],axis=-1).max(1)
    dyaw=actual[...,2]-archived[...,2]
    dyaw=np.abs(np.arctan2(np.sin(dyaw),np.cos(dyaw))).max(1)
    reproduced=np.abs(batched-archived).max(axis=(1,2))
    switched=slots!=actual_slots
    stats={
        'n':maximum,'one_frame_head_processes':calls,'torch':str(torch.__version__),'wall_seconds':monotonic()-start,
        'raw_NAVTEST_features':binding,'source_weights':read(MANIFEST)['weights'],
        'xy_changed_over_1cm':int((err>.01).sum()),'xy_max_delta_m':float(err.max()),
        'yaw_changed_over_1mrad':int((dyaw>.001).sum()),'yaw_max_delta_rad':float(dyaw.max()),
        'archived_batch_replay_max_abs_m_or_rad':float(reproduced.max()),
        'archived_batch_replay_rows_over_0_1mm_or_mrad':int((reproduced>1e-4).sum()),
        'any_hard_slot_changed_vs_replayed_original_batch':int(switched.any(1).sum()),
        'hard_slots_changed_by_seed':dict(zip(map(str,implementation.SEEDS),switched.sum(0).tolist(),strict=True)),
        'original_within_head_batch_replay':True,
    }
    if smoke:
        print(stats,flush=True)
        return
    token=data.tokens.tolist()
    history=OUT/'frozen-matched-slots.npz'
    with history.with_suffix('.pending').open('wb') as stream:
        np.savez_compressed(stream,token=np.asarray(token),old_batch=slots,service=actual_slots,
                           max_xy_m=err,max_yaw_rad=dyaw,reproduced_max_abs=reproduced)
    history.with_suffix('.pending').replace(history)
    p=NAV/f'{NAME}.json'
    write(p,dict(zip(token,actual.tolist(),strict=True)))
    write(OUT/'replay.json',{**stats,'whole_six_slot_trace':stamp(history),'unchanged_old':read(MANIFEST)['unchanged_old_forecast']})
    write(NAV/'exports.json',{'rows':ROWS,'bound':digest(MANIFEST),'files':{NAME:digest(p)},'aliases':{NAME:NAME},
         'service_exact_replay':stamp(OUT/'replay.json')})
    print(stats,flush=True)


def score(proto):
    sys.path.insert(0,str(TASK/'src/edge_evening'))
    import official

    official.ROOT=OUT
    official.score('TEST',proto)


def report():
    from source_clearance_full_pair import load

    results={}
    roster=None
    comparison=[]
    replays=read(OUT/'replay.json')
    for proto in ('v2','v1'):
        former=OLD/f'official/TEST/native-{proto}'
        current=NAV/f'native-{proto}'
        fresh,native,_=load(current,NAME)
        old,legacy,_=load(former,NAME)
        single,control,_=load(former,SINGLE)
        ids=sorted(native)
        if ids!=sorted(legacy) or ids!=sorted(control) or len(ids)!=ROWS:
            raise ValueError('Service exact native rows differ from earlier ensembles/controls')
        if roster is None:
            roster={t:native[t]['log_name'].rsplit('_',2)[0] for t in ids}
            if len(set(roster.values()))!=44:
                raise ValueError('Expected 44 original recordings in complete paired NAVTEST')
        logs=[roster[t] for t in ids]
        contrasts={}
        for label,result,before in (('original_batch48_ensemble',old,legacy),('original_single_BC',single,control)):
            delta=np.array([100*(float(native[t]['score'])-float(before[t]['score'])) for t in ids])
            if abs(delta.mean()-(fresh['value']-result['value']))>1e-8:
                raise ValueError('Matched physical score rows no longer aggregate to the official comparison')
            contrasts[label]={'earlier_absolute':result['value'],'paired_delta_points':float(delta.mean()),
                              **recording_bootstrap(delta,np.asarray(logs))}
            if label=='original_batch48_ensemble':
                comparison.append((proto,dict(zip(ids,delta,strict=True))))
        results[proto]={'service_score':fresh['value'],'deltas':contrasts,'official':stamp(current/'complete.json'),
                         'former_official':stamp(former/'complete.json')}
    matrix=OUT/'changed-commands-and-native-scores.csv'
    slot_authority=replays['whole_six_slot_trace']
    verify(TASK/slot_authority['path'],slot_authority['sha256'])
    with matrix.with_suffix('.pending').open('w',newline='') as stream,np.load(TASK/slot_authority['path'],allow_pickle=False) as traces:
        writer=csv.writer(stream);writer.writerow(('token','recording','max_xy_m','max_yaw_rad','old_slots','service_slots','v2_delta','v1_delta'))
        changed=np.any(traces['old_batch']!=traces['service'],axis=1) | (traces['max_xy_m']>.01)
        for i in np.flatnonzero(changed):
            token=traces['token'][i]
            writer.writerow((token,roster[token],traces['max_xy_m'][i],traces['max_yaw_rad'][i],
                             list(traces['old_batch'][i]),list(traces['service'][i]),*(m[token] for _,m in comparison)))
    matrix.with_suffix('.pending').replace(matrix)
    write(NAV/'service-exact-complete.json',{'frames':ROWS,'recordings':len(set(roster.values())),
         'B_native_v2_qualified':results['v2']['service_score']>=92.,
         'A_native_v1_qualified':results['v1']['service_score']>=94.,'native':results,
         'exact_forecast':stamp(NAV/f'{NAME}.json'),'original_policy':stamp(ENTRY),
         'comparison_geometry':stamp(OUT/'replay.json'),'changed_slots_and_native_scores':stamp(matrix)})
    print(results,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','smoke','export','v1','v2','report'))
    mode=cli.parse_args().mode
    {'freeze':freeze,'smoke':lambda:export(True),'export':export,'v1':lambda:score('v1'),'v2':lambda:score('v2'),'report':report}[mode]()
