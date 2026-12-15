"""Run exact candidate-specific native tracking and score only selected commands."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from clean_bank import score
import clean_bank_score
from control_shift import DEFAULT, SHIFTS, set_controller
from spatial_vlm_shift_contract import DEV, STATE_FIELDS, read_contract
from tracking_geometry import COARSE_STEPS, load_vocabulary
from vlm_extract import checked_document, file_digest
from vlm_prefix import TASK


DEFAULT_CSV=TASK/'evidence/native/spatial_vlm-full-dev-v1/v2.2/spatial_vlm-projected-s1202.csv'
WORK=TASK/'cache/spatial_vlm-shift-v1'
WORLDS=16
METRICS=(*STATE_FIELDS,'score_no_ec')
INDEX=[clean_bank_score.V2_FIELDS.index(name) for name in METRICS]


def native_initialize():
    global engines, vocabulary
    score.initialize('v2.2','TUNE',.1,WORK/'native-runtime')
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    vocabulary=load_vocabulary().astype(np.float64)
    if vocabulary.shape!=(8192,40,3):
        raise ValueError('Expected the public 8,192 × 40 command bank')
    clean_bank_score.poses=vocabulary
    engines=[score.simulator]
    set_controller(engines[0],DEFAULT)
    for kind in SHIFTS.values():
        engine=PDMSimulator(score.sampling)
        set_controller(engine,kind)
        engines.append(engine)


def local_pose(states, ego):
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

    pose=states[...,StateIndex.STATE_SE2]
    relative=pose-np.asarray([ego.rear_axle.x,ego.rear_axle.y,ego.rear_axle.heading])
    angle=ego.rear_axle.heading
    rotation=np.asarray([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    relative[...,:2]=relative[...,:2] @ rotation
    relative[...,2]=np.arctan2(np.sin(relative[...,2]),np.cos(relative[...,2]))
    return relative


def geometry_row(row):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array,transform_trajectory

    token,(log,metric_path),menu,official_id,official_metrics=row
    cache=score.load_cache(metric_path)
    score.verify_cache_identity(cache,'v2.2',log,token)
    ego=cache.ego_state
    unique=np.unique(np.append(menu,official_id))
    states=np.stack([get_trajectory_as_array(
        transform_trajectory(Trajectory(vocabulary[i],score.trajectory_sampling),ego),
        score.sampling,ego.time_point) for i in unique])
    traces=np.stack([local_pose(engine.simulate_proposals(states,ego)[:,COARSE_STEPS+1],ego)
                     for engine in engines])
    if not np.isfinite(traces).all():
        raise ValueError('Nonfinite candidate execution under pinned physics')
    score.simulator=engines[0]
    singleton=score.score_plan(cache,vocabulary[official_id],'v2.2','TUNE',log,token)
    numeric=np.array([singleton[field] for field in STATE_FIELDS])
    metric_error=float(np.abs(numeric-official_metrics).max())
    rollout=local_pose(singleton['ego_simulated_states'][COARSE_STEPS+1],ego)
    parity=float(np.abs(rollout-traces[0,np.searchsorted(unique,official_id)]).max())
    if metric_error>1e-10 or parity>1e-6:
        raise ValueError(f'Unmodified official per-command native parity failed at {token}: {metric_error}, {parity}')
    return traces[:,np.searchsorted(unique,menu)].astype(np.float32),metric_error,parity,len(unique)


def native_scores(row):
    token,(log,metric_path),selected=row
    cache=score.load_cache(metric_path)
    score.verify_cache_identity(cache,'v2.2',log,token)
    result=[]
    counts=[]
    for t in range(2):
        score.simulator=engines[t+1]
        unique=np.unique(selected[t])
        flat=np.stack([clean_bank_score.native_labels(cache,i,'v2.2','TUNE',log,token)[INDEX] for i in unique])
        result.append(flat[np.searchsorted(unique,selected[t])])
        counts.append(len(unique))
    values=np.stack(result)
    if not np.isfinite(values).all() or not ((values>=0)&(values<=1)).all():
        raise ValueError(f'Invalid shifted no-EC score at {token}')
    return values,counts


def verified_inputs(root,rank,sha):
    path=root/f'rank-{rank:02d}.npz'
    receipt=json.loads((root/f'rank-{rank:02d}.json').read_text())
    if (receipt['status']!='PASS' or receipt['contract_sha256']!=sha or receipt['archive_sha256']!=file_digest(path)):
        raise ValueError('Candidate or decision archive changed')
    return path


def previous_scores():
    with DEFAULT_CSV.open() as source:
        return {row['token']:(int(row['action_id']),np.array([float(row[k]) for k in STATE_FIELDS]))
                for row in csv.DictReader(source)}


def save_npz(path,**values):
    pending=path.with_suffix('.pending.npz')
    np.savez(pending,**values)
    pending.replace(path)


def done(out,rank,sha):
    receipt=out/f'rank-{rank:02d}.json'
    if not receipt.exists():
        return None
    verified_inputs(out,rank,sha)
    return json.loads(receipt.read_text())


def run(a,sha):
    start=time.monotonic()
    cases,_,manifest=score.population('TUNE','v2.2')
    official=previous_scores() if a.phase=='geometry' else None
    reference=json.loads(DEV.read_text())['tokens']
    if a.phase=='geometry' and set(official)!=set(reference):
        raise ValueError('Default official score gate differs from the dev protocol')
    input_proof=json.loads((a.input/'PASS.json').read_text())
    if input_proof['status']!='PASS' or input_proof['contract_sha256']!=sha or input_proof['rows']!=1577:
        raise ValueError('Input stage was not accepted')
    a.out.mkdir(parents=True,exist_ok=True)
    reports=[]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),
                             initializer=native_initialize) as pool:
        for rank in range(WORLDS):
            prior=done(a.out,rank,sha)
            if prior is not None:
                reports.append(prior)
                continue
            path=verified_inputs(a.input,rank,sha)
            with np.load(path,allow_pickle=False) as pack:
                tokens=pack['token']
                dest=a.out/f'rank-{rank:02d}.npz'
                if a.phase=='geometry':
                    menu=pack['menu']
                    work=((t,cases[t],menu[:,j],*official[t]) for j,t in enumerate(tokens))
                    traces,metric_error,geom_error,unique=zip(*pool.map(geometry_row,work,chunksize=2),strict=True)
                    # Scene axis follows the recorded input shard order.
                    save_npz(dest,token=tokens,menu=menu,tracks=np.stack(traces,axis=2))
                    details={'max_saved_default_metric_error':max(metric_error),'max_native_default_geometry_error':max(geom_error),
                             'unique_native_commands':sum(unique),'scene_count':len(tokens)}
                else:
                    chosen=pack['select']
                    work=((t,cases[t],chosen[...,j]) for j,t in enumerate(tokens))
                    values,unique=zip(*pool.map(native_scores,work,chunksize=2),strict=True)
                    save_npz(dest,token=tokens,choices=chosen,metrics=np.stack(values,axis=-2),pixels=pack['pixels'])
                    details={'unique_native_commands_by_target':np.asarray(unique).sum(0).tolist(),
                             'scene_count':len(tokens)}
            report={'status':'PASS','rank':rank,'contract_sha256':sha,'archive_sha256':file_digest(dest),**details}
            checked_document(a.out/f'rank-{rank:02d}.json',report)
            reports.append(report)
            print(f'{a.phase}: {sum(r["scene_count"] for r in reports)}/1577 scenes',flush=True)
    if sum(r['scene_count'] for r in reports)!=1577:
        raise ValueError('Missing shifted native development cases')
    metadata={'status':'PASS','contract_sha256':sha,'rows':1577,'phase':a.phase,
              'native_manifest_sha256':file_digest(Path(manifest)),'elapsed_seconds':time.monotonic()-start}
    if a.phase=='geometry':
        metadata.update(unique_native_commands=sum(r['unique_native_commands'] for r in reports),
                        max_saved_default_metric_error=max(r['max_saved_default_metric_error'] for r in reports),
                        max_native_default_geometry_error=max(r['max_native_default_geometry_error'] for r in reports),
                        checked_official_default_scenes=1577)
    else:
        metadata.update(metrics=list(METRICS),official_v2_excluding_two_frame_ec=True,
                        unique_native_commands_by_target=np.asarray([r['unique_native_commands_by_target'] for r in reports]).sum(0).tolist())
    # Timings may differ on a retry after shard verification.
    from pack_labels import atomic_json
    atomic_json(a.out/'PASS.json',metadata)
    print(json.dumps(metadata),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('geometry','score'))
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=48)
    a=p.parse_args()
    if not 1<=a.workers<=64:
        raise ValueError('Invalid CPU worker allocation')
    _,sha=read_contract()
    run(a,sha)


if __name__=='__main__':
    main()
