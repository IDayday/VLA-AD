"""Compare learning a global whole-command mean from realized or member rewards."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import multiprocessing
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

from gtrs_teacher_source import TASK, read, write
import human_reactive_value as reactive
import offset_native_cache as src
from offset_native_action_labels import signed
from offset_native_expanded import ROOT as ARCHIVE, ROSTER, observation_memmap, read_role, num_correct_camera_capture
from source_clearance_screen import recording_bootstrap


OUT = src.OUT/'human-issued-ensemble-weights'
PLAN = TASK/'research/edge-human-b-issued-ensemble-weights.md'
PACKAGE = TASK/'delivery/edge-g2-ab-human'
FIXTURE = TASK/'delivery/edge-g2-94-92/example-features.npz'
ROLES = {'fit':256,'design':128,'confirm':256}
RULES = ({'column':'v1','epsilon':.001,'alpha':0.0},{'column':'joint','epsilon':.008,'alpha':1/3})
WEIGHTS = np.concatenate((np.full((1,6),1/6), np.full((6,6),1/9)+np.eye(6)/3)).astype(np.float32)
_FORWARD = _FEATURES = None


def qualified():
    assets = read(PACKAGE/'shared-models.json')
    exact = [TASK/'runtime/edge-target-explore/human-same-anchor-ab/selected-transfer/frozen.json',
             TASK/'runtime/edge-target-explore/human-same-anchor-ab/B-exact-TEST.json']
    a,b = [read(p) for p in exact]
    if (assets['numeric_assets']!=a['shared_numeric_assets'] or assets['numeric_assets']!=b['shared_numeric_assets']
            or b['causal_population']!=12146 or not b['same_output_for_every_observation_bitwise']
            or assets['readout']!={'A':{'alpha':0.,'epsilon':.001,'score_columns':['v1']},
                                   'B':{'alpha':1/3,'epsilon':.008,'score_columns':['v1','v2']}}):
        raise ValueError('Need the exact current human A and historical joint-six B path')
    verify = [src.TASK/a['forecast']['path'],src.TASK/b['B_exact_prior_forecasts']['path']]
    for candidate, ref in zip(verify,(a['forecast'],b['B_exact_prior_forecasts']),strict=True):
        if src.digest(candidate)!=ref['sha256']:
            raise ValueError('The prior true full prediction output changed')
    return assets,verify


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    assets, verified = qualified()
    enrolment = read(ROSTER)['full']
    roles = {}
    for role,count in ROLES.items():
        manifest = enrolment[role]
        selected = (manifest['selection']['fixed_representative'] if role=='fit' else manifest['stages']['early'][:count])
        rows = read_role(role)
        paths = {side:ARCHIVE/role/'early'/side/'complete.json' for side in ('true','wrong')}
        acceptance = {k:read(p) for k,p in paths.items()}
        if (len(selected)!=count or len(set(selected))!=count or any(
                rows[i]['moved']['token'] not in acceptance[side]['episode_receipts'] for side in paths for i in selected)):
            raise ValueError('Every paired original and true offset must have a correctly reconstructed native cache')
        roles[role] = {'indices':selected,'recordings':sorted({rows[i]['recording'] for i in selected}),
                      'native_states':{k:src.bind(v) for k,v in paths.items()}}
    if any(set(a['recordings'])&set(b['recordings']) for a,b in combinations(roles.values(),2)):
        raise ValueError('No source recording may overlap across fit, design and independent confirmation')
    stamp = {'A_and_historical_B':src.bind(PACKAGE/'shared-models.json'),'numeric_assets':assets['numeric_assets'],
             'official_A_B_predictions':[src.bind(p) for p in verified],'source_split':roles,'published_protocol':src.bind(PLAN),
             'geometric_output_weights':WEIGHTS.tolist(),'declared_training_budget_native_calls_per_state':7,
             'weight_choice_uses_both_same_pair_states_equally':True}
    path = OUT/'frozen.json'
    if path.is_file() and read(path)!=stamp:
        raise ValueError('The source protocol is immutable before source replay')
    if not path.is_file():
        write(path,stamp)


def start(role=None):
    global _FORWARD,_FEATURES
    torch.set_num_threads(1)
    sys.path.insert(0,str(PACKAGE))
    from run_shared import SharedForward
    exact = read(OUT/'frozen.json')
    _FORWARD = SharedForward(exact['numeric_assets'])
    if role is not None:
        _FEATURES = observation_memmap(role)
        reactive._NATIVE = src.runtime()(2,navhard=True)


def aggregate(members,geometry):
    medoid,_ = geometry.medoid(members)
    equally = geometry.se2_mean(members,medoid)
    positions = np.einsum('km,nmtd->nktd',WEIGHTS[1:],members[..., :2])
    angles = members[...,2]
    sine = np.einsum('km,nmt->nkt',WEIGHTS[1:],np.sin(angles))
    cosine = np.einsum('km,nmt->nkt',WEIGHTS[1:],np.cos(angles))
    heading = np.where(np.hypot(sine,cosine)>1e-8,np.arctan2(sine,cosine),medoid[:,None,:,2])
    chosen = np.concatenate((positions,heading[...,None]),axis=-1).astype(np.float32)
    return np.concatenate((equally[:,None],chosen),axis=1)


@torch.inference_mode()
def predict(z,q,aux,using_both=False):
    net = _FORWARD.ensemble
    observed = net.original.model.observations(z,q,aux)
    seen = torch.stack([x(*observed) for x in net.original.references],dim=1)
    guidance = net.core.decode(net.core.encode(seen).mean(1)).numpy()
    rows = [[] for _ in RULES]
    for model in net.generators.values():
        posed,logits = model(*observed)
        slots = np.concatenate((posed.numpy(),guidance[:,None]),axis=1)
        for j,rule in enumerate(RULES):
            if using_both or j == 1:
                rows[j].append(net.original.apply(slots,logits.sigmoid().numpy(),rule))
    b = np.stack(rows[1],axis=1)
    magnitudes = aggregate(b,_FORWARD.geometry)
    if using_both:
        a = np.stack(rows[0],axis=1)
        center,_ = _FORWARD.geometry.medoid(a)
        return b,magnitudes,_FORWARD.geometry.se2_mean(a,center)
    return b,magnitudes


def verify_both():
    start()
    freeze = read(OUT/'frozen.json')
    expected = [read(signed(a)) for a in freeze['official_A_B_predictions']]
    with np.load(FIXTURE,allow_pickle=False) as fixture:
        seen = fixture['tokens'].tolist()
        inp = [torch.from_numpy(fixture[k]) for k in ('z','query','aux')]
    for j,token in enumerate(seen):
        _,b,a = predict(*(x[j:j+1] for x in inp),using_both=True)
        if not np.array_equal(a[0],np.asarray(expected[0][token],np.float32)) or not np.array_equal(
                b[0,0],np.asarray(expected[1][token],np.float32)):
            raise ValueError('Equal weighting did not reproduce both previously certified real A/B readouts')
    angles = np.zeros((1,6,8,3),np.float32)
    angles[0,:3,:,2], angles[0,3:,:,2] = np.pi-.015,-np.pi+.015
    if not np.allclose(np.abs(aggregate(angles,_FORWARD.geometry)[0,:,:,2]),np.pi,atol=.02):
        raise ValueError('Yaw averaging must stay circular across the pi boundary')
    return {'true_existing_source_A_B_identity_cases':seen,'exact_actual_A_B_command_bitwise':True,
            'exact_circular_wrap_check':True,'fixture':src.bind(FIXTURE)}


def native_case(item):
    i,row,world,collect = item
    saved,stats = [],[]
    states = []
    for side in src.SCOPES:
        group, candidate = predict(*src.model_inputs(_FEATURES,i,side))
        both = np.concatenate((candidate,group),axis=1)[0]
        if collect:
            mode = 'true' if side=='moved' else 'wrong'
            identity,payload = reactive.read_world(world[mode],row,i,mode)
            outcome,track_count,n = reactive.evaluate(both,payload)
            stats.append(outcome)
            states.append({'side':side,'true_associated_cache':identity,'same_command_set_sha256':src.json_sha(both.tolist()),
                          'unique_actual_native_calls':n,'ego_actually_replayed':track_count})
        saved.append(both)
    return np.stack(saved),np.stack(stats) if collect else None,{'source_index':i,'recording':row['recording'],
            'front_sha256':row['front_sha'],'moved_token':row['moved']['token'],'clean_token':row['clean']['token'],
            'real_evaluator':states}


def data(role,limit=None):
    started = monotonic()
    if limit is not None:
        proof = verify_both()
    if role != 'fit' and limit is None:
        read(OUT/'choices-from-fit-only.json')
    fold = read(OUT/'frozen.json')['source_split'][role]
    roles = read_role(role)
    capture = num_correct_camera_capture(role)
    native = {n:read(signed(p)) for n,p in fold['native_states'].items()}
    indices = fold['indices'][:limit]
    items = [(i,roles[i],native,limit is None or j<2) for j,i in enumerate(indices)]
    if limit is None:
        with ProcessPoolExecutor(max_workers=min(14,len(os.sched_getaffinity(0))),initializer=start,
                                 initargs=(role,),mp_context=multiprocessing.get_context('spawn')) as pool:
            rows = list(pool.map(native_case,items,chunksize=2))
    else:
        start(role)
        rows = list(map(native_case,items))
    poses,stats,individual = zip(*rows,strict=True)
    posed = np.stack(poses)
    delta = np.linalg.norm(posed[:,:,1:7,:,:2]-posed[:,:,0:1,:,:2],axis=-1)
    output = OUT/(role if limit is None else f'{role}-engineering')
    output.mkdir(exist_ok=True)
    archive = output/'all-commands.npz'
    with archive.with_suffix('.pending').open('wb') as stream:
        np.savez_compressed(stream,actual_se2=posed,native=np.stack([s for s in stats if s is not None]),
                            source_index=indices,observation_axes=np.asarray(src.SCOPES))
    archive.with_suffix('.pending').replace(archive)
    changes = {'paired_states_with_any_1cm_change':int((delta.max((2,3))>.01).sum()),
               'max_change_m':float(delta.max()),'median_max_change_over_paths_m':float(np.median(delta.max(3))),
               'physical_changes_gt_1cm_each_weight':(delta.max(3)>.01).sum((0,1)).tolist()}
    if limit is not None:
        proof.update(real_simulated_source_pairs=sum(s is not None for s in stats),**changes)
        write(OUT/'engineering.json',proof)
    write(output/'complete.json',{'role':role,'scene_count':len(indices),'partition':src.bind(OUT/'frozen.json'),
        'inputs':src.bind(capture),'elapsed_s':monotonic()-started,'bundle':src.bind(archive),'cases':individual,
        'change_stats':changes,'same_true_physical_cache_per_state':True,'candidate_bank':(7,6),
        'native_simulations_ever_executed':sum(s['unique_actual_native_calls'] for c in individual for s in c['real_evaluator'])})
    print(role,changes,flush=True)


def values(role):
    stage = OUT/role/'complete.json'
    locked = read(stage)
    if locked['scene_count']!=ROLES[role] or locked['partition']!=src.bind(OUT/'frozen.json'):
        raise ValueError('Missing complete exact grouped source population')
    with np.load(signed(locked['bundle']),allow_pickle=False) as arrays:
        return arrays['native'][...,0].mean(1), locked


def select():
    outcomes,proof = values('fit')
    executed = outcomes[:,:7].mean(0)
    surrogate = (outcomes[:,7:]@WEIGHTS.T).mean(0)
    frozen = {'FIT_real_exact_protocol':proof['bundle'],'actual_mean_using_issued_feedback':executed.tolist(),
              'same_budget_linear_member_feedback':surrogate.tolist(),'issued_choice':int(np.argmax(executed)),
              'member_choice':int(np.argmax(surrogate)),'ties_oldest_fixed_weight_index_first':True,
              'both_actual_and_surrogate_fit_only':True,
              'full_choice_weights':{'issued':WEIGHTS[np.argmax(executed)].tolist(),'member':WEIGHTS[np.argmax(surrogate)].tolist()}}
    write(OUT/'choices-from-fit-only.json',frozen)
    print(frozen['issued_choice'],frozen['member_choice'],flush=True)


def report():
    final = read(OUT/'choices-from-fit-only.json')
    realized, substituted = final['issued_choice'],final['member_choice']
    result = {}
    for role in ('design','confirm'):
        x,proof = values(role)
        recording = np.asarray([row['recording'] for row in proof['cases']])
        score = {name:float(100*x[:,k].mean()) for name,k in (('equal',0),('issued',realized),('member',substituted))}
        comparisons = {name:{'mean':float(q.mean()),**recording_bootstrap(q,recording)}
                       for name,q in (('issued_minus_equal',100*(x[:,realized]-x[:,0])),
                       ('member_minus_equal',100*(x[:,substituted]-x[:,0])),('issued_minus_member',100*(x[:,realized]-x[:,substituted])))}
        with np.load(signed(proof['bundle']),allow_pickle=False) as archive:
            aligned = archive['native'][...,0]
        sides = {side:{name:float(100*aligned[:,j,k].mean()) for name,k in (('equal',0),('issued',realized),('member',substituted))}
                 for j,side in enumerate(src.SCOPES)}
        result[role] = {'actual_mean_IDM':score,'separate_actual_means_by_state':sides,'n':len(x),'recordings':len(set(recording)),
                       'actual_total_native_calls':proof['native_simulations_ever_executed'],
                       'verification':src.bind(OUT/role/'complete.json'),'comparisons':comparisons}
    sequence = result['confirm']['comparisons']
    progress = (realized!=substituted and sequence['issued_minus_equal']['mean']>0
                    and sequence['issued_minus_member']['mean']>0)
    write(OUT/'study-complete.json',{'frozen_source_experiment':src.bind(OUT/'frozen.json'),
           'only_fit_choice':src.bind(OUT/'choices-from-fit-only.json'),'equal_actual_A_and_B':src.bind(OUT/'engineering.json'),
           'both_real_ordinary_and_moved_count_equally':True,'available_source_targets':result,
           'deployed_weights_differ':realized!=substituted,'held_execution_support_potential_B':progress,
           'not_authorized_for_target_automatically':True})
    print(progress,result,flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('step',choices=('prepare','fit','design','confirm','select','report'))
    cli.add_argument('--limit',type=int)
    args = cli.parse_args()
    if args.step in ROLES:
        data(args.step,args.limit)
    else:
        {'prepare':prepare,'select':select,'report':report}[args.step]()
