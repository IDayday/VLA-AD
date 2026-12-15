"""Measure real proposal rankings on the same matched native source observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import lzma
import multiprocessing
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

from gtrs_teacher_source import TASK, read, write
import offset_native_cache as native
from offset_native_action_labels import signed
from offset_native_expanded import ROOT as SOURCE, ROSTER, read_role, observation_memmap, num_correct_camera_capture
from source_clearance_screen import recording_bootstrap


OUT = native.OUT/'human-reactive-value'
PLAN = TASK/'research/edge-external-human-reactive-value.md'
QUALIFIED = TASK/'runtime/edge-target-explore/human-navhard-columns/TEST/native/complete.json'
ASSETS = TASK/'runtime/edge-target-explore/human-same-anchor-ab/numeric-assets.json'
TARGET = TASK/'src/edge_target_explore'
ROLES = {'fit':64,'design':32,'confirm':48}
RULES = tuple({'column':'joint','epsilon':v,'alpha':0.0} for v in (.001,.0025))
ARMS = ('native_shifted', 'same_issued_in_wrong_parent')
COLS = ('source_Diagnostic_noEC', 'no_at_fault_collisions', 'drivable_area_compliance', 'ego_progress',
        'time_to_collision_within_bound')
_NET = _CORE = _FEATURES = _NATIVE = None


def lock():
    OUT.mkdir(exist_ok=True)
    qualified = read(QUALIFIED)
    choices = ('joint-e10-a00','joint-e25-a00')
    if (not qualified['full_split_covered'] or qualified['scenes'] != 12146
            or any(qualified['models'][k]['value'] < 94 for k in choices)):
        raise ValueError('Both exact shared-human joint-hard readouts require established official v1')
    by_role = {}
    roster = read(ROSTER)['full']
    for role, n in ROLES.items():
        parent = SOURCE/role/'early'
        proof = {k: parent/k/'complete.json' for k in ('true','wrong')}
        if any(read(r)['human_penalty_filter_for_this_comparison'] for r in proof.values()):
            raise ValueError('The matched source world requires exactly the same no-human-filter IDM')
        rows = read_role(role)
        ids = roster[role]['stages']['early'][:n]
        recordings = {rows[i]['recording'] for i in ids}
        by_role[role] = {'source_index':ids, 'recordings':sorted(recordings), 'states':{k:native.bind(p) for k,p in proof.items()}}
    if any(set(x['recordings']) & set(y['recordings']) for x,y in combinations(by_role.values(),2)):
        raise ValueError('Proposal ranking evaluation must hold out associated recordings')
    certify = {'physically_same_shared_human_assets':native.bind(ASSETS), 'plan':native.bind(PLAN), 'frozen_source':native.bind(ROSTER),
          'source_roles':by_role, 'qualified_base':native.bind(QUALIFIED),
          'existing_rules':{k:qualified['models'][k]['value'] for k in choices}, 'rule':RULES,
          'native_label_arms':ARMS, 'no_labels_used_in_candidate_selection':True}
    path = OUT/'input.json'
    if path.is_file() and read(path) != certify:
        raise ValueError('The pre-exposure proposal supervision routes have changed')
    if not path.is_file():
        write(path, certify)


def setup(role):
    global _NET,_CORE,_FEATURES,_NATIVE
    torch.set_num_threads(1)
    sys.path.insert(0,str(TARGET))
    from human_anchor_assets import load_ensemble

    assets = read(OUT/'input.json')['physically_same_shared_human_assets']
    signed(assets)
    _NET,_CORE = load_ensemble({'path':str(ASSETS),'sha256':assets['sha256']})
    _FEATURES = observation_memmap(role)
    _NATIVE = native.runtime()(2, navhard=True)


@torch.inference_mode()
def candidates(i, side):
    observed = _NET.original.model.observations(*native.model_inputs(_FEATURES,i,side))
    refs = torch.stack([model(*observed) for model in _NET.original.references],dim=1)
    reference = _NET.core.decode(_NET.core.encode(refs).mean(1)).numpy()
    table = []
    for seed, head in _NET.generators.items():
        activations = []
        def capture(_, x):
            activations.append(x[0])
        hook = head.value[-1].register_forward_pre_hook(capture)
        try:
            raw, logits = head(*observed)
        finally:
            hook.remove()
        if len(activations) != 1 or activations[0].shape != (1,64,192):
            raise ValueError('Unexpected internal existing value input or extra proposal pass')
        # Verify this is the exact input of the two-line frozen score, including its v1 row.
        if not torch.equal(head.value[-1](activations[0]),logits):
            raise ValueError('Captured activations are not the exact original v1/v2 readout')
        poses = np.concatenate((raw.numpy(),reference[:,None]),axis=1)
        prob = logits.sigmoid().numpy()
        base = []
        for rule in RULES:
            chosen = _NET.original.apply(poses, prob, rule)
            ids = np.flatnonzero((raw.numpy()[0].view(np.uint32)==chosen[0].view(np.uint32)).all(axis=(1,2)))
            if not len(ids):
                raise ValueError('Alpha zero must emit an actual existing proposal')
            base.append(int(ids[0]))
        table.append((seed,raw.numpy()[0],logits.numpy()[0],activations[0].numpy()[0],base))
    return table, reference


def selected_slots(poses, probs, base):
    v1 = probs[:,0]
    distance = np.linalg.norm(poses[:,:,:2]-poses[base[0],:,:2],axis=-1).mean(-1)
    near = [int(i) for i in np.argsort(-distance,kind='stable') if v1[i] >= v1.max()-.004]
    ordered = dict.fromkeys([*base,*near,*np.argsort(-v1,kind='stable').tolist()])
    return tuple(ordered)[:3]


def read_world(sealed,row,i,mode):
    ticket = read(signed(sealed['episode_receipts'][row['moved']['token']]))
    case = ticket['cache_evidence']
    side = 'moved' if mode=='true' else 'clean'
    time = row['initial_states'][native.SCOPES.index(side)]['timestamp']
    if ((ticket['source_index'],ticket['recording'],case['real_source_token'],case['absolute_t0_us'])
            != (i,row['recording'],row[side]['token'],time) or not ticket['explicit_no_human_filter']
            or case['source_frame_type'] != ('SYNTHETIC' if mode == 'true' else 'ORIGINAL')):
        raise ValueError('Matched true/parent replay has the wrong physical camera pose, token or human filter')
    cache = signed(case['exact_cache'])
    return case['exact_cache'],lzma.decompress(cache.read_bytes())


def evaluate(paths,payload):
    # Reuse physically identical candidate commands only within this one frozen state.
    checked = {}
    output = []
    for command in paths:
        key = command.tobytes()
        if key not in checked:
            got = native.play(payload,command,_NATIVE,skip_oracle=True,trace=False)
            if got['same_local_input_command_sha256'] != native.json_sha(command.tolist()):
                raise ValueError('Native replay saw a different local numerical command')
            entries = [got['source_Diagnostic_noEC'],*[got['native_components'][x] for x in COLS[1:]]]
            checked[key] = (entries,got['actual_ego_states_sha256'])
        output.append(checked[key])
    return np.asarray([r[0] for r in output]),[r[1] for r in output],len(checked)


def one(job):
    i,row,state = job
    camera = {'source_index':i,'source_recording':row['recording'],'token':row['moved']['token'],
              'front_camera_sha256':row['front_sha'],'observation_us':row['initial_states'][1]['timestamp']}
    heads,_ = candidates(i,'moved')
    paths,logits,values,slots,matches,seeds = [],[],[],[],[],[]
    for seed,poses,score,latent,base in heads:
        probabilities = torch.from_numpy(score).sigmoid().numpy()
        ids = list(selected_slots(poses,probabilities,base))
        paths.append(poses[ids]); logits.append(score[ids]); values.append(latent[ids])
        slots.append(ids); matches.append([ids.index(s) for s in base]); seeds.append(seed)
    all_paths = np.asarray(paths)
    items = all_paths.reshape(-1,8,3)
    scores,physical,proof,calls = [],[],{},[]
    begin = monotonic()
    for mode in ('true','wrong'):
        signature,payload = read_world(state[mode],row,i,mode)
        observed,executed,count = evaluate(items,payload)
        scores.append(observed.reshape(len(seeds),3,len(COLS)))
        physical.append(executed)
        calls.append(count)
        proof[mode] = signature
    return (all_paths,np.asarray(logits),np.asarray(values),np.asarray(slots),np.asarray(matches),np.asarray(scores),
            {**camera,'native_cache':proof,'realized_states_sha256':physical,'one_command_bank_sha256':native.json_sha(items.tolist()),
             'unique_native_calls':calls,'native_wall_s':monotonic()-begin,'seeds':seeds})


def measure(labels, logits, base, states):
    names = tuple(s['source_recording'] for s in states)
    actual, wrong = labels[:,0,...,0], labels[:,1,...,0]
    selected = np.take_along_axis(actual,base,axis=2)
    opportun = 100*(actual.max(2,keepdims=True)-selected)
    a,b = np.triu_indices(3,1)
    differences = actual[:,:,a]-actual[:,:,b]
    fixed = logits[...,1]
    before = fixed[:,:,a]-fixed[:,:,b]
    other = wrong[:,:,a]-wrong[:,:,b]
    reliable = np.abs(differences)>.03
    report = {'scene_count':len(names),'source_recordings':len(set(names)),
              'native_per_scene_candidate_head_gaps_over_3pp':int(((actual.max(2)-actual.min(2))>.03).sum()),
              'reliable_pairs_over_3pp':int(reliable.sum()),'candidate_pairs':int(reliable.size),
              'candidate_pair_order_correct_frozen_v2':float(np.mean((before*differences)[reliable]>0)) if reliable.any() else None,
              'candidate_pair_order_correct_wrong_state':float(np.mean((other*differences)[reliable]>0)) if reliable.any() else None,
              'mean_unique_native_per_scene':np.mean([s['unique_native_calls'] for s in states],axis=0).tolist()}
    if len(set(names))>1:
        report['same_scene_max3_minus_original_joint_hard_per_head'] = [
            {'mean_pp':float(r.mean()),**recording_bootstrap(r,np.asarray(names))} for r in opportun.mean(1).T]
    return report


def source(role,limit=None):
    sealed = read(OUT/'input.json')['source_roles'][role]
    num_correct_camera_capture(role)
    rows = read_role(role)
    worlds = {k:read(signed(s)) for k,s in sealed['states'].items()}
    ids = sealed['source_index'][:limit]
    items = [(i,rows[i],worlds) for i in ids]
    before = monotonic()
    if limit is None:
        with ProcessPoolExecutor(max_workers=min(12,len(os.sched_getaffinity(0))),initializer=setup,
                initargs=(role,),mp_context=multiprocessing.get_context('spawn')) as pool:
            received = list(pool.map(one,items,chunksize=3))
    else:
        setup(role)
        received = list(map(one,items))
    paths,logits,hidden,slots,bases,values = [np.stack(v) for v in zip(*(r[:6] for r in received),strict=True)]
    records = [r[-1] for r in received]
    folder = OUT/(role if limit is None else role+'-engineering')
    folder.mkdir(exist_ok=True)
    data = folder/'proposal-supervision.npz'
    with data.with_suffix('.pending').open('wb') as stream:
        np.savez_compressed(stream,local_se2=paths,frozen_logits=logits,last_value_input=hidden,slot_ids=slots,
                            base=bases,native=values,source_index=np.asarray(ids))
    data.with_suffix('.pending').replace(data)
    measured = measure(values,logits,bases,records)
    write(folder/'complete.json', {'frozen_input':native.bind(OUT/'input.json'), 'recordings':records,'score_columns':COLS,
          'data':native.bind(data),'role':role,'measurement':measured,'seconds':monotonic()-before,
          'true_vs_wrong_have_identical_numeric_shifted_commands':True})
    print(role, measured, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role',choices=('prepare',*ROLES))
    cli.add_argument('--limit',type=int)
    args = cli.parse_args()
    if args.role=='prepare':
        lock()
    else:
        source(args.role,args.limit)
