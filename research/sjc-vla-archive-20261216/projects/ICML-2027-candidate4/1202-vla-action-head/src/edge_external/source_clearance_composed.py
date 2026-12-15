"""Validate and score a clearance readout using the actual final composed commands."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

from gtrs_teacher_actor import RELEASE
from gtrs_teacher_source import TASK, digest, read, utc, verify, write
from source_clearance_actor import Prepared, RULE, TARGET_READOUT, load_policy
from source_clearance_labels import BINDING, OUT, SOURCE, geometry, init_engine, key, load_cohort, write_array
from source_clearance_screen import fit, recording_bootstrap

ROOT = OUT / 'composed'
TEST = ROOT / 'official/TEST'
ACTOR = Path(__file__).with_name('source_clearance_actor.py')
NAME = 'clearance-composed-joint-a50'


def gather_source():
    sys.path[:0] = [str(TASK / 'src/edge_full_controls'), str(TASK / 'src')]
    from features import bound_train

    ROOT.mkdir(exist_ok=True)
    roster = ROOT / 'source-roster.json'
    if roster.exists():
        raise FileExistsError(roster)
    initial_pilot = read(OUT / 'roster.json')['rows']
    role = {row['recording']: row['split'] for row in initial_pilot}
    excluded = {row['token'] for row in initial_pilot}
    mapped, _, _, bound = bound_train('sft-g2', 'fit')
    auxiliary = np.load(SOURCE / 'fit-aux.npy', allow_pickle=False, mmap_mode='r')
    cases = load_cohort(BINDING.read_bytes(), 'TRAIN')
    per_recording = {}
    for i, token in sorted(enumerate(mapped.tokens.tolist()), key=lambda v: key('composed:' + v[1])):
        case = cases[token]
        recording = case['log_name'].rsplit('_', 2)[0]
        if token in excluded or recording not in role:
            continue
        group = per_recording.setdefault(recording, [])
        if len(group) < 64:
            group.append({'token':token, 'row':i, 'recording':recording, 'split':role[recording], 'case':case})
    ordered = sorted(per_recording, key=lambda r: key('composed-rec:' + r))
    panel = [item for level in range(64) for rec in ordered for item in per_recording[rec][level:level+1]][:3072]
    if len(panel) != 3072:
        raise ValueError('Missing disjoint raw source frames for the new composition')
    panel.sort(key=lambda r: r['row'])
    write(roster, {'rows':panel, 'registered_before_source_new_geometry':utc(), 'pilot':digest(OUT/'screen-complete.json'),
                   'behavior_rule':RULE, 'source_binding':bound, 'reuses_any_pilot_token':False})
    torch.set_num_threads(8)
    api = Prepared()
    matrix = {name:[] for name in ('poses','features','mask','slots')}
    max_error = 0.
    for start in range(0, len(panel), 48):
        rows = np.array([r['row'] for r in panel[start:start+48]])
        d = mapped.gather(rows)
        plans, features, mask, slots, scores, menu, ref = api.options(d['z'],d['query'],auxiliary[rows])
        original = api.existing_rule(np.concatenate((menu,ref[:,None]),axis=1),scores,
                                     {'column':'joint','epsilon':.008,'alpha':.5})
        max_error = max(max_error, float(np.max(np.abs(original-plans[:,0]))))
        for name, value in zip(matrix,(plans, features, mask, slots),strict=True):
            matrix[name].append(value)
    if max_error > 1e-6:
        raise ValueError('The first emitted candidate must preserve joint-a50 under the new feature path')
    output = ROOT / 'commands.npz'
    result = {field:np.concatenate(values) for field,values in matrix.items()}
    write_array(output,tokens=[r['token'] for r in panel], **result)
    write(ROOT / 'commands.json', {'actions':digest(output), 'roster':digest(roster), 'source':bound,
         'same_existing_joint_a50_max_abs_error':max_error, 'rows':len(panel),
         'multiple_candidate_scenes':int((result['mask'].sum(1)>=2).sum()), 'commands':int(result['mask'].sum())})


def label(workers):
    roster = ROOT / 'source-roster.json'
    rows = read(roster)['rows']
    input_file = ROOT / 'commands.npz'
    verify(input_file, read(ROOT/'commands.json')['actions'])
    with np.load(input_file, allow_pickle=False) as inputs:
        mask, poses = inputs['mask'], inputs['poses']
        if inputs['tokens'].tolist() != [row['token'] for row in rows]:
            raise ValueError('Changed composed source observations')
    usable = [i for i,m in enumerate(mask) if m.sum() >= 2]
    pairs = [(rows[i], poses[i,mask[i]], None) for i in usable]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'), initializer=init_engine) as pool:
        results = list(pool.map(geometry, pairs, chunksize=3))
    if len(results) != len(usable):
        raise ValueError('Incomplete composed training and held labels')
    write(ROOT/'labels.json', {'commands':digest(input_file),'roster':digest(roster),'usable':usable,'rows':results,
          'recorded_utc':utc(), 'abstaining_singleton_rows':len(rows)-len(usable)})


def train():
    file = ROOT / 'commands.npz'
    roster = ROOT / 'source-roster.json'
    proof = read(ROOT/'labels.json')
    verify(file, proof['commands'])
    verify(roster, proof['roster'])
    rows = read(roster)['rows']
    ix = proof['usable']
    subset = [rows[i] for i in ix]
    labels = proof['rows']
    if [r['token'] for r in subset] != [r['token'] for r in labels] or not all(r['raw_native_corner_dac']==r['union_corner_dac'] for r in labels):
        raise ValueError('Composed-plan geometry has a broken source/corner binding')
    with np.load(file,allow_pickle=False) as data:
        features = data['features'][ix]
        kept = data['mask'][ix]
    train_ids = np.flatnonzero([r['split']=='fit-recordings' for r in subset])
    test_ids = np.flatnonzero([r['split']=='held-recordings' for r in subset])
    if set(subset[i]['recording'] for i in train_ids)&set(subset[i]['recording'] for i in test_ids):
        raise ValueError('Recording leakage between lengthwise source holdouts')
    desired = np.zeros(kept.shape,dtype=np.float32)
    for i,record in enumerate(labels):
        desired[i,kept[i]] = record['future_clearance_m']
    model, mean, norm, predictions = fit(features, desired.clip(-3.,3.), kept, train_ids)
    y = predictions[test_ids]
    better = np.where(kept[test_ids], y, -np.inf).argmax(1)
    index = np.arange(len(better))
    selected = np.where(y[index,better]-y[:,0]>=RULE['predicted_gain_m'],better,0)
    observed = desired[test_ids]
    delta = observed[index,selected]-observed[:,0]
    rec = [subset[i]['recording'] for i in test_ids]
    intervals = recording_bootstrap(delta,rec)
    qualification = float(delta.mean())>0 and int((delta>0.05).sum())>int((delta< -0.05).sum())
    decision = {'same_source_holdout': {'scenes':len(test_ids),'eligible_recordings':len(set(rec)),
            'fit_scenes':len(train_ids),'selected_changes':int((selected!=0).sum()), 'same_scene_interval':intervals,
            'mean_change_m':float(delta.mean()), 'wins_at_5cm':int((delta>.05).sum()), 'losses_at_5cm':int((delta < -.05).sum()),
            'increased_violations':int(((observed[index,selected]<0)&(observed[:,0]>=0)).sum()),
            'avoided_violations':int(((observed[index,selected]>=0)&(observed[:,0]<0)).sum())},
            'positive_held_gain':qualification, 'actual_composed_labels_sha256':digest(ROOT/'labels.json')}
    weights = ROOT / 'student.pt'
    temp = weights.with_suffix('.pending')
    torch.save({'model':model.state_dict(),'mean':mean,'scale':norm}, temp)
    temp.replace(weights)
    write(ROOT/'fit-decision.json', decision)
    if qualification:
        deps = {str(p.relative_to(TASK)):digest(p) for p in (RELEASE/'policy.json',RELEASE/'predict.py',
                RELEASE/'edge_g2_core.py',RELEASE/'verification.json',ACTOR,TARGET_READOUT, ROOT/'fit-decision.json')}
        write(ROOT/'frozen-policy.json', {'name':NAME,'source_role':'G2 .008 joint-a50 within .35m behavior distance',
            'rule':RULE,'student':str(weights.relative_to(TASK)),'student_sha256':digest(weights),'dependencies':deps,
            'frozen_before_navtest':utc()})


def evaluate():
    if not read(ROOT/'fit-decision.json')['positive_held_gain']:
        raise ValueError('Source held labels do not support the new realized action rule')
    sys.path[:0] = [str(TASK/'src/edge_proposals'), str(TASK/'src/edge_evening'), str(TASK/'src')]
    from full_eval import external_observation
    import official

    policy = ROOT/'frozen-policy.json'
    model = load_policy(policy)
    data, aux, binding = external_observation('sft-g2','TEST')
    if len(aux)!=12146:
        raise ValueError('The clearance head needs the full NAVTEST v2 population')
    results = []
    torch.set_num_threads(8)
    for start in range(0,len(aux),48):
        ids = np.arange(start,min(start+48,len(aux)))
        x = data.gather(ids)
        results.append(model(x['z'],x['query'],aux[ids]).numpy())
    output = np.concatenate(results)
    TEST.mkdir(exist_ok=True,parents=True)
    path = TEST/(NAME+'.json')
    tmp = path.with_suffix('.pending')
    with tmp.open('w') as handle:
        json.dump(dict(zip(data.tokens.tolist(),output.tolist(),strict=True)),handle,allow_nan=False,separators=(',',':'))
    tmp.replace(path)
    write(TEST/'exports.json',{'rows':len(aux),'bound':digest(policy),'files':{NAME:digest(path)},'aliases':{NAME:NAME},'source_binding':binding})
    official.ROOT = ROOT
    official.score('TEST','v2')
    proof = read(TEST/'v2-verified.json')
    value = proof['scores'][NAME]
    write(TEST/'B-decision.json',{'name':NAME,'rows':proof['rows'],'score_v2':value,'qualifies':value>=92.,
         'actor':digest(ACTOR),'policy':digest(policy),'native':digest(TEST/'v2-verified.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','label','fit','navtest'))
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    if args.action == 'label':
        label(args.workers)
    else:
        {'prepare':gather_source,'fit':train,'navtest':evaluate}[args.action]()
