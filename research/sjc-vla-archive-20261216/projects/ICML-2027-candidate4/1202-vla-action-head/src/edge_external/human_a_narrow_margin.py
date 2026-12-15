"""Freeze, export and physically score two narrower same-weight human A readouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from human_a_narrow_actor import PACKAGE, PROPOSALS, TASK, load_policy
import human_a_narrow_actor as deployment
from anchor_explore import read, unchanged, validated_score
from bc_expand import array, bind
from human_a_v1_hug_only import HOME as PRIOR, float_bits
from human_v2_reactive import score_paths
from human_v2_reactive_paired import verify_per_scene
from navhard_a_search import inputs
from navhard_selector_actor import checked
from navhard_selector_fit import intervals
from run_shared import Readout, SharedForward


HOME = TASK / 'runtime/edge-external/human-a-narrow-margin'
PROGRAM = Path(__file__).resolve()
ACTOR = Path(deployment.__file__).resolve()
BASE = {'e10-a00': (.001, 0.), 'e10-a25': (.001, 1/4), 'e10-a33': (.001, 1/3)}
RULES = {**BASE, **{label: (epsilon, 1/3) for label, epsilon in PROPOSALS.items()}}
PLAN = TASK / 'research/edge-human-a-narrow-margin.md'
ASSETS = PACKAGE / 'shared-models.json'
GROUP = 'c4-vla1202-human-a-narrow'
PREFIX = 'c4-e4-human-a-narrow-'


def checkpoint(label):
    return HOME / 'policies' / f'{label}.json'


def freeze():
    prior = PRIOR / 'v1-accepted.json'
    prior_record = read(prior)
    models = read(ASSETS)
    data = {
        'study_pre_registration': bind(PLAN), 'prior_A_v1': bind(prior), 'shared_package': bind(ASSETS),
        'numeric_assets': models['numeric_assets'], 'common_forward': bind(PACKAGE / 'run_shared.py'),
        'actor': bind(ACTOR), 'protocol': 'physical NAVSIM v1 NAVTEST',
        'controls': {name: {'forecast': prior_record['forecasts'][name], 'native': {
            'path': prior_record['NAVTEST_v1'][name]['native_receipt'],
            'sha256': prior_record['NAVTEST_v1'][name]['native_receipt_sha256']}} for name in BASE},
        'additional_strategies': {name: {'epsilon': epsilon, 'alpha': 1/3} for name, epsilon in PROPOSALS.items()},
        'predeclared_hug_precedence': list(PROPOSALS), 'v1_minimum': 94., 'maximum_conditional_HUG': 1,
        'external_release': 'Only after the eligible previous A and both eligible B alternatives miss HD .45; no true qualifying NavSafe DS 70 observed',
        'no_NavHard_for_A': True,
    }
    unchanged(HOME / 'frozen.json', data)
    for name, epsilon in PROPOSALS.items():
        unchanged(checkpoint(name), {'label': name, 'numeric_assets': data['numeric_assets'],
                  'implementation': data['common_forward'], 'readout': {'score_columns': ['v1'],
                  'epsilon': epsilon, 'alpha': 1/3}})
    return data


def commands(rows):
    torch.set_num_threads(1)
    frozen = read(HOME / 'frozen.json')
    mapper, _, state = inputs('TEST')
    forward = SharedForward(frozen['numeric_assets'])
    rules = [Readout(('v1',), epsilon, alpha) for epsilon, alpha in RULES.values()]
    output = np.empty((len(rows), len(rules), 8, 3), np.float32)
    for start in range(0, len(rows), 24):
        section = rows[start:start + 24]
        x = mapper.gather(section)
        aux = torch.from_numpy(np.asarray(state[section]).copy())
        for i in range(len(section)):
            issued = forward.for_readouts(x['z'][i:i+1], x['query'][i:i+1], aux[i:i+1], rules)
            output[start + i] = torch.cat(issued).numpy()
    return output


def fixture(expected=None):
    frozen = freeze()
    torch.set_num_threads(1)
    fixture_path = PACKAGE.parent / 'edge-g2-94-92/example-features.npz'
    controls = {name: read(checked(pair['forecast'])) for name, pair in frozen['controls'].items()}
    models = {name: load_policy(checkpoint(name)) for name in PROPOSALS}
    forward = SharedForward(frozen['numeric_assets'])
    rules = [Readout(('v1',), epsilon, alpha) for epsilon, alpha in RULES.values()]
    with np.load(fixture_path, allow_pickle=False) as sample:
        z, q, aux = (torch.from_numpy(sample[name]) for name in ('z','query','aux'))
        for i, token in enumerate(sample['tokens'].tolist()):
            features = (z[i:i+1], q[i:i+1], aux[i:i+1])
            values = [x.numpy()[0] for x in forward.for_readouts(*features, rules)]
            witnesses = [track[token] for track in controls.values()]
            witnesses.extend(actor(*features).numpy()[0] for actor in models.values())
            if any(not np.array_equal(float_bits(a), float_bits(b)) for a,b in zip(values,witnesses,strict=True)):
                raise ValueError('Causal feature fixture disagrees with the signed v1 reference or exact actor')
            if expected and any(not np.array_equal(float_bits(values[tuple(RULES).index(name)]), float_bits(target[token]))
                                for name,target in expected.items()):
                raise ValueError('Native complete issued prediction differs from the selected online actor')
    receipt = {'frozen': bind(HOME/'frozen.json'), 'actual_inputs': bind(fixture_path), 'frames': len(z),
               'controls_bitwise': list(BASE), 'new_actors_bitwise': list(PROPOSALS)}
    if expected:
        receipt['compared_full_exports'] = list(expected)
    unchanged(HOME/('export-fixture.json' if expected else 'engineering.json'), receipt)


def changes(left, right):
    planar = np.linalg.norm(left[...,:2]-right[...,:2],axis=-1).max(1)
    return {'exactly_same_float32_command': int(np.all(float_bits(left)==float_bits(right),axis=(1,2)).sum()),
            'above_1cm': int((planar > .01).sum()), 'above_0.5m': int((planar > .5).sum()),
            'mean_peak_xy_m': float(planar.mean()), 'max_peak_xy_m': float(planar.max())}


def export():
    frozen = freeze()
    mapper, names, _ = inputs('TEST')
    ordered = np.argsort(mapper.coordinates[:,0], kind='stable')
    workers = 10
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        issued = np.concatenate(list(pool.map(commands,np.array_split(ordered,workers))))[np.argsort(ordered)]
    if issued.shape != (12146,len(RULES),8,3) or len(set(names)) != 12146 or not np.isfinite(issued).all():
        raise ValueError('Require full unique physical NAVTEST inputs')
    paths = dict(zip(RULES,issued.transpose(1,0,2,3),strict=True))
    for name, original in frozen['controls'].items():
        known = read(checked(original['forecast']))
        if not np.array_equal(float_bits(paths[name]),float_bits([known[token] for token in names])):
            raise ValueError('Full shared-forward baseline differs from its previously scored physical command: '+name)
    forecasts = {}
    for name in PROPOSALS:
        p = HOME/'TEST'/f'{name}.json'
        unchanged(p,dict(zip(names.tolist(),paths[name].tolist(),strict=True)))
        forecasts[name] = bind(p)
    fixture({name: read(checked(signed)) for name,signed in forecasts.items()})
    comparisons = [(name,base) for name in PROPOSALS for base in BASE] + [tuple(PROPOSALS)]
    unchanged(HOME/'TEST/exports.json', {'predictions': forecasts, 'actual_frames':12146,
              'bitwise_previous_command_paths': {name: row['forecast'] for name,row in frozen['controls'].items()},
              'same_commands_and_physical_differences': {f'{a} vs {b}': changes(paths[a],paths[b]) for a,b in comparisons},
              'exact_single_observation_fixture':bind(HOME/'export-fixture.json')})


def score():
    frozen = freeze()
    exports = read(HOME/'TEST/exports.json')
    target = HOME/'TEST/v1'
    score_paths('TEST','v1',target,exports['predictions'])
    tokens, logs = (array('TEST', k).astype(str) for k in ('token','session'))
    if (len(tokens),len(set(tokens)),len(set(logs))) != (12146,12146,44):
        raise ValueError('Unexpected paired official NAVTEST evaluation population')
    sources = {**frozen['controls'], **{name: {'forecast': signed,'native':bind(target/'complete.json')}
                                     for name,signed in exports['predictions'].items()}}
    values, receipts = {}, {}
    for name, source in sources.items():
        native = validated_score(checked(source['native']),name,source['forecast']['sha256'],'v1')
        summary, metric, table, rows = verify_per_scene(source['native'],name,'v1')
        if not table.index.is_unique or set(table.index)!=set(tokens) or summary['scenes']!=12146:
            raise ValueError('Unexpected native NAVTEST score membership')
        values[name] = 100*table.loc[tokens].select_dtypes(include='number')
        if not np.isclose(values[name]['score'].mean(),metric['value'],atol=1e-8,rtol=0):
            raise ValueError('Native v1 failed per-request recomposition')
        receipts[name] = {**native,'per_scene':rows,'column_means':values[name].mean().to_dict()}
    compare = [(name,base) for name in PROPOSALS for base in BASE] + [tuple(PROPOSALS)]
    paired = {f'{a} vs {b}': {metric: intervals((values[a][metric]-values[b][metric]).to_numpy(),logs)
                              for metric in values[a].columns} for a,b in compare}
    nomination = next((name for name in PROPOSALS if receipts[name]['value']>=94.),None)
    unchanged(HOME/'v1-accepted.json',{'scenes':12146,'recordings':44,'physically_scored':receipts,'paired_recording_ci95':paired,
              'new_predicted_commands':exports['predictions'],'command_comparisons':exports['same_commands_and_physical_differences'],
              'pre_registered_selection':nomination,'selected_actor':bind(ACTOR) if nomination else None,
              'selected_checkpoint':bind(checkpoint(nomination)) if nomination else None,
              'closure_not_yet_authorized_by_v1_alone':True,'frozen':bind(HOME/'frozen.json')})
    print({name: receipts[name]['value'] for name in RULES},flush=True)


def submit():
    fixture()
    signatures = [PROGRAM,ACTOR,HOME/'frozen.json',HOME/'engineering.json',PLAN,ASSETS,
                  PACKAGE/'run_shared.py', TASK/'src/score_policies.py', *(checkpoint(name) for name in PROPOSALS)]
    builds = {}
    for phase, parents, required, cpus, ram in (
            ('export', (), HOME/'engineering.json',12,96),
            ('score', ('export',), HOME/'TEST/exports.json',18,110)):
        ident = PREFIX+phase
        args = [sys.executable,'-B','src/edge_cluster/submit.py',ident,'--group',GROUP,'--gpus','0','--cpus',str(cpus),
                '--mem',str(ram),'--priority','4','--require-input',str(required)]
        for owner in parents:
            args.extend(('--after',PREFIX+owner))
        for path in signatures:
            args.extend(('--code',str(path)))
        args.extend(('--','env','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                     'PYTHONDONTWRITEBYTECODE=1','{python}','-Bu',str(PROGRAM),phase))
        old = TASK/'records/edge-cluster/tasks'/f'{ident}.json'
        if not old.is_file():
            subprocess.run(args,cwd=TASK,check=True,capture_output=True,text=True)
        builds[ident]=bind(old)
    unchanged(HOME/'queued.json',{'tasks':builds,'GPU_allocated':0,'NAVTEST_v1_only':True})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    options = {'freeze':freeze,'fixture':fixture,'submit':submit,'export':export,'score':score}
    parser.add_argument('phase',choices=options)
    options[parser.parse_args().phase]()
