"""Replay the deployed six-DrivoR A on the full team PPU NavSafe scene list."""

from collections import Counter
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import bc_final_navsafe as shared
import gtrs_teacher_navsafe as native
from gtrs_teacher_source import TASK, digest, read, utc, verify, write
from interleave_campaigns import NAV_SRC
from navsafe_expert_comparison import EXPERT_NAMES, verify as verify_native
from navsafe_hard_reference import OLD_NAMES
from navsafe_runner import actions
from policy import HERE, RUNTIME
from promote_navsafe_balanced import task_file
from source_clearance_screen import recording_bootstrap
from submit_campaign import BASELINE, SECOND_DLC, submit


NAME = 'six-drivor-v1-e25-a17'
EVAL = 'v1-e25-a17'
BASE = 'c4-e4-navsafe-six-final-a-'
HUG = 'c4-e4-hug-common-node-fallback-A-full'
B_FULL = 'c4-e4-navsafe-ensemble-final-b-matched-full-bc-control-v1'
PLAN = TASK/'research/edge-external-six-final-a-navsafe.md'
ROOT = RUNTIME/'navsafe'
HOME = ROOT/'six-final-a'
B = ROOT/'ensemble-final-b'
SINGLE = ROOT/'bc-final-b'
READY = HOME/'A-eligible.json'
LOCK = HOME/'actor.json'
QUEUE = HOME/'shared-schedule.json'
APPROVED = HOME/'start-full-after-no-alternate.json'
ADAPTER = ('six_final_a_navsafe.py', 'six_final_a_navsafe_scene.py', 'six_final_a_navsafe.sh',
           'bc_final_navsafe.py', 'gtrs_teacher_navsafe.py', 'local_c4_entry.py', 'actor_extension.py')
SCRIPT = HERE/ADAPTER[2]
DELIVERY = TASK/'delivery/edge-g2-ab-six'
ENTRY = TASK/'runtime/edge-evening/policies'/NAME/'hug-entry.json'
RAW = ROOT/'proposal-ensemble-engineering/dsw-v1/cache/rank-00/proposal-ensemble-live-first.npz'
CASES = native.CASES


def project_file(reference):
    path = TASK/reference['path']
    verify(path, reference['sha256'])
    return path


def register_identity():
    HOME.mkdir(exist_ok=True, parents=True)
    models = read(DELIVERY/'models.json')['deployable_roles']
    package = read(DELIVERY/'evidence.json')
    if project_file(package['models']) != DELIVERY/'models.json':
        raise ValueError('The delivered deployment table changed')
    choice = models['A']
    release = package['roles']['A']
    command = choice['command_rule']
    if (choice != release['identity'] or choice['strategy'] != NAME or choice['evaluation_arm'] != EVAL
            or command != {'aggregate': 'SE(2) mean', 'alpha': 1/6, 'column': 'v1', 'epsilon': .0025, 'reference': 'three DrivoR'}):
        raise ValueError('Use only the delivered six-DrivoR A as qualified')
    plugin, policy = (project_file(choice[k]) for k in ('actor','policy'))
    runtime = read(ENTRY)
    if (runtime['method'] != NAME or Path(runtime['plugin']) != plugin or Path(runtime['weights']) != policy
            or runtime['plugin_sha256'] != choice['actor']['sha256'] or runtime['weights_sha256'] != choice['policy']['sha256']):
        raise ValueError('NavSafe must use the same frozen policy and actor as HUG')
    settings = read(policy)
    if settings['name'] != EVAL or settings['rule'] != {'alpha': 1/6, 'column': 'v1', 'epsilon': .0025}:
        raise ValueError('Unexpected candidate scoring, threshold or action interpolation')
    authority = release['NAVTEST']
    issued = project_file(authority['predictions'])
    evaluations = {p: project_file(v['native']) for p,v in authority['official'].items()}
    for version, receipt in evaluations.items():
        r = read(receipt)
        if (not r['full_split_covered'] or r['scenes'] != authority['frames'] or r['scenes'] != 12146
                or r['predictions'][EVAL]['sha256'] != authority['predictions']['sha256']
                or r['models'][EVAL]['value'] != authority['official'][version]['score']):
            raise ValueError('Formal NAVSIM does not certify this exact action table')
    if authority['official']['v1']['score'] < 94:
        raise ValueError('A did not pass assigned native NAVSIM v1')
    source = [project_file(v) for v in settings['source'].values()]
    manifest = project_file(choice['original_standalone_policy'])
    mechanism = TASK/'src/edge_target_explore/navhard_six_drivor.py'
    deps = [DELIVERY/'models.json', DELIVERY/'evidence.json', ENTRY, issued, mechanism, manifest, *evaluations.values(), *source]
    shared.store(READY, {'role': 'A', 'arm': NAME, 'rule': command, 'navtest_n': authority['frames'],
                'v1': authority['official']['v1']['score'], 'v2': authority['official']['v2']['score'],
                'same_NAVTEST_forecast_sha256': authority['predictions']['sha256'],
                'batch_size': 1, 'torch_cpu_threads': 1, 'policy': choice['policy'], 'actor': choice['actor'],
                'registration_dependencies': {str(p): digest(p) for p in deps}})
    shared.store(LOCK, {'backbone_sha256': read(B/'actor.json')['backbone_sha256'],
        'arms': {NAME: {'plugin': native.local.reference(plugin), 'checkpoint': native.local.reference(policy),
                       'dependencies': [native.local.reference(p) for p in (*deps, READY)]}}})
    original = read(ROOT/'freeze.json')
    shared.store(HOME/'freeze.json', {**original, 'frozen_weights': native.identities()})
    old_schedule = read(B/'schedule.json')
    old_shared = read(B/'shared-schedule.json')
    if (old_shared['original_schedule'] != digest(B/'schedule.json')
            or old_shared['primary_freeze'] != digest(B/'freeze.json')):
        raise ValueError('The verified long-first shared pool differs')
    roster = set(original['gate_tokens'])
    for group in old_shared['pairs'].values():
        membership = [x for values in group['groups'].values() for x in values]
        if len(membership) != 132 or set(membership) != set(group['order']) or roster.intersection(membership):
            raise ValueError('Shared order must keep the original sealed test roster')
        roster.update(membership)
    if len(roster) != 280 or roster != {r['token'] for r in original['rows']}:
        raise ValueError('Require all original 16+264 unique scenes')
    shared.store(HOME/'schedule.json', {**old_schedule,'phase_freeze_sha256':digest(HOME/'freeze.json')})
    shared.store(QUEUE, {**old_shared, 'original_schedule': digest(HOME/'schedule.json'),
          'primary_freeze': digest(HOME/'freeze.json'), 'identical_B_pool': digest(B/'shared-schedule.json')})


def engineering():
    native.check_smoke()
    location = HOME/'dsw-v1'
    motion = read(location/'matched-input-dsw.json')
    physical = read(ROOT/'proposal-ensemble-engineering/real-feature-parity.json')
    verify(RAW, physical['first_raw_feature_dump_sha256'])
    if motion['scene'] != physical['scene']:
        raise ValueError('Raw input snapshot belongs to another case')
    spec = spec_from_file_location('final_A_delivery', DELIVERY/'predict.py')
    deployed = module_from_spec(spec)
    spec.loader.exec_module(deployed)
    torch.set_num_threads(1)
    direct = deployed.predict_npz(deployed.load_policy('A'), RAW)['poses'][0]
    drive = read(location/'episodes'/motion['scene']/NAME/'accepted.json')
    trace = location/'episodes'/motion['scene']/NAME/Path(drive['run']).name
    with (trace/'policy.jsonl').open() as file:
        first = json.loads(next(file))
    commanded = np.asarray(first['trajectory'], np.float32)
    difference = float(np.max(np.abs(direct-commanded)))
    if first['frame'] != 0 or difference > 1e-6 or actions(trace, True) != drive['observed']:
        raise ValueError('A delivery differs from the actual NavSafe command or physical replay')
    shared.store(HOME/'dsw-exact-complete.json', {
        'native': native.local.reference(location/'matched-input-dsw.json'), 'episode': native.local.reference(trace/'plan_records.json'),
        'actual_camera_features': native.local.reference(RAW), 'same_physical_scene': motion['scene'],
        'command': 'first camera observation computed in the real NavSafe process equals the delivered A',
        'bitwise': bool(np.array_equal(direct, commanded)), 'max_abs_m_or_rad': difference,
        'observed_planning_decisions': drive['observed']['decisions'], 'causal_prefix_capture_checked': True})


def aggregate(scope):
    gate = scope == 'gate'
    original = read(ROOT/'freeze.json')
    roster = {r['token']: r['source_recording'] for r in original['rows'] if not gate or r['token'] in original['gate_tokens']}
    expected = {k: v for k, v in original.items() if k != 'frozen_weights'}
    series = [(HOME, CASES, (NAME,)), (ROOT, OLD_NAMES, BASELINE),
              (ROOT, EXPERT_NAMES, ('expert',)), (SINGLE, CASES, ('bc-mean-joint-a33',))]
    if scope in ('gate','with-b'):
        series.append((B, CASES, ('proposal-ensemble-se2-mean',)))
    rows = {t: {} for t in sorted(roster)}
    for home, groups, names in series:
        if expected != {k: v for k, v in read(home/'freeze.json').items() if k != 'frozen_weights'}:
            raise ValueError(f'Changed physical NavSafe camera/route/controller freeze: {home}')
        result = verify_native(home, groups[:1] if gate else groups, names)
        if result.keys() != rows.keys():
            raise ValueError(f'Different scored-team case population: {home}')
        for token, values in result.items():
            rows[token].update(values)
    for token, values in rows.items():
        if any(d['observed']['first'] != values[NAME]['observed']['first'] for d in values.values()):
            raise ValueError(f'Different closed-loop initial observation: {token}')
    arms = tuple(next(iter(rows.values())))
    output, comparisons = {}, {}
    for arm in arms:
        values = [s[arm] for s in rows.values()]
        scores = [x['score'] for x in values if x['state'] == 'SCORED']
        output[arm] = {'DS': float(np.mean(scores)) if scores else None, 'scored': len(scores),
                       'successes': sum(x['success'] for x in values), 'termination': dict(Counter(x['reason'] for x in values))}
        if arm == NAME:
            continue
        selected = [t for t, x in rows.items() if x[arm]['state'] == x[NAME]['state'] == 'SCORED']
        deltas = np.asarray([rows[t][NAME]['score']-rows[t][arm]['score'] for t in selected])
        stats = {} if gate else recording_bootstrap(deltas, np.asarray([roster[t] for t in selected]))
        comparisons[arm] = {'mean_delta': float(deltas.mean()), 'scored': len(deltas),
                            'wins_losses_ties': [int((deltas > 0).sum()),int((deltas < 0).sum()),int((deltas == 0).sum())], **stats}
    folder = HOME/f'matched-{scope}'
    folder.mkdir(exist_ok=True)
    path = folder/'paired-scenes.csv'
    with path.with_suffix('.pending').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('case','source_recording',*arms))
        writer.writerows([t,roster[t],*(x[arm]['score'] for arm in arms)] for t,x in rows.items())
    path.with_suffix('.pending').replace(path)
    write(folder/'complete.json', {'scope': scope, 'main': NAME, 'scenes': len(rows), 'aggregate': output,
           'pairs': comparisons, 'A_eligibility': native.local.reference(READY), 'official_navsafe_scorer': True,
           'first_camera_history_and_state_verified_on_each_case': True, 'csv': native.local.reference(path)})
    print(scope, len(rows), output, comparisons, flush=True)


def register_all():
    dsw = HOME/'dsw-exact-complete.json'
    read(dsw)
    required = [dsw, READY, LOCK, HOME/'freeze.json', HOME/'schedule.json', QUEUE]
    owned = [HERE/k for k in dict.fromkeys((*NAV_SRC, *ADAPTER, 'navsafe_expert_comparison.py',
            'navsafe_hard_reference.py', 'source_clearance_screen.py'))]
    owned += [PLAN, DELIVERY/'predict.py', DELIVERY/'models.json', *((TASK / read(READY)[k]['path']) for k in ('actor','policy'))]
    ids = {}

    def queue(key, args, deps, gpu, gates=()):
        task = BASE+key
        if not task_file(task).is_file():
            submit(task, ['{python}', '-B', 'src/edge_external/six_final_a_navsafe.py', *args], owned,
                   gpus=gpu, priority=-20 if gpu else -18, deps=deps, gates=[*required,*gates], job=SECOND_DLC)
        ids[task] = digest(task_file(task))
        return task

    first = queue('gate-v1', ['gate-native'], (HUG,), 16)
    accepted_gate = HOME/'matched-gate/complete.json'
    pairs = [queue(f'pooled-{i:02}-{i+1:02}-v1', ['balanced',CASES[i+1],'--shard',str(i)], (first,), 16,
                  (accepted_gate, APPROVED)) for i in (0,2)]
    solo = queue('matched-full-v1', ['aggregate','full'], pairs, 0)
    queue('matched-with-b-v1', ['aggregate','with-b'], (solo,B_FULL), 0)
    write(HOME/'queue.json', {'arm': NAME, 'actual_node': SECOND_DLC, 'scenes': 280, 'tasks': ids,
         'HUG_predecessor': HUG, 'native_gate': str(accepted_gate), 'registered_before_any_team_score': utc(),
         'full_requires_no_confirmed_alternate_A': str(APPROVED), 'identical_B_main_shared_schedule': digest(B/'shared-schedule.json'),
         'paired_aggregate_receipt': str(HOME/'matched-with-b/complete.json')})


if __name__ == '__main__':
    command,*args = sys.argv[1:]
    with (patch.multiple(native, ARM=NAME, ARMS=(NAME,), NAV=HOME, NATIVE=HOME, LOCK=LOCK, ADAPTER=ADAPTER),
          patch.multiple(shared, NAME=NAME, HOME=HOME, READY=READY, LOCK=LOCK, QUEUE=QUEUE, SCRIPT=SCRIPT)):
        if command == 'register-identity':
            register_identity()
        elif command == 'register':
            register_all()
        elif command == 'engineering-check':
            engineering()
        elif command == 'gate-native':
            shared.launch(['gate', CASES[0], '--arms', NAME])
            aggregate('gate')
        elif command == 'aggregate':
            aggregate(args[0])
        elif command == 'actor':
            with patch.multiple(native.local, LOCK=LOCK, ARMS=(NAME,)):
                native.local.actor('navsafe', args)
        else:
            shared.launch([command,*args])
