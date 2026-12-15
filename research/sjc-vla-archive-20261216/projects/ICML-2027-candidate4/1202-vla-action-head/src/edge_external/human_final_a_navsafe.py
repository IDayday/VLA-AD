"""Bind the same human-reference A to the production NavSafe scene roster."""

from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

import bc_final_navsafe as shared
import gtrs_teacher_navsafe as native
import six_final_a_navsafe as paired
from gtrs_teacher_source import TASK, digest, read, utc, verify, write
from interleave_campaigns import NAV_SRC
from navsafe_runner import actions
from policy import HERE, RUNTIME
from promote_navsafe_balanced import task_file
from submit_campaign import DLC, SECOND_DLC, submit


NAME = 'human-six-e10-a00'
BASE = 'c4-e4-navsafe-human-final-a-'
HUG_JOB = 'c4-e4-human-shared-anchor-transfer-hug436'
HUG_SHARED = ('c4-e4-six-hard-closure-repeat', 'c4-e4-hug-common-node-hard-full')
HUG = TASK/'runtime/edge-evening/hugsim/corrected_heading_v1'/NAME/'full'
SOURCE = TASK/'runtime/edge-target-explore/human-same-anchor-ab'
TRANSFER = SOURCE/'selected-transfer/frozen.json'
TARGET_IMPL = TASK/'src/edge_target_explore'
HOME = RUNTIME/'navsafe/human-final-a'
READY = HOME/'A-eligible.json'
LOCK = HOME/'actor.json'
QUEUE = HOME/'shared-schedule.json'
APPROVED = HOME/'full-264-release.json'
DSW = HOME/'dsw-exact-complete.json'
PLAN = TASK/'research/edge-external-human-final-a-navsafe.md'
ADAPTER = ('human_final_a_navsafe.py', 'human_final_a_navsafe_scene.py', 'human_final_a_navsafe.sh',
           'bc_final_navsafe.py', 'gtrs_teacher_navsafe.py', 'local_c4_entry.py', 'actor_extension.py')
SCRIPTS = ('human_same_anchor_inference.py', 'human_same_anchor_actor.py', 'human_anchor_assets.py', 'readout.py')
RULE = {'column': 'v1', 'epsilon': .001, 'alpha': 0.0}
CASES = native.CASES
PROOF_EPISODE = '0027991369e05ab2'
POOL_NODES = {0: SECOND_DLC, 2: DLC}


def identity():
    HOME.mkdir(exist_ok=True, parents=True)
    data = read(TRANSFER)
    if (data['arm'] != NAME or not data['single_configuration_nominated_by_NAVTEST_v1']
            or read(paired.project_file(data['weights']))['rule'] != RULE):
        raise ValueError('Use only the independently qualified, source-frozen human A')
    actor, weights = [paired.project_file(data[k]) for k in ('actor','weights')]
    entry_path = paired.project_file(data['HUG_exact_live_entry'])
    entry = read(entry_path)
    if (Path(entry['weights']) != weights or Path(entry['plugin']) != actor or entry['method'] != NAME
            or entry['weights_sha256'] != data['weights']['sha256'] or entry['plugin_sha256'] != data['actor']['sha256']):
        raise ValueError('The actual HUG actor must be exactly the frozen A')
    proof = data['NAVTEST_v1']
    official = TASK/proof['native_receipt']
    verify(official, proof['native_receipt_sha256'])
    numerical = paired.project_file(data['shared_numeric_assets'])
    forecast = paired.project_file(data['forecast'])
    gate = read(paired.project_file(data['qualification']))
    native_score = read(official)
    key = data['name']
    if (native_score['scenes'] != 12146 or not native_score['full_split_covered'] or proof['value'] < 94
            or gate['first_nomination_solely_by_complete_native_v1'] != key or gate['tested'][key] != proof
            or native_score['models'][key]['value'] != proof['value']
            or proof['forecast_sha256'] != native_score['predictions'][key]['sha256']
            or proof['forecast_sha256'] != data['forecast']['sha256']):
        raise ValueError('The selected A did not complete official NAVTEST v1 with these actions')
    source = read(numerical)
    original_B = read(RUNTIME/'proposal-ensemble/frozen-policy.json')
    original_ref = TASK/original_B['reference']['checkpoint']
    same_B = SOURCE/'B-exact-TEST.json'
    b = read(same_B)
    if (not b['same_output_for_every_observation_bitwise'] or b['causal_population'] != 12146
            or b['shared_numeric_assets'] != data['shared_numeric_assets']
            or paired.project_file(b['B_exact_prior_forecasts']).name != 'proposal-ensemble-se2-mean.json'
            or source['seeds'] != original_B['seeds'] or len(source['six_geometry_and_score_weights']) != 6
            or not source['human_reference_weights_only'] or len(source['human_reference_weights']) != 3
            or source['human_reference_weights'] != read(original_ref)['reference_weights']):
        raise ValueError('A and B must share the exact three original human BC weights and all six frozen proposals')
    for v in (*source['human_reference_weights'], *source['six_geometry_and_score_weights'].values(),
              *source['programs'].values()):
        paired.project_file(v)
    bc_proofs = [paired.project_file(v).with_name('complete.json') for v in source['human_reference_weights']]
    for stamp, weights_info in zip(bc_proofs, source['human_reference_weights'], strict=True):
        fit = read(stamp)
        if (fit['weights_sha256'] != weights_info['sha256'] or fit['identity']['method'] != 'bc'
                or fit['identity']['rows'] != 72075 or fit['identity']['bone'] != 'sft-g2'):
            raise ValueError('Each reference head must be original recorded-trajectory NAVTRAIN BC')
    own = [TARGET_IMPL/name for name in SCRIPTS]
    deps = [TRANSFER, entry_path, weights, forecast, official, paired.project_file(data['qualification']),
            numerical, same_B, original_ref, *bc_proofs, *own, paired.project_file(b['experimental_family'])]
    shared.store(READY, {'role': 'A', 'arm': NAME, 'scenes': native_score['scenes'], 'v1': proof['value'], 'rule': RULE,
        'full_v1_forecast': data['forecast'], 'same_B_reference_and_proposal_assets': data['shared_numeric_assets'],
        'human_reference_weights': source['human_reference_weights'], 'backbone_sha256': read(paired.B/'actor.json')['backbone_sha256'],
        'frozen_transfer': native.local.reference(TRANSFER), 'source_dependencies': {str(p): digest(p) for p in deps}})
    shared.store(LOCK, {'backbone_sha256': read(READY)['backbone_sha256'],
        'arms': {NAME: {'plugin': native.local.reference(actor), 'checkpoint': native.local.reference(weights),
                       'dependencies': [native.local.reference(p) for p in (*deps, READY)]}}})
    original = read(paired.ROOT/'freeze.json')
    match = read(paired.B/'schedule.json')
    schedule = read(paired.B/'shared-schedule.json')
    if (schedule['original_schedule'] != digest(paired.B/'schedule.json')
            or schedule['primary_freeze'] != digest(paired.B/'freeze.json')
            or len(original['gate_tokens']) != 16):
        raise ValueError('The final B native schedule changed')
    membership = list(original['gate_tokens'])
    for pool in schedule['pairs'].values():
        members = [t for values in pool['groups'].values() for t in values]
        if len(members) != 132 or len(pool['order']) != 132 or set(members) != set(pool['order']):
            raise ValueError('Two 66 groups keep their exact common queue order')
        membership.extend(members)
    if len(membership) != 280 or set(membership) != {r['token'] for r in original['rows']}:
        raise ValueError('Same 280 original NavSafe scenarios are required')
    shared.store(HOME/'freeze.json', {**original,'frozen_weights':native.identities()})
    shared.store(HOME/'schedule.json', {**match,'phase_freeze_sha256':digest(HOME/'freeze.json')})
    shared.store(QUEUE, {**schedule, 'original_schedule':digest(HOME/'schedule.json'),
        'primary_freeze':digest(HOME/'freeze.json'), 'identical_B_pool':digest(paired.B/'shared-schedule.json'),
        'production_explicit_nodes':{str(i):node for i,node in POOL_NODES.items()}})


def engineering():
    native.check_smoke()
    run = HOME/'dsw-v1'
    first = read(run/'matched-input-dsw.json')
    archived = read(paired.ROOT/'proposal-ensemble-engineering/real-feature-parity.json')
    verify(paired.RAW, archived['first_raw_feature_dump_sha256'])
    if first['scene'] != archived['scene'] or first['scene'] != PROOF_EPISODE:
        raise ValueError('Use the real physical canonical reference scene')
    data = read(TRANSFER)
    spec = spec_from_file_location('human_A_same_delivery', paired.project_file(data['actor']))
    plugin = module_from_spec(spec)
    spec.loader.exec_module(plugin)
    torch.set_num_threads(1)
    actor = plugin.load_policy(paired.project_file(data['weights']), 'cpu')
    with np.load(paired.RAW, allow_pickle=False) as observations:
        direct = actor(*(torch.from_numpy(observations[k]) for k in ('z','query','aux'))).numpy()[0]
    home = run/'episodes'/first['scene']/NAME
    accepted = read(home/'accepted.json')
    actual = home/Path(accepted['run']).name
    with (actual/'policy.jsonl').open() as f:
        event = json.loads(next(f))
    received = np.asarray(event['trajectory'], np.float32)
    if event['frame'] != 0 or not np.array_equal(direct, received) or actions(actual, True) != accepted['observed']:
        raise ValueError('Real NavSafe and the frozen A must emit the exact same first command')
    shared.store(DSW, {'scene': PROOF_EPISODE, 'actual_real_feature_archive': native.local.reference(paired.RAW),
         'actual_issued': native.local.reference(actual/'policy.jsonl'), 'same_plan_bitwise': True,
         'native_handoff': native.local.reference(run/'matched-input-dsw.json'),
         'actual_decisions': accepted['observed']['decisions']})


def verify_hug():
    receipt = read(HUG/'complete.json')
    verify(HUG/'protocol.json', receipt['protocol_sha256'])
    if (receipt['arm'] != NAME or receipt['scenes'] != 436 or receipt['devices'] != 16
            or receipt['controller'] != 'corrected_heading_v1'
            or read(HUG/'protocol.json')['models'] != {NAME: read(paired.project_file(read(TRANSFER)['HUG_exact_live_entry']))}):
        raise ValueError('Keep the same exact human A that completed the true corrected HUG 436')
    return native.local.reference(HUG/'complete.json')


def devices(key, node):
    actual = socket.gethostname()
    if actual != node+'-master-0':
        raise ValueError(f'Wrong actual job for A NavSafe {key}: {actual}')
    cards = {}
    command = subprocess.check_output(['ppu-smi','-L'],text=True)
    for line in command.splitlines():
        matched = re.fullmatch(r'PPU (\d+): (.+) \(UUID: ([\w-]+)\)',line.strip())
        if matched is not None:
            slot, device, uuid = matched.groups()
            cards[slot] = {'hardware_index':slot, 'uuid':uuid, 'device':device}
    assigned = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    by_uuid = {v['uuid']:v for v in cards.values()}
    order = [cards[slot] if slot in cards else by_uuid[slot] for slot in assigned]
    if len(order) != 16 or len({r['uuid'] for r in order}) != 16:
        raise ValueError('Formal NavSafe requires 16 named physical cards')
    folder = HOME/'device-allocation'
    folder.mkdir(exist_ok=True)
    shared.store(folder/(key+'.json'), {'host':actual,'job':node,'part':key,'rank_order':order,
                   'visible_device_assignment':assigned,'phase_freeze':digest(HOME/'freeze.json')})


def verify_runtime_placement(scope):
    names = {CASES[0]:('gate',SECOND_DLC)}
    if scope != 'gate':
        for i, node in POOL_NODES.items():
            names.update({group:(f'p{i:02}',node) for group in CASES[i+1:i+3]})
    for group,(key,node) in names.items():
        accepted = read(HOME/group/'accepted.json')
        device = read(HOME/'device-allocation'/(key+'.json'))
        if (device['job'] != node or accepted['hostname'] != device['host']
                or accepted['freeze_sha256'] != device['phase_freeze']
                or accepted['devices'] != device['visible_device_assignment']):
            raise ValueError(f'Wrong physical lane placement in {group}')


def register():
    if not read(DSW)['same_plan_bitwise']:
        raise ValueError('The physical DSW smoke receipt must cover the exact A')
    for key, node in ((HUG_JOB,SECOND_DLC), *((task,DLC) for task in HUG_SHARED)):
        cfg = read(task_file(key))
        i = cfg['argv'].index('--job')
        if cfg['argv'][i+1] != node or cfg['resources']['gpus'] != 16:
            raise ValueError(f'The signed real HUG dependency {key} changed its node')
    if (HUG/'complete.json').is_file():
        verify_hug()
    scientific = [PLAN, TRANSFER, SOURCE/'numeric-assets.json']
    fixed = [HERE/name for name in dict.fromkeys((*NAV_SRC, *ADAPTER, 'six_final_a_navsafe.py',
                                                 'source_clearance_screen.py','navsafe_expert_comparison.py', 'navsafe_hard_reference.py'))]
    fixed.extend(TARGET_IMPL/name for name in SCRIPTS)
    required = [DSW, READY, LOCK, HOME/'freeze.json', HOME/'schedule.json', QUEUE]
    ids = {}

    def queue(key, args, deps, gpu, extras=(), job=SECOND_DLC):
        ident = BASE+key
        if not task_file(ident).is_file():
            submit(ident, ['{python}','-B','src/edge_external/human_final_a_navsafe.py',*args], [*fixed,*scientific],
                gpus=gpu, priority=-20 if gpu else -18, deps=deps, gates=[*required,*extras],job=job)
        ids[ident] = digest(task_file(ident))
        return ident

    gate = queue('gate-v1', ['gate-native'], (HUG_JOB,),16, (HUG/'complete.json',HUG/'protocol.json'))
    products = [queue(f'pooled-{i:02}-{i+1:02}-v1', ['balanced',CASES[i+1],'--shard',str(i)],
                      (gate,*HUG_SHARED) if node == DLC else (gate,),16,
                      (HOME/'matched-gate/complete.json', APPROVED),job=node) for i,node in POOL_NODES.items()]
    outcome = queue('matched-full-v1',['aggregate','full'],products,0)
    queue('matched-with-b-v1',['aggregate','with-b'],(outcome,paired.B_FULL),0)
    write(HOME/'queue.json', {'arm':NAME,'gate_binding':SECOND_DLC,'scenes':280,'tasks':ids, 'HUG_job':HUG_JOB,
          'actual_HUG_expected_receipt':str(HUG/'complete.json'),'HUG_controls_before_claim_on_1y':HUG_SHARED,
          'pool_NavSafe_nodes':{str(i):node for i,node in POOL_NODES.items()},'start_264':str(APPROVED),
          'registered_utc':utc(),'exact_B_matching_roster':digest(QUEUE)})


if __name__ == '__main__':
    op,*args = sys.argv[1:]
    with (patch.multiple(native, ARM=NAME, ARMS=(NAME,), NAV=HOME, NATIVE=HOME, LOCK=LOCK, ADAPTER=ADAPTER),
          patch.multiple(shared, NAME=NAME, HOME=HOME, READY=READY, LOCK=LOCK, QUEUE=QUEUE, SCRIPT=HERE/ADAPTER[2],
                         digest=lambda path: digest(Path(path))),
          patch.multiple(paired, NAME=NAME, HOME=HOME, READY=READY)):
        if op == 'identity':
            identity()
        elif op == 'engineering-check':
            engineering()
        elif op == 'register':
            register()
        elif op == 'gate-native':
            verify_hug()
            devices('gate', SECOND_DLC)
            shared.launch(['gate',CASES[0],'--arms',NAME])
            verify_runtime_placement('gate')
            paired.aggregate('gate')
        elif op == 'aggregate':
            verify_runtime_placement(args[0])
            paired.aggregate(args[0])
        elif op == 'balanced':
            shard = int(args[args.index('--shard')+1])
            job = POOL_NODES[shard]
            devices(f'p{shard:02}', job)
            with patch.object(shared,'SECOND_DLC',job):
                shared.launch([op,*args])
        elif op == 'actor':
            with patch.multiple(native.local,LOCK=LOCK,ARMS=(NAME,)):
                native.local.actor('navsafe',args)
        else:
            shared.launch([op,*args])
