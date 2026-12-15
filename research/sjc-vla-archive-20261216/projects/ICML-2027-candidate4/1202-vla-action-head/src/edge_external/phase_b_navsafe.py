"""Run the exact selected NAVSIM B and HUG v2-e80-a50 actor in native NavSafe."""

from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import gtrs_teacher_navsafe as native
from actor_extension import resolve_file
from gtrs_teacher_source import utc
from interleave_campaigns import NAV_SRC
from navsafe_runner import write
from policy import DELIVERY, HERE, RUNTIME, TASK, read, sha
from promote_navsafe_balanced import task_file
from submit_campaign import SECOND_DLC, submit

NAME = 'v2-e80-a50'
ARM = 'target-' + NAME
HOME = RUNTIME / 'navsafe/registered-transfer' / ARM
READY = HOME / 'B-eligible.json'
LOCK = HOME / 'actor.json'
RUNNER = HERE / 'phase_b_navsafe.sh'
ADAPTER = ('phase_b_navsafe.py','phase_b_navsafe.sh','phase_b_navsafe_scene.py',
           'gtrs_teacher_navsafe.py','local_c4_entry.py','actor_extension.py')
SOURCE = TASK / 'runtime/edge-target-explore'


def setup():
    from navsafe_balanced import FORECAST

    hug = TASK / 'runtime/edge-evening/hugsim/corrected_heading_v1' / ARM / 'full/complete.json'
    entry_file = TASK / 'runtime/edge-evening/policies' / ARM / 'hug-entry.json'
    hung = read(hug)
    if (hung['scenes'],hung['controller'],hung['arm']) != (436,'corrected_heading_v1',ARM):
        raise ValueError('Require the same B with a certified complete corrected-heading HUG')
    entry = read(entry_file)
    config = resolve_file({'path':entry['weights'],'sha256':entry['weights_sha256']})
    plugin = resolve_file({'path':entry['plugin'],'sha256':entry['plugin_sha256']})
    model = read(config)
    expected = {'alpha':.5,'column':'v2','epsilon':.008}
    if entry['method'] != ARM or model['rule'] != expected:
        raise ValueError('The selected B weight/scoring/interpolation combination must remain exact')
    cross = SOURCE / 'stage-ab-cross/B/accepted.json'
    v1 = cross.parent / 'v1/complete.json'
    v2 = SOURCE / 'NAVTEST/v2/complete.json'
    accepted = read(cross)
    file = SOURCE / 'NAVTEST' / (NAME+'.json')
    checks = [read(p) for p in (v1,v2)]
    forecast = sha(file)
    if (accepted['strategy'] != NAME or accepted['n'] != 12146 or accepted['native_receipt_sha256'] != sha(v1)
            or accepted['forecast_sha256'] != forecast or any(not x['full_split_covered'] or x['scenes'] != 12146
                or x['predictions'][NAME]['sha256'] != forecast for x in checks)):
        raise ValueError('The two NAVTEST scores must be from the identical 12,146 commands')
    values = [x['models'][NAME]['value'] for x in checks]
    if values != [accepted['cross_value'],accepted['role_value']] or not (values[0]>=94 and values[1]>=92):
        raise ValueError('The selected B does not meet its recorded NAVTEST eligibility')
    optional_wod = SOURCE / 'WOD/accepted.json'
    source_identity = read(optional_wod)['strategies'][NAME]
    if source_identity['NAVTEST']['v2']['forecast_sha256'] != forecast or source_identity['NAVTEST']['v2']['candidate_rule'] != expected:
        raise ValueError('WOD comparison was from a different frozen candidate')
    deps = [entry_file, hug, cross, v1, v2, file, optional_wod, *(resolve_file(r) for r in model['dependencies'].values())]
    HOME.mkdir(exist_ok=True,parents=True)

    def immutable(path, data):
        if path.exists() and read(path) != data:
            raise ValueError(f'Phase B identity changed: {path}')
        if not path.exists():
            write(path,data)

    registered = read(READY)['registered_utc'] if READY.exists() else utc()
    immutable(READY, {'arm':ARM,'current_phase':'B','navsim_n':12146,'navsim_v1':values[0],'navsim_v2':values[1],
        'hug_n':436,'hug_hdscore':hung['scores']['hdscore'],'same_forecast_sha256':forecast,'rule':expected,
        'source_receipts':{str(p):sha(p) for p in deps},'registered_utc':registered})
    backbone = read(DELIVERY/'manifest.json')['frozen_g2_checkpoint_sha256']
    immutable(LOCK, {'backbone_sha256':backbone,'arms':{ARM:{'plugin':native.local.reference(plugin),
        'checkpoint':native.local.reference(config),'dependencies':[native.local.reference(p) for p in (*deps,READY)]}},
        'registration':'Same selected NAVSIM/HUG/WOD B; no NavSafe fitting or released configuration change.'})
    old = read(native.ROOT/'freeze.json')
    immutable(HOME/'freeze.json',{**old,'frozen_weights':native.identities()})
    immutable(HOME/'schedule.json',{**read(FORECAST),'phase_freeze_sha256':sha(HOME/'freeze.json')})


def run(args):
    class Launch:
        STDOUT = subprocess.STDOUT

        @staticmethod
        def run(command, **kwargs):
            if Path(command[0]) != HERE / 'gtrs_teacher_navsafe.sh':
                raise ValueError('Changed original closed-loop renderer entry')
            return subprocess.run([RUNNER,*command[1:]],**kwargs)

    with patch.object(native,'subprocess',Launch):
        native.run(args)


def stage():
    setup()
    smoke_path = HOME/'dsw-v1/matched-input-dsw.json'
    proof = read(smoke_path)
    if proof['actor']!=sha(LOCK) or not proof['verified_after_handoff']:
        raise ValueError('Need the true same-state phase B engineering gate before formal rollout')
    sources = [HERE/file for file in dict.fromkeys((*NAV_SRC,*ADAPTER,'gtrs_teacher_source.py',
                    'navsafe_hard_reference.py','navsafe_expert_comparison.py','ungated_results.py'))]
    cmd = ['{python}','-B','src/edge_external/phase_b_navsafe.py']
    taskmap = {}

    def register(label,args,deps,requires=(),devices=16):
        ident = 'c4-e4-navsafe-stage-b-v2-e80-a50-'+label
        p = task_file(ident)
        if not p.is_file():
            submit(ident,[*cmd,*args],sources,gpus=devices,priority=-16 if devices else -21,job=SECOND_DLC,
                   deps=deps,gates=(READY,LOCK,HOME/'freeze.json',HOME/'schedule.json',*requires))
        taskmap[ident] = sha(p)
        return ident

    gate = register('gate-v1',['gate',native.CASES[0],'--arms',ARM],['c4-e4-ungated-navsafe-full-native-v1'],[smoke_path])
    check = register('matched-gate-v1',['aggregate','gate'],[gate],devices=0)
    shards = [register(f'balanced-{i:02}-v1',['balanced',label,'--shard',str(i)],[check],
                       [HOME/'matched-gate/complete.json']) for i,label in enumerate(native.CASES[1:])]
    register('matched-full-v1',['aggregate','full'],shards,devices=0)
    write(HOME/'queue.json',{'arm':ARM,'selected_stage_role':'B','scenes':280,'bindings':SECOND_DLC,
        'tasks':taskmap,'registered_actor':sha(LOCK),'expected_native_result':str(HOME/'matched-full/complete.json')})


if __name__ == '__main__':
    command,*args = sys.argv[1:]
    with patch.multiple(native,ARM=ARM,ARMS=(ARM,),ADAPTER=ADAPTER,NAV=HOME,NATIVE=HOME,LOCK=LOCK):
        if command == 'setup':
            setup()
        elif command == 'actor':
            with patch.multiple(native.local,LOCK=LOCK,ARMS=(ARM,)):
                native.local.actor('navsafe',args)
        elif command == 'smoke-proof':
            native.check_smoke()
        elif command == 'stage':
            stage()
        elif command == 'aggregate':
            native.aggregate(args[0])
        else:
            run([command,*args])
