"""Attach the selected v1- or v2-qualified GTRS student to the 280 native NavSafe scenarios."""

import argparse
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import gtrs_teacher_navsafe as native
from gtrs_native_v1 import MERGED
from gtrs_teacher_actor import RELEASE
from gtrs_teacher_source import utc
from interleave_campaigns import NAV_SRC
from navsafe_runner import write
from policy import DELIVERY, HERE, RUNTIME, read, sha
from promote_navsafe_balanced import task_file
from submit_campaign import DLC, SECOND_DLC, submit

HOME = RUNTIME / 'navsafe/gtrs-final-eligible'
READY = HOME/'B-eligible.json'
LOCK = HOME/'actor.json'
ADAPTER = ('gtrs_eligible_navsafe.py','gtrs_eligible_navsafe.sh','gtrs_eligible_navsafe_scene.py',
           'gtrs_teacher_navsafe.py','local_c4_entry.py','actor_extension.py')


def setup(arm):
    from navsafe_balanced import FORECAST

    report = read(MERGED)
    row = report['attempts'][arm]
    if (report['selected']!=arm or report['navsafe_selection'] or report['role'] not in ('A','B')
            or (report['role']=='A' and row['navtest_v1']<94.) or (report['role']=='B' and row['navtest_v2']<92.)):
        raise ValueError('Require the same eligible GTRS source-selected policy')
    for k in ('actor','config','receipt'):
        if sha(Path(row[k])) != row[k+'_sha256']:
            raise ValueError(f'Changed NAVTEST-certified source student dependency: {k}')
    backbone = read(DELIVERY/'manifest.json')['frozen_g2_checkpoint_sha256']
    if read(RELEASE/'verification.json')['backbone']['weights_sha256']!=backbone:
        raise ValueError('Closed-loop G2 backbone differs from the NAVTEST policy')
    cfg = read(Path(row['config']))
    deps = [MERGED,Path(row['receipt']),RELEASE/'verification.json',HERE/'gtrs_teacher_actor.py']
    HOME.mkdir(exist_ok=True,parents=True)

    def immutable(path,data):
        if path.exists() and read(path)!=data:
            raise ValueError(f'Frozen GTRS real evaluation changed: {path}')
        if not path.exists():
            write(path,data)

    date = read(READY)['registered_utc'] if READY.exists() else utc()
    immutable(READY,{'arm':arm,'role':report['role'],'v1':row['navtest_v1'],'v2':row['navtest_v2'],
        'rows':12146,'thresholds_and_scores':cfg['rule'],'same_forecast_sha256':row['forecast_sha256'],
        'eligibility_sha256':sha(MERGED),'registered_utc':date})
    immutable(LOCK,{'backbone_sha256':backbone,'arms':{arm:{'plugin':native.local.reference(Path(row['actor'])),
        'checkpoint':native.local.reference(Path(row['config'])),'dependencies':[native.local.reference(p) for p in (*deps,READY)]}},
        'registration':'All original and three alternate full NAVTEST scores archived. No target-domain feedback.'})
    old = read(native.ROOT/'freeze.json')
    immutable(HOME/'freeze.json',{**old,'frozen_weights':native.identities()})
    immutable(HOME/'schedule.json',{**read(FORECAST),'phase_freeze_sha256':sha(HOME/'freeze.json')})


def launch(args):
    class Driver:
        STDOUT = subprocess.STDOUT

        @staticmethod
        def run(command,**env):
            if Path(command[0])!=HERE/'gtrs_teacher_navsafe.sh':
                raise ValueError('Unexpected base renderer launcher')
            return subprocess.run([HERE/'gtrs_eligible_navsafe.sh', *command[1:]], **env)

    with patch.object(native,'subprocess',Driver):
        native.run(args)


def stage(arm,job,hug_dependencies):
    setup(arm)
    smoke = HOME/'dsw-v1/matched-input-dsw.json'
    proof = read(smoke)
    if proof['actor'] != sha(LOCK) or not proof['verified_after_handoff']:
        raise ValueError('The qualified GTRS actor has not passed real single-device matching')
    codes = [HERE/x for x in dict.fromkeys((*NAV_SRC,*ADAPTER,'gtrs_native_v1.py','gtrs_teacher_source.py',
                'gtrs_teacher_actor.py','gtrs_teacher_adaptive_actor.py','navsafe_expert_comparison.py','navsafe_hard_reference.py'))]
    prefix = 'c4-e4-navsafe-gtrs-final-eligible-'
    taskmap = {}

    def register(label, args, deps, evidence=(), devices=16):
        task = prefix+label
        p = task_file(task)
        if not p.is_file():
            submit(task,['{python}','-B','src/edge_external/gtrs_eligible_navsafe.py',*args],codes,gpus=devices,
                priority=(-12 if job==DLC else -15) if devices else -21,job=job,deps=deps,
                gates=(READY, LOCK, HOME/'freeze.json',HOME/'schedule.json', *evidence))
        elif read(p)['argv'][read(p)['argv'].index('--job')+1]!=job:
            raise ValueError('The real queue is already assigned to a different approved node')
        taskmap[task]=sha(p)
        return task

    gate = register('gate-v1',['gate',native.CASES[0],'--arms',arm],
                ['c4-e4-gtrs-navtest-ab-eligibility-v1','c4-e4-ungated-navsafe-full-native-v1',*hug_dependencies],[smoke])
    score = register('matched-gate-v1',['aggregate','gate'],[gate],devices=0)
    shards = [register(f'balanced-{i:02}-v1',['balanced',case,'--shard',str(i)],[score],[HOME/'matched-gate/complete.json'])
              for i,case in enumerate(native.CASES[1:])]
    register('matched-full-v1',['aggregate','full'],shards,devices=0)
    write(HOME/'queue.json',{'arm':arm,'role':read(READY)['role'],'binding':job,'tasks':taskmap,
            'protected_hug_tasks':hug_dependencies, 'policy':sha(LOCK),'result':str(HOME/'matched-full/complete.json')})


if __name__=='__main__':
    operation,*args=sys.argv[1:]
    arm=read(MERGED)['selected']
    if not arm:
        raise ValueError('None of the four full-tested GTRS actors is A/B-eligible')
    with patch.multiple(native, ARM=arm, ARMS=(arm,), ADAPTER=ADAPTER, NAV=HOME, NATIVE=HOME, LOCK=LOCK):
        if operation=='setup':
            setup(arm)
        elif operation=='smoke-proof':
            native.check_smoke()
        elif operation=='actor':
            with patch.multiple(native.local, LOCK=LOCK, ARMS=(arm,)):
                native.local.actor('navsafe',args)
        elif operation=='stage':
            p=argparse.ArgumentParser(description=__doc__)
            p.add_argument('--job',required=True,choices=(DLC,SECOND_DLC))
            p.add_argument('--after-hug',action='append',default=[])
            result=p.parse_args(args)
            stage(arm,result.job,result.after_hug)
        elif operation=='aggregate':
            native.aggregate(args[0])
        else:
            launch([operation,*args])
