"""Schedule one frozen ungated actor per native domain and reuse every baseline."""

import argparse
from datetime import datetime, timezone

from interleave_campaigns import ALPA_SRC, NAV_SRC, RUNTIME
from navsafe_runner import actions, read, sha, write
from promote_navsafe_balanced import task_file
from promote_navsafe_lanes import LOCAL_AGG
from submit_campaign import DLC, HERE, SECOND_DLC, submit
from ungated_entry import ADAPTER, ALPA, ARM, LOCK, NAV
from ungated_results import ALPA_CASES, NAV_CASES


REGISTRATION = RUNTIME/'ungated-campaign.json'
POPULATIONS = RUNTIME/'ungated-populations.json'
NAV_REFS = ('c4-e4-navsafe-paired-aggregate-v1', LOCAL_AGG, 'c4-e4-navsafe-expert-matched-aggregate-v1')
ALPA_REFS = ('c4-e4-alpa-paired-final-rpc-v3', 'c4-e4-lc-alpa-aggregate-v1-p12')
NAV_SMOKE = NAV/'dsw-v1/accepted.json'
ALPA_SMOKE = ALPA/'dsw-v1/native-rpc-proof.json'


def verify_nav_smoke():
    gate = read(NAV_SMOKE)
    if gate['mode'] != 'engineering' or gate['arms'] != [ARM] or gate['freeze_sha256'] != sha(NAV/'freeze.json') or len(gate['scenes']) != 1:
        raise ValueError('Require a real single-card paired-input ungated NavSafe engineering rollout')
    token, = gate['scenes']
    raw = read(NAV_SMOKE.parent/'episodes'/token/ARM/'accepted.json')
    actual = actions(NAV_SMOKE.parent/'episodes'/token/ARM/raw['run'].rsplit('/',1)[-1], True)
    prior = read(NAV.parent/'paired-gate-v1/episodes'/token/'winner/accepted.json')
    if actual != raw['observed'] or actual['first'] != prior['observed']['first'] or actual['decisions'] < 4:
        raise ValueError('Ungated NavSafe common causal input or actual native control bridge changed')


def verify_alpa_smoke():
    gate = read(ALPA_SMOKE)
    if gate['status'] != 'NATIVE_RPC_PLANS_VERIFIED' or len(gate['records']) != 1:
        raise ValueError('Ungated actor has no verified raw native simulator RPC receipt')
    row, = gate['records']
    if row['arm'] != ARM or row['submitted_poses'] != 8 or row['max_absolute_pose_error'] > .00012:
        raise ValueError('Ungated actor returned a different native control plan')
    matched = read(ALPA_SMOKE.parent/'matched-input-dsw.json')
    if (matched['status'] != 'UNGATED_ALPASIM_DSW_NATIVE_INPUT_MATCHED' or matched['scene'] != row['clip']
            or matched['native_driver_proofs_sha256'][0] != sha(ALPA_SMOKE) or matched['actor_sha256'] != sha(LOCK)):
        raise ValueError('No same-input engineering observation proof against the existing AlpaSim pair')


def stage(domain):
    evidence = NAV_SMOKE if domain == 'navsafe' else ALPA_SMOKE
    (verify_nav_smoke if domain == 'navsafe' else verify_alpa_smoke)()
    deck = read(REGISTRATION) if REGISTRATION.is_file() else {
        'registered_utc': datetime.now(timezone.utc).isoformat(), 'actor_sha256': sha(LOCK), 'population_sha256': sha(POPULATIONS),
        'scientific_role': 'Readout sealed from prior source and HUG results before any NavSafe or AlpaSim outcome of this arm', 'domains': {}}
    if deck['actor_sha256'] != sha(LOCK) or deck['population_sha256'] != sha(POPULATIONS):
        raise ValueError('Frozen readout or scene roster changed during domain staging')
    if domain in deck['domains']:
        return
    staged = {}
    base_codes = tuple(dict.fromkeys((*(NAV_SRC if domain == 'navsafe' else ALPA_SRC), *ADAPTER)))

    def register(label, argv, priority, job, *, gpus=16, code=base_codes, deps=(), inputs=()):
        ident = f'c4-e4-ungated-{domain}-{label}'
        path = task_file(ident)
        if path.is_file():
            prior = read(path)
            expected = (list(deps), priority, gpus, job)
            actual = (prior['after'], prior['priority'], prior['resources']['gpus'], prior['argv'][prior['argv'].index('--job')+1])
            if actual != expected or any(str(x) not in prior['required_paths'] for x in (LOCK, POPULATIONS, evidence, *inputs)):
                raise ValueError(f'Unexpected existing ungated task definition {ident}')
        else:
            submit(ident, argv, [HERE/file for file in code], gpus=gpus, priority=priority, job=job, deps=deps,
                   gates=[LOCK, POPULATIONS, evidence, *inputs])
        staged[ident] = {'task_sha256': sha(task_file(ident)), 'job': job, 'priority': priority, 'after': list(deps)}
        return ident

    results_codes = (*base_codes, 'ungated_results.py', 'navsafe_expert_comparison.py', 'navsafe_hard_reference.py')
    if domain == 'navsafe':
        entry = ['env','C4_EXTERNAL_LOCAL_DOMAIN=navsafe','{python}','-B','src/edge_external/ungated_entry.py']
        gate, *rest = NAV_CASES
        physical = register('gate-v1', [*entry, 'gate', gate, '--arms', ARM], -16, SECOND_DLC, inputs=[NAV/'freeze.json'])
        native = register('gate-native-v1', ['{python}', '-B', 'src/edge_external/ungated_results.py', domain, 'gate'],
                          -16, SECOND_DLC, gpus=0, code=results_codes, deps=[physical])
        jobs = []
        for i,name in enumerate(rest):
            job, priority = (SECOND_DLC, -16) if i<2 else (DLC, -14)
            jobs.append(register(f'shard-{i:02}-v1', [*entry,'balanced',name,'--shard',str(i)],priority,job,
                                 deps=[native],inputs=[NAV/'matched-gate/complete.json', NAV/'schedule.json']))
        register('full-native-v1', ['{python}', '-B', 'src/edge_external/ungated_results.py', domain, 'full'], -16, SECOND_DLC,
                 gpus=0,code=results_codes,deps=[*jobs, *NAV_REFS])
        deliver = NAV/'matched-full/complete.json'
    else:
        entry = ['bash','src/edge_external/ungated_alpa.sh']
        rpc = ['bash','src/edge_external/alpa_cpu.sh','alpa_accept_rpc.py']
        gate, *rest = ALPA_CASES
        start = register('gate-v1', [*entry,'gate',ALPA/gate,'--arms',ARM], -11,DLC,deps=ALPA_REFS)
        audit = register('gate-rpc-v1', [*rpc, ALPA/gate], -11,DLC,gpus=0,deps=[start],code=('alpa_cpu.sh','alpa_accept_rpc.py'))
        report = ['bash', 'src/edge_external/ungated_alpa_report.sh']
        native = register('gate-native-v1', [*report,'gate'],
                          -11,DLC,gpus=0,code=(*results_codes,'ungated_alpa_report.sh'),deps=[audit])
        jobs = []
        for i,name in enumerate(rest):
            job = SECOND_DLC if i%2==0 else DLC
            run = register(f'shard-{i:02}-v1', [*entry,'full',ALPA/name,'--shard',str(i),'--shards','16','--arms',ARM],
                           -11,job,deps=[native],inputs=[ALPA/'matched-gate/complete.json'])
            jobs.append(register(f'shard-{i:02}-rpc-v1',[*rpc,ALPA/name],-11,job,gpus=0,
                                 deps=[run],code=('alpa_cpu.sh','alpa_accept_rpc.py')))
        aggregate = register('aggregate-v1',[*entry,'aggregate',ALPA/'native-aggregate-v1','--arms',ARM,'--batches',*(ALPA/name for name in ALPA_CASES)],
                             -11,DLC,gpus=0,deps=[native,*jobs])
        register('full-native-v1',[*report,'full'],
                 -11,DLC,gpus=0,code=(*results_codes,'ungated_alpa_report.sh'),deps=[aggregate,*ALPA_REFS])
        deliver = ALPA/'matched-full/complete.json'
    deck['domains'][domain] = {'new_arms': [ARM], 'matched_references_reused': True, 'one_card_sha256':sha(evidence),
                               'full_native_output': str(deliver), 'tasks': staged}
    write(REGISTRATION, deck)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('domain', choices=('navsafe','alpasim'))
    stage(parser.parse_args().domain)
