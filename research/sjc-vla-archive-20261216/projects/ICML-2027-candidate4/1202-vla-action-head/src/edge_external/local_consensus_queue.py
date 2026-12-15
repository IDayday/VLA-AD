"""Register the independent fully enumerated local-consensus transfer comparison."""

from datetime import datetime, timezone

from alpa_runner import write
from local_c4_entry import ADAPTER, ARMS, HERE, LOCK, RUNTIME, TASK, read, sha
from promote_navsafe_balanced import task_file
from submit_campaign import DLC, SECOND_DLC, submit


SOURCE = RUNTIME / 'local-consensus-populations.json'
CAMPAIGN = RUNTIME / 'local-consensus-campaign.json'
ALPA = RUNTIME / 'alpasim/local-consensus'
NAV = RUNTIME / 'navsafe/local-consensus'
ALPA_RUN = ['bash', 'src/edge_external/local_c4_alpa.sh']
NAV_RUN = ['env', 'C4_EXTERNAL_LOCAL_DOMAIN=navsafe', '{python}', '-B', 'src/edge_external/local_c4_entry.py']
RPC_RUN = ['bash', 'src/edge_external/alpa_cpu.sh', 'alpa_accept_rpc.py']
ALPA_FILES = ('alpa_runner.py', 'alpa_policy_server.py', 'policy.py')
NAV_FILES = ('navsafe_runner.py', 'navsafe_balanced.py', 'navsafe_scene.py', 'navsafe_policy_server.py', 'navsafe_policy_python.sh', 'policy.py')


def main():
    source = read(SOURCE)
    if source['actor_manifest_sha256'] != sha(LOCK) or source['navsafe_freeze_sha256'] != sha(NAV / 'freeze.json'):
        raise ValueError('Local-consensus policy lock and scene manifest must match')
    cohorts = {'alpasim': source['alpasim_gate'] + [case for group in source['alpasim_shards'] for case in group],
               'navsafe': source['navsafe_gate'] + [case for group in source['navsafe_shards'] for case in group]}
    if {name: (len(rows), len(set(rows))) for name, rows in cohorts.items()} != {'alpasim': (875, 875), 'navsafe': (280, 280)}:
        raise ValueError('All native frozen benchmarking cases must be assigned once')
    engineering = [ALPA / 'dsw-v2/accepted.json', ALPA / 'dsw-v2/native-rpc-proof.json', NAV / 'dsw-v2/accepted.json']
    for path in engineering:
        if not path.is_file():
            raise FileNotFoundError(f'Run and accept the genuine DSW arm pair before formal registration: {path}')
    if (tuple(read(engineering[0])['arms']) != ARMS or tuple(read(engineering[2])['arms']) != ARMS
            or {p['arm'] for p in read(engineering[1])['records']} != set(ARMS)):
        raise ValueError('The online acceptance records must cover both frozen policies')
    published = {}

    def put(label, command, codes, priority, job, *, gpus=16, after=(), inputs=()):
        ident = 'c4-e4-lc-' + label
        paths = list(dict.fromkeys(codes))
        record = TASK / 'records/edge-cluster/tasks' / f'{ident}.json'
        if task_file(ident).exists():
            existing = read(task_file(ident))
            workspace = str(TASK.parents[1]) + '/'
            argv = [item.replace('{workspace}/', workspace) for item in existing['argv']]
            if (sha(record) != sha(task_file(ident)) or argv[argv.index('--') + 1:] != list(map(str, command))
                    or existing['group'] != 'c4-vla1202-edge' or existing['priority'] != priority
                    or existing['resources']['gpus'] != gpus or existing['after'] != list(after)
                    or '/dev/shm/icml-candidate4-1202-edge-20261204/' + job not in existing['required_paths']
                    or str(CAMPAIGN) not in existing['required_paths']):
                raise ValueError(f'Existing local-consensus task differs from this frozen comparison: {ident}')
        else:
            submit(ident, command, [HERE / name for name in paths], gpus=gpus, priority=priority, job=job,
                   deps=after, gates=[CAMPAIGN, SOURCE, LOCK, *inputs])
        published[ident] = {'sha256': sha(record), 'job': job, 'depends_on': after}
        return ident

    if CAMPAIGN.exists():
        raise FileExistsError('Frozen local-consensus campaign is already registered')
    alpa_sources = (*ADAPTER, *ALPA_FILES)
    gate = ALPA / 'paired-gate-v1'
    alpa = put('alpa-gate-v1', [*ALPA_RUN, 'gate', gate, '--arms', *ARMS], alpa_sources, -5, DLC, inputs=engineering[:2])
    alpa_proof = put('alpa-gate-rpc-v1', [*RPC_RUN, gate], ('alpa_cpu.sh', 'alpa_accept_rpc.py'), -5, DLC, gpus=0,
                     after=[alpa], inputs=[gate / 'accepted.json'])
    alpa_batches, alpa_dependencies = [gate], [alpa_proof]
    for i in range(8):
        name = f'shard-{i:02}-v1'
        batch = ALPA / name
        job = DLC if i % 2 == 0 else SECOND_DLC
        entry = put('alpa-' + name, [*ALPA_RUN, 'full', batch, '--shard', i, '--shards', 8, '--arms', *ARMS],
                    alpa_sources, -4, job, after=[alpa_proof], inputs=[gate / 'native-rpc-proof.json'])
        proof = put(f'alpa-shard-{i:02}-rpc-v1', [*RPC_RUN, batch], ('alpa_cpu.sh', 'alpa_accept_rpc.py'), -4, job,
                    gpus=0, after=[entry], inputs=[batch / 'accepted.json'])
        alpa_batches.append(batch)
        alpa_dependencies.append(proof)
    put('alpa-aggregate-v1', [*ALPA_RUN, 'aggregate', ALPA / 'paired-aggregate-v1', '--arms', *ARMS, '--batches', *alpa_batches],
        alpa_sources, -4, DLC, gpus=0, after=alpa_dependencies)

    nav_sources = (*ADAPTER, *NAV_FILES)
    nav_gate = 'paired-gate-v1'
    nav = put('navsafe-gate-v1', [*NAV_RUN, 'gate', nav_gate, '--arms', *ARMS], nav_sources, -5, SECOND_DLC,
              inputs=[engineering[2], NAV / 'freeze.json'])
    nav_batches, nav_dependencies = [nav_gate], [nav]
    for i in range(4):
        batch = f'balanced-shard-{i:02}-v1'
        job = SECOND_DLC if i < 2 else DLC
        entry = put('navsafe-' + batch, [*NAV_RUN, 'balanced', batch, '--shard', i], nav_sources, -4, job,
                    after=[nav], inputs=[NAV / nav_gate / 'accepted.json', NAV / 'schedule.json'])
        nav_batches.append(batch)
        nav_dependencies.append(entry)
    put('navsafe-aggregate-v1', [*NAV_RUN, 'aggregate', 'paired-aggregate-v1', '--arms', *ARMS, '--batches', *nav_batches],
        nav_sources, -4, SECOND_DLC, gpus=0, after=nav_dependencies)
    write(CAMPAIGN, {'registered_utc': datetime.now(timezone.utc).isoformat(), 'arms': ARMS,
          'official_populations': {key: len(value) for key, value in cohorts.items()}, 'actor_manifest_sha256': sha(LOCK),
          'population_manifest_sha256': sha(SOURCE), 'engineering_sha256': {str(path): sha(path) for path in engineering},
          'tasks': published})


if __name__ == '__main__':
    main()
