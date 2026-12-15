"""Replace unclaimed NavSafe full shards with the already frozen balanced scheduler."""
from datetime import datetime, timezone
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from navsafe_runner import ROOT, read, sha, write
from navsafe_balanced import FORECAST
from policy import HERE, TASK
from submit_campaign import BASELINE, DLC, SECOND_DLC, submit


POOL = TASK.parents[1] / 'compute-pool/pools/main'
SPECS = TASK / 'records/edge-cluster/tasks'
GATE = 'c4-e4-navsafe-paired-gate-v1'
AGGREGATE = 'c4-e4-navsafe-paired-aggregate-v1'
SHARDS = [f'c4-e4-navsafe-paired-shard-{i:02}-v1' for i in range(8)]
REPLACEMENTS = [f'c4-e4-navsafe-paired-balanced-{i:02}-v2' for i in range(4)]
LABELS = [f'paired-balanced-{i:02}-v2' for i in range(4)]
ARCHIVE = TASK / 'records/edge-cluster/edge-external-navsafe-balance-archive'


def task_file(ident):
    return POOL / 'tasks' / f'{ident}.json'


def unclaimed(ident):
    return not any((POOL / rel).exists() for rel in (f'claims/{ident}', f'results/{ident}', f'results/{ident}.json'))


def archived(ident):
    return ARCHIVE / f'{ident}.json'


def copy_exact(source, target):
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        name = Path(stream.name)
        try:
            stream.write(source.read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
            name.replace(target)
        finally:
            name.unlink(missing_ok=True)


def restore(verify=True):
    original = [*SHARDS, AGGREGATE]
    active = [*REPLACEMENTS, AGGREGATE]
    if not all(unclaimed(ident) for ident in active):
        raise ValueError('A claimed replacement must remain in the live queue')
    if verify and not all(archived(ident).is_file() for ident in original):
        raise ValueError('Missing archived source task specification')
    if verify:
        signed = read(ARCHIVE / 'receipt.json')['old_specs_sha256']
        if set(signed) != set(original) or any(sha(archived(ident)) != signed[ident] for ident in original):
            raise ValueError('Archived original task signatures did not verify')
    for ident in active:
        current = task_file(ident)
        if current.exists() and (ident in REPLACEMENTS or (archived(ident).is_file() and sha(current) != sha(archived(ident)))):
            os.rename(current, ARCHIVE / f'{ident}.replacement.json')
    for ident in original:
        snapshot = archived(ident)
        if not snapshot.is_file():
            continue
        if not task_file(ident).exists():
            copy_exact(snapshot, task_file(ident))
        if not (sha(snapshot) == sha(task_file(ident))):
            raise ValueError(f'Original specification restoration did not verify: {ident}')
        copy_exact(snapshot, SPECS / f'{ident}.json')


def promote():
    original = [*SHARDS, AGGREGATE]
    lock = read(ROOT / 'freeze.json')
    proof = read(FORECAST)
    groups = proof['layouts']['4']['shards']
    ids = [token for group in groups for token in group]
    if (proof['phase_freeze_sha256'] != sha(ROOT / 'freeze.json') or len(set(ids)) != len(ids) or len(ids) != 264
            or set(ids) != {row['token'] for row in lock['rows']}.difference(lock['gate_tokens'])):
        raise ValueError('The balanced schedule does not hold the unchanged 280-scene population')
    if not all(unclaimed(ident) for ident in original) or (ROOT / 'paired-gate-v1/accepted.json').exists():
        raise ValueError('A formal shard or gate may already have made the original layout runnable')
    if any(task_file(ident).exists() for ident in REPLACEMENTS):
        raise ValueError('An earlier replacement campaign needs reconciliation')
    prepared = {ident: read(task_file(ident)) for ident in original}
    original_digest = {ident: sha(task_file(ident)) for ident in original}
    if any(spec['group'] != 'c4-vla1202-edge' or original_digest[ident] != sha(SPECS / f'{ident}.json')
           for ident,spec in prepared.items()):
        raise ValueError('Changed or nonproject queue specification')
    sources = [HERE / name for name in ('navsafe_balanced.py','navsafe_runner.py','navsafe_scene.py','navsafe.sh',
                'navsafe_policy_python.sh','navsafe_policy_server.py','policy.py')]
    inputs = [ROOT / 'paired-gate-v1/accepted.json', FORECAST]
    ARCHIVE.mkdir(exist_ok=False)
    try:
        for index,(ident,label) in enumerate(zip(REPLACEMENTS,LABELS,strict=True)):
            command = ['{python}','-B','src/edge_external/navsafe_balanced.py','launch',label,'--shard',index,'--shards',4,
                       '--arms',*BASELINE]
            submit(ident,command,sources,gpus=16,priority=-8,deps=[GATE],gates=inputs,job=DLC if index<2 else SECOND_DLC)
        for ident in reversed(original):
            if not unclaimed(ident) or sha(task_file(ident)) != original_digest[ident]:
                raise ValueError(f'Formal queue state changed before archive: {ident}')
            os.rename(task_file(ident), archived(ident))
        command = ['{python}','-B','src/edge_external/navsafe_runner.py','aggregate','paired-aggregate-v1',
                   '--arms',*BASELINE,'--batches','paired-gate-v1',*LABELS]
        submit(AGGREGATE,command,sources,gpus=0,priority=-6,deps=[GATE,*REPLACEMENTS])
    except BaseException:
        restore(verify=False)
        raise
    if any(sha(archived(ident)) != original_digest[ident] for ident in original):
        raise ValueError('Archived original task bytes changed')
    write(ARCHIVE / 'receipt.json', {'snapshot_utc':datetime.now(timezone.utc).isoformat(),'old_specs_sha256':original_digest,
          'preserved_gate':GATE,'balanced_schedule_sha256':sha(FORECAST), 'unchanged_aggregate_id':AGGREGATE,
          'replacements':REPLACEMENTS, 'restore_command':'python3 -B src/edge_external/promote_navsafe_balanced.py --restore',
          'restore_requires_all_replacements_unclaimed':True})


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore',action='store_true')
    args=parser.parse_args()
    if args.restore:
        restore()
    else:
        promote()
