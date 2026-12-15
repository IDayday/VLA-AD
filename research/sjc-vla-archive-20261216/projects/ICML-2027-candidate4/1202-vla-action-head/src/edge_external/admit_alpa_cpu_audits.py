"""Allow existing AlpaSim native CPU audits to run during whole-node PPU jobs."""

from datetime import datetime, timezone
import os
from pathlib import Path
from time import sleep

from interleave_campaigns import ALPA_AGG, RUNTIME, TASK, read, sha, write
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed
from submit_campaign import DLC, SECOND_DLC, submit


ARCHIVE = SPECS.parent/'edge-external-alpa-native-cpu-priority-v1'
RECEIPT = RUNTIME/'alpa-native-cpu-priority-v1.json'
PRIORITY = -22


def expected_ids():
    original = {ALPA_AGG, 'c4-e4-alpa-paired-final-rpc-v3', *(f'c4-e4-alpa-rpc-interleave-{i:02}-v3' for i in range(16))}
    local_record = read(RUNTIME/'local-alpasim-lanes.json')['tasks']
    local = {'c4-e4-lc-alpa-gate-rpc-v1-p12', *(name for name in local_record if '-rpc-' in name or '-aggregate-' in name)}
    newest = read(RUNTIME/'ungated-campaign.json')['domains']['alpasim']['tasks']
    single = {name for name in newest if any(marker in name for marker in ('-rpc-', '-native-', '-aggregate-'))}
    return sorted(original|local|single)


def main():
    tasks = [name for name in expected_ids() if task_file(name).is_file() and unclaimed(name)]
    old = {name: read(task_file(name)) for name in tasks}
    anchor = {name: sha(task_file(name)) for name in tasks}
    if RECEIPT.exists() or not tasks:
        raise ValueError('Expect still-unclaimed and previously unmodified CPU audit definitions')
    for name, spec in old.items():
        if (spec['resources'] != {'gpus':0,'cpus':20,'memory_gb':72.} or spec['group'] != 'c4-vla1202-edge'
                or anchor[name] != sha(SPECS/f'{name}.json')):
            raise ValueError(f'Reject a nonmatching, GPU, or external queue entry: {name}')
    ARCHIVE.mkdir(exist_ok=False)
    moved, staged = [], []
    workspace = str(TASK.parents[1])
    try:
        for name in tasks:
            if unclaimed(name) and sha(task_file(name)) == anchor[name]:
                task_file(name).rename(ARCHIVE/f'{name}.json')
                moved.append(name)
        sleep(8)
        for name in tuple(moved):
            path = ARCHIVE/f'{name}.json'
            if not unclaimed(name):
                copy_exact(path, task_file(name))
                moved.remove(name)
                continue
            spec = old[name]
            argv = spec['argv']
            job = argv[argv.index('--job')+1]
            if job not in (DLC,SECOND_DLC):
                raise ValueError(f'Unsupported task binding for the authorized CPU audit: {job}')
            command = [value.replace('{workspace}',workspace) for value in argv[argv.index('--')+1:]]
            sources = [Path(value.replace('{workspace}',workspace)) for value in spec['code_files'] if '/src/edge_external/' in value]
            gates = [Path(value) for value in spec['required_paths'] if Path(value).is_relative_to(TASK)]
            submit(name, command, sources, gpus=0, priority=PRIORITY, job=job, deps=spec['after'], gates=[RECEIPT,*gates])
            staged.append(name)
        if any(not unclaimed(name) or sha(ARCHIVE/f'{name}.json') != anchor[name] for name in staged):
            raise ValueError('Unexpected CPU audit ownership during reissue')
        record = {'registered_utc':datetime.now(timezone.utc).isoformat(),'priority':PRIORITY,
                  'rationale':'A whole-node GPU job leaves spare host cores, but snapshot-based reservation can otherwise starve same-level CPU scoring behind further ready GPUs.',
                  'previous_sha256':{name:anchor[name] for name in staged},'current_sha256':{name:sha(task_file(name)) for name in staged},
                  'existing_gpu_definitions_replaced':[],'resource_changes':[]}
        write(ARCHIVE/'receipt.json',record)
        write(RECEIPT,record)
        print(RECEIPT)
    except BaseException:
        for name in reversed(staged):
            if not unclaimed(name):
                raise RuntimeError(f'Leave currently running native audit untouched: {name}')
            os.rename(task_file(name), ARCHIVE/f'{name}.cancelled.json')
        for name in moved:
            source = ARCHIVE/f'{name}.json'
            if not task_file(name).exists() and sha(source) == anchor[name]:
                copy_exact(source, task_file(name))
                copy_exact(source, SPECS/source.name)
        raise


if __name__ == '__main__':
    main()
