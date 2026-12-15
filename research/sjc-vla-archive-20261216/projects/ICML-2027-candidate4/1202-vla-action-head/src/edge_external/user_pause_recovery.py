"""Preserve the AlpaSim pause and assign remaining NavSafe work to its reserved node."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
from time import sleep

from interleave_campaigns import RUNTIME, TASK, read, sha, write
from promote_navsafe_balanced import POOL, SPECS, copy_exact, task_file, unclaimed
from submit_campaign import DLC, SECOND_DLC, submit


ALPA_PAUSE = RUNTIME/'alpa-user-pause-v1.json'
NAV_ARCHIVE = SPECS.parent/'edge-external-navsafe-one-node-v1'
NAV_READY = RUNTIME/'navsafe-one-node-v1.json'


def restore_alpa():
    pause = read(ALPA_PAUSE)
    if pause['status'] != 'USER_PAUSED_ALPASIM_GPU_CLAIMS':
        raise ValueError('Expected the complete signed pause receipt')
    rows = pause['entries']
    for name, row in rows.items():
        archived = Path(row['archived_file'])
        live = task_file(name)
        spec = read(archived)
        if (Path(row['former_live_path']) != live or spec['id'] != name or spec['group'] != 'c4-vla1202-edge'
                or spec['resources']['gpus'] != 16 or sha(archived) != row['sha256'] or sha(SPECS/live.name) != row['sha256']):
            raise ValueError(f'Archived AlpaSim task provenance changed: {name}')
        if live.is_file() and sha(live) != row['sha256']:
            raise ValueError(f'Never overwrite a different live AlpaSim definition: {name}')
        if not live.is_file() and not unclaimed(name):
            raise ValueError(f'Inspect an already assigned or completed task individually: {name}')
    for name, row in rows.items():
        live = task_file(name)
        if not live.is_file():
            copy_exact(Path(row['archived_file']), live)
    if any(sha(task_file(n)) != r['sha256'] for n,r in rows.items()):
        raise ValueError('Restored device bindings or scientific recipes differ from the pause receipt')
    write(RUNTIME/'alpa-user-resume-v1.json', {'resumed_utc':datetime.now(timezone.utc).isoformat(),
          'pause_sha256':sha(ALPA_PAUSE), 'restored_task_sha256':{n:r['sha256'] for n,r in rows.items()}})


def reserve_navsafe():
    archive = NAV_ARCHIVE
    rows = {}
    for file in sorted((POOL/'tasks').glob('c4-e4-*navsafe-*.json')):
        spec = read(file)
        argv = spec['argv']
        if spec['group'] != 'c4-vla1202-edge' or spec['resources']['gpus'] != 16 or not unclaimed(file.stem):
            continue
        if '--job' in argv and argv[argv.index('--job')+1] == DLC:
            digest = sha(file)
            if sha(SPECS/file.name) != digest:
                raise ValueError(f'Unexpected changed original project queue definition {file.stem}')
            rows[file.stem] = spec,digest
    if not rows or NAV_READY.exists():
        raise ValueError('Expect the unclaimed original NavSafe definitions before transfer')
    archive.mkdir(exist_ok=False)
    retired, installed = [], []
    workspace = str(TASK.parents[1])
    try:
        for name, (_,digest) in rows.items():
            path = task_file(name)
            if unclaimed(name) and sha(path) == digest:
                path.rename(archive/path.name)
                retired.append(name)
        sleep(8)
        for name in tuple(retired):
            spec, digest = rows[name]
            old = archive/f'{name}.json'
            if not unclaimed(name):
                copy_exact(old, task_file(name))
                retired.remove(name)
                continue
            if sha(old) != digest:
                raise ValueError(f'Original queue definition changed while in archive {name}')
            argv = spec['argv']
            command = [part.replace('{workspace}', workspace) for part in argv[argv.index('--')+1:]]
            code = [Path(part.replace('{workspace}',workspace)) for part in spec['code_files'] if '/src/edge_external/' in part]
            gates = [Path(path) for path in spec['required_paths'] if Path(path).is_relative_to(TASK)]
            submit(name, command, code, gpus=16, priority=spec['priority'], job=SECOND_DLC, deps=spec['after'], gates=[NAV_READY,*gates])
            installed.append(name)
        if any(not unclaimed(name) for name in installed):
            raise ValueError('A replacement was assigned before the signed manifest existed')
        details = {'registered_utc':datetime.now(timezone.utc).isoformat(), 'from':DLC, 'to':SECOND_DLC,
                   'existing_assignments_untouched':True,'old_task_sha256':{n:rows[n][1] for n in installed},
                   'current_task_sha256':{n:sha(task_file(n)) for n in installed}, 'same_roster_and_argv':True}
        write(archive/'receipt.json',details)
        write(NAV_READY,details)
        print(NAV_READY)
    except BaseException:
        for name in reversed(installed):
            if not unclaimed(name):
                raise RuntimeError(f'Leave the newly claimed NavSafe assignment intact: {name}')
            os.rename(task_file(name),archive/f'{name}.cancelled.json')
        for name in retired:
            original = archive/f'{name}.json'
            if not task_file(name).exists() and sha(original) == rows[name][1]:
                copy_exact(original, task_file(name))
                copy_exact(original, SPECS/original.name)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('reserve-navsafe','restore-alpa-after-user-authorization'))
    if parser.parse_args().action == 'reserve-navsafe':
        reserve_navsafe()
    else:
        restore_alpa()
