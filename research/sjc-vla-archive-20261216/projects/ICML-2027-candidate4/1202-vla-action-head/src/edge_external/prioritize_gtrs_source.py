"""Move only the unclaimed GTRS fit ahead of optional closed-loop work on its existing node."""

import os
from pathlib import Path
import subprocess
import sys
from time import sleep

from gtrs_teacher_source import OUT, TASK, digest, read, utc, write
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed
from submit_campaign import DLC

NAME = 'c4-e4-gtrs-three-students-source-train-v1'
ARCHIVE = SPECS.parent / 'edge-external-gtrs-source-priority-v1'
APPROVAL = OUT / 'source-priority.json'


def promote():
    path = task_file(NAME)
    old = read(path)
    argv = old['argv']
    current_definition = digest(path)
    proof_copy = SPECS / path.name
    if (old['priority'] != 2 or old['resources']['gpus'] != 16 or not unclaimed(NAME)
            or argv[argv.index('--job') + 1] != DLC or current_definition != digest(proof_copy)):
        raise ValueError('Do not touch a previously claimed or changed source task')
    ARCHIVE.mkdir(exist_ok=False)
    retired = ARCHIVE / path.name
    command = [s.replace('{workspace}', str(TASK.parents[1])) for s in argv[argv.index('--') + 1:]]
    if not unclaimed(NAME) or digest(path) != current_definition:
        raise ValueError('The original GTRS fit was assigned during validation')
    path.rename(retired)
    try:
        sleep(8)
        if not unclaimed(NAME):
            copy_exact(retired, path)
            raise ValueError('Leave the new claim bound to its original GTRS task')
        submit = [sys.executable, '-B', 'src/edge_cluster/submit.py', NAME, '--job', DLC,
                  '--gpus', str(old['resources']['gpus']), '--cpus', str(old['resources']['cpus']),
                  '--mem-gb', str(old['resources']['memory_gb']), '--priority', '-13', '--require-input', str(APPROVAL)]
        for item in old['required_paths']:
            input_path = Path(item)
            if input_path.is_relative_to(TASK):
                submit.extend(('--require-input', str(input_path)))
        for target in old['after']:
            submit.extend(('--after', target))
        for name in old['code_files']:
            expanded = name.replace('{workspace}', str(TASK.parents[1]))
            if '/src/edge_external/' in expanded:
                submit.extend(('--code', str(Path(expanded).relative_to(TASK))))
        subprocess.run([*submit, '--', *command], cwd=TASK, check=True, stdout=subprocess.DEVNULL)
        fresh = read(path)
        if (fresh['priority'] != -13 or fresh['argv'] != old['argv'] or fresh['resources'] != old['resources']
                or fresh['code_files'] != old['code_files'] or not unclaimed(NAME)
                or set(fresh['required_paths']) != {*old['required_paths'], str(APPROVAL)}
                or digest(retired) != current_definition or digest(path) != digest(proof_copy)):
            raise ValueError('Only source-task priority and its release receipt may change')
        payload = {'utc': utc(), 'task': NAME, 'job': DLC, 'before': current_definition, 'after': digest(path),
                   'priority': -13, 'original_priority': 2, 'running_jobs_touched': False,
                   'reason': 'Prioritize the short source qualification ahead of optional closed-loop work.'}
        write(ARCHIVE / 'receipt.json', payload)
        write(APPROVAL, payload)
    except BaseException:
        if not APPROVAL.exists() and unclaimed(NAME):
            if path.exists() and digest(path) != current_definition:
                os.rename(path, ARCHIVE / 'cancelled-replacement.json')
            if not path.exists():
                copy_exact(retired, path)
            copy_exact(retired, proof_copy)
        raise


if __name__ == '__main__':
    promote()
