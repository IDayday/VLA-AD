"""Preserve virtual-environment startup when the queue canonicalizes executable paths."""
from pathlib import Path
import os

from policy import HERE, TASK, read, sha
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed, write
from submit_campaign import submit


ARCHIVE = TASK/'records/edge-cluster/edge-external-alpa-cpu-launch-archive'
TARGETS = {
    'c4-e4-alpa-paired-gate-v1-rpc':'alpa_accept_rpc.py',
    'c4-e4-alpa-guard-gate-v1-rpc':'alpa_accept_rpc.py',
    'c4-e4-alpa-extra-gate-v1-rpc':'alpa_accept_rpc.py',
    'c4-e4-alpa-extra-aggregate-v1':'alpa_extended_report.py',
}


def repair():
    ARCHIVE.mkdir(exist_ok=True)
    replacement = {}
    for task,script in TARGETS.items():
        active = task_file(task)
        recorded = SPECS / f'{task}.json'
        old = read(active)
        if not unclaimed(task) or sha(active) != sha(recorded) or old['group'] != 'c4-vla1202-edge':
            raise ValueError(f'Expected unchanged and unclaimed candidate4 CPU work for {task}')
        expected = f'src/edge_external/{script}'
        original = ARCHIVE / active.name
        if original.exists():
            raise ValueError(f'This CPU entry already has an archived version: {task}')
        offset = old['argv'].index(expected)
        command = ['bash','src/edge_external/alpa_cpu.sh',script,*old['argv'][offset+1:]]
        sources = [HERE / 'alpa_cpu.sh', HERE / script]
        if script == 'alpa_extended_report.py':
            sources += [HERE / 'alpa_runner.py', HERE / 'policy.py']
        os.rename(active, original)
        try:
            submit(task,command,sources,gpus=0,priority=old['priority'],deps=old['after'],job=old['argv'][5])
        except BaseException:
            if not active.exists() and unclaimed(task):
                copy_exact(original,active)
                copy_exact(original,recorded)
            raise
        replacement[task]={'archived_original_sha256':sha(original),'active':sha(active),'venv_launcher':str(sources[0])}
    write(ARCHIVE/'receipt.json',replacement)


if __name__=='__main__':
    repair()
