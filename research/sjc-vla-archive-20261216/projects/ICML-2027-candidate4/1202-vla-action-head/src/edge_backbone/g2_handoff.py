"""Release only the owned G2 feature allocation after the training inputs are accepted."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import socket
import subprocess
from time import monotonic, sleep

from extract import HERE, RUNTIME, TASK, SPECS, digest, read, save


JOB = 'dlc1y655hnd6ohva'
NODE = f'{JOB}-master-0'
POOL = TASK.parents[1] / 'compute-pool/pools/main'
RELEASE_TASK = 'c4-1202-edge-release-features-formal-v1'
G2_TASK = 'c4-1202-edge-g2-features-formal-v1'
CONTROL_TASK = 'c4-1202-edge-g2-feature-handoff-v2'
RESUME_TASK = 'c4-1202-edge-g2-features-resume-v2'
PACK_TASK = 'c4-edge-1204-student-pack-v1'
STUDENT_TASK = 'c4-edge-1204-student-design-v1'
PACK_RECEIPT = TASK / 'runtime/edge_student/priority-pack-v1/complete.json'
STUDENT_RECEIPT = TASK / 'runtime/edge_student/grid-v1/complete.json'
HANDOFF = RUNTIME / 'g2-handoff'
G2_PLAN_ARG = 'runtime/edge_backbone/sft-g2-formal-priority-plans'
G2_OUTPUT_ARG = 'runtime/edge_backbone/sft-g2-formal'
GATE_ARG = 'runtime/edge_backbone/sft-g2-dlc-gate/gate.json'
G2_OUTPUT = TASK / G2_OUTPUT_ARG
G2_PLANS = TASK / G2_PLAN_ARG
G2_PYTHON = Path('/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python')


def utc():
    return datetime.now(timezone.utc).isoformat()


def proc_fields(pid):
    path = Path('/proc') / str(pid)
    stat = (path / 'stat').read_text()
    fields = stat[stat.rfind(')') + 2:].split()
    argv = (path / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    required = {'COMPUTE_POOL_TASK', 'COMPUTE_POOL_NODE', 'COMPUTE_POOL_RUN_DIR'}
    environment = {}
    for item in (path / 'environ').read_bytes().split(b'\0'):
        key, _, val = item.partition(b'=')
        if key.decode(errors='ignore') in required:
            environment[key.decode()] = val.decode()
    return dict(pid=pid, parent=int(fields[1]), pgid=int(fields[2]), start_ticks=fields[19],
                pid_namespace=os.readlink(path / 'ns/pid'), cwd=Path(os.readlink(path / 'cwd')),
                state=fields[0], argv=argv, environment=environment, owner_uid=path.stat().st_uid)


def verify_base(proc, pgid):
    expected = dict(COMPUTE_POOL_TASK=G2_TASK, COMPUTE_POOL_NODE=NODE,
                    COMPUTE_POOL_RUN_DIR=str(POOL / 'claims' / G2_TASK))
    if (proc['pgid'] != pgid or proc['cwd'] != TASK or proc['state'] == 'Z'
            or proc['owner_uid'] != os.getuid() or proc['environment'] != expected):
        raise RuntimeError(f'Process {proc["pid"]} does not belong to the authorized project task')


def identify():
    start = read(POOL / 'claims' / G2_TASK / 'STARTED.json')
    owner = start['owner']
    if (start['task'] != G2_TASK or owner['instance_id'] != JOB or owner['node'] != NODE
            or start['allocation']['devices'] != list(range(16))):
        raise RuntimeError('Unexpected G2 task STARTED.json')
    leader_id = start['identity']
    pid = leader_id['pid']
    if start['pgid'] != pid or leader_id['boot'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
        raise RuntimeError('Queue start identity does not match this instance')
    lead = proc_fields(pid)
    verify_base(lead, pid)
    expected_argv = ['-B', 'src/edge_backbone/launch.py', 'formal', G2_PLAN_ARG, G2_OUTPUT_ARG, '--gate', GATE_ARG]
    if (lead['argv'][1:] != expected_argv or lead['start_ticks'] != leader_id['start_ticks']
            or lead['pid_namespace'] != leader_id['pid_namespace']):
        raise RuntimeError('G2 launcher command or process identity differs')
    children_file = Path(f'/proc/{pid}/task/{pid}/children')
    children = []
    for child_pid in map(int, children_file.read_text().split()):
        try:
            child = proc_fields(child_pid)
        except FileNotFoundError:
            continue
        argv = child['argv']
        prefix = [str(G2_PYTHON), '-Bu', str(HERE / 'extract.py'), 'run', G2_PLAN_ARG, G2_OUTPUT_ARG, '--rank']
        if (child['parent'] != pid or child['pid_namespace'] != leader_id['pid_namespace']
                or argv[:len(prefix)] != prefix or len(argv) != len(prefix) + 7
                or argv[len(prefix) + 1:] != ['--ranks', '32', '--splits', 'TRAIN', 'TUNE', 'TEST']):
            raise RuntimeError(f'Unexpected launcher child process {child_pid}')
        verify_base(child, pid)
        child['rank'] = int(argv[len(prefix)])
        children.append(child)
    ranks = {p['rank'] for p in children}
    if not ranks or len(ranks) != len(children) or not ranks.issubset(range(32)):
        raise RuntimeError('No unambiguously owned extraction ranks')
    return lead, sorted(children, key=lambda child: child['rank'])


def priority_receipt(variant):
    plan = RUNTIME / f'{variant}-formal-priority-plans'
    root = RUNTIME / f'{variant}-formal'
    path = root / 'priority-ready.json'
    marker = read(path)
    if marker['status'] != 'accepted' or set(marker['splits']) != {'TRAIN', 'TUNE'}:
        raise ValueError(f'Unexpected priority readiness: {path}')
    for split, expected_scenes, expected_chunks in (('TRAIN', 8192, 128), ('TUNE', 2048, 32)):
        plan_path = plan / split / 'plan.json'
        info = read(plan_path)
        prefix = [c for c in info['chunks'] if c.get('priority')]
        expected_marker = dict(count=expected_scenes, plan_sha256=digest(plan_path),
                               chunks=[c['name'] for c in prefix])
        if marker['splits'][split] != expected_marker or len(prefix) != expected_chunks:
            raise ValueError(f'Priority cohort mismatch: {variant}/{split}')
        for c in prefix:
            receipt = read(root / split / c['name'] / 'complete.json')
            if (receipt['count'] != c['count'] or receipt['rows_sha256'] != c['sha256']
                    or receipt['plan_sha256'] != expected_marker['plan_sha256'] or set(receipt['files']) != set(SPECS)):
                raise ValueError(f'Priority chunk identity mismatch: {variant}/{split}/{c["name"]}')
    return dict(path=str(path), sha256=digest(path), splits={s: v['count'] for s, v in marker['splits'].items()})


def committed(output):
    result = {}
    for split in ('TRAIN', 'TUNE', 'TEST'):
        plan = G2_PLANS / split / 'plan.json'
        binding = digest(plan)
        blocks = {}
        for c in read(plan)['chunks']:
            path = output / split / c['name'] / 'complete.json'
            if path.exists():
                row = read(path)
                if row['rows_sha256'] != c['sha256'] or row['plan_sha256'] != binding or row['count'] != c['count']:
                    raise ValueError(f'Conflicting committed G2 block: {path}')
                blocks[c['name']] = dict(count=row['count'], sha256=digest(path))
        result[split] = dict(chunks=len(blocks), scenes=sum(v['count'] for v in blocks.values()), receipts=blocks)
    return result


def check_student():
    task_path = POOL / 'tasks' / f'{STUDENT_TASK}.json'
    task = read(task_path)
    is_student = task['argv'][-2:] == ['src/edge_student/campaign.py', 'fit']
    is_bound = f'/dev/shm/icml-candidate4-1202-edge-20261204/{JOB}' in task['required_paths']
    if (task['id'] != STUDENT_TASK or not is_student or not is_bound or task['resources']['gpus'] != 16
            or PACK_TASK not in task['after']):
        raise ValueError('The enrolled student does not use the accepted input and authorized nodename')
    deps = {id: read(POOL / 'results' / f'{id}.json') for id in task['after']}
    if any(row['status'] != 'COMPLETE' for row in deps.values()) or read(PACK_RECEIPT)['status'] != 'TRAIN_FIT_DESIGN_PACKED':
        raise RuntimeError('Student prerequisite manifests and scientific acceptance must be complete')
    if (POOL / 'results' / f'{STUDENT_TASK}.json').is_file():
        raise RuntimeError('Student task already has a terminal queue result')
    return dict(task=STUDENT_TASK, task_sha256=digest(task_path), pack=PACK_TASK, pack_sha256=digest(PACK_RECEIPT))


def handoff():
    HANDOFF.mkdir(parents=True, exist_ok=True)
    control_receipt = HANDOFF / 'partial-completion.json'
    if control_receipt.is_file():
        print(control_receipt.read_text(), end='')
        return
    ready = {name: priority_receipt(name) for name in ('release', 'sft-g2')}
    student = check_student()
    old_result = POOL / 'results' / f'{G2_TASK}.json'
    if old_result.is_file():
        raise RuntimeError('G2 original job already terminated before any authorized switch')
    leader, children = identify()
    chosen = children[0]
    pid = chosen['pid']
    intent = dict(status='controlled-stop-request', original_task=G2_TASK, release_task=RELEASE_TASK,
                  control_task=CONTROL_TASK, planned_resume=RESUME_TASK, node=NODE, student=student,
                  leader=leader['pid'], worker=pid, worker_rank=chosen['rank'], worker_start_ticks=chosen['start_ticks'],
                  ready=ready, committed_before_signal=committed(G2_OUTPUT), published_at=utc())
    fd = os.pidfd_open(pid)
    try:
        now = proc_fields(pid)
        verify_base(now, leader['pid'])
        if any(now[k] != chosen[k] for k in now if k != 'state'):
            raise RuntimeError('Worker identity changed immediately before signal')
        save(HANDOFF / 'stop-intent.json', intent)
        signal.pidfd_send_signal(fd, signal.SIGTERM)
    finally:
        os.close(fd)
    deadline = monotonic() + 180
    while not old_result.is_file():
        if monotonic() > deadline:
            raise TimeoutError('Queue still owns G2 after the controlled signal; no completion claimed')
        sleep(3)
    outcome = read(old_result)
    if outcome['status'] != 'FAILED' or outcome['returncode'] == 0 or outcome['node'] != NODE:
        raise RuntimeError('Expected nonzero process exit for the controlled partial completion')
    for child in children:
        try:
            remaining = proc_fields(child['pid'])
        except FileNotFoundError:
            continue
        if remaining['start_ticks'] == child['start_ticks']:
            raise RuntimeError('A previously owned extraction process still exists')
    receipt = dict(status='accepted-controlled-partial-completion', original_queue_status=outcome['status'],
                   original_result_sha256=digest(old_result), stop_intent_sha256=digest(HANDOFF / 'stop-intent.json'),
                   node=NODE, release_task=RELEASE_TASK, original_task=G2_TASK, resume_task=RESUME_TASK,
                   student_task=STUDENT_TASK, committed=committed(G2_OUTPUT), published_at=utc())
    save(control_receipt, receipt)
    print(f'Controlled partial completion accepted: {control_receipt}', flush=True)


def resume():
    partial = HANDOFF / 'partial-completion.json'
    old = read(partial)
    if old['status'] != 'accepted-controlled-partial-completion' or old['resume_task'] != RESUME_TASK:
        raise RuntimeError('G2 resume lacks a completed controlled handoff')
    queue = read(POOL / 'results' / f'{STUDENT_TASK}.json')
    if queue['status'] != 'COMPLETE' or read(STUDENT_RECEIPT)['status'] != 'FIT_GRID_FROZEN':
        raise RuntimeError('Training is not scientifically accepted')
    before = committed(G2_OUTPUT)
    for split, data in old['committed'].items():
        if any(before[split]['receipts'].get(k) != v for k, v in data['receipts'].items()):
            raise RuntimeError('G2 committed receipt identities changed during student training')
    command = ['python3', '-B', str(HERE / 'launch.py'), 'formal', G2_PLAN_ARG, G2_OUTPUT_ARG, '--gate', GATE_ARG,
               '--splits', 'TRAIN', 'TEST', 'TUNE']
    subprocess.run(command, cwd=TASK, check=True)
    final = committed(G2_OUTPUT)
    for split, expected in dict(TRAIN=85813, TEST=12146, TUNE=17475).items():
        if final[split]['scenes'] != expected or any(final[split]['receipts'].get(k) != v
                                               for k, v in before[split]['receipts'].items()):
            raise RuntimeError(f'Full resume changed a published receipt or coverage: {split}')
    save(HANDOFF / 'resumed-full-completion.json', dict(status='accepted-resumed-full-completion', node=NODE,
                original_task=G2_TASK, resume_task=RESUME_TASK, student_task=STUDENT_TASK,
                controlled_receipt_sha256=digest(partial), student_receipt_sha256=digest(STUDENT_RECEIPT),
                prior_scenes={k: v['scenes'] for k, v in before.items()},
                full_scenes={k: v['scenes'] for k, v in final.items()},
                split_acceptance_sha256={k: digest(G2_OUTPUT / k / 'complete.json') for k in final}, published_at=utc()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['probe', 'handoff', 'resume'])
    command = parser.parse_args().command
    expected_task = {'probe': 'c4-1202-edge-g2-feature-handoff-probe-v1', 'handoff': CONTROL_TASK, 'resume': RESUME_TASK}
    if socket.gethostname() != NODE or os.environ.get('COMPUTE_POOL_TASK') != expected_task[command]:
        raise RuntimeError('The control tool must run in its authorized project task and node')
    if command == 'probe':
        leader, kids = identify()
        HANDOFF.mkdir(parents=True, exist_ok=True)
        save(HANDOFF / 'ownership-probe.json', dict(status='verified-owned-processes', node=NODE, task=G2_TASK,
             launcher=leader['pid'], workers=[dict(pid=p['pid'], rank=p['rank']) for p in kids], tested_at=utc()))
        print(f'Ownership checked for launcher {leader["pid"]} and {len(kids)} ranks', flush=True)
    else:
        {'handoff': handoff, 'resume': resume}[command]()


if __name__ == '__main__':
    main()
