"""Make a short owned G2 checkpoint window for 16-card World4Scorer evaluation."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep

from export import ROOT, read, teacher, validated_rows, write_json


EDGE = teacher.TASK / 'src/edge_backbone'
sys.path.insert(0, str(EDGE))
from g2_handoff import (G2_OUTPUT, G2_OUTPUT_ARG, G2_PLAN_ARG, G2_PLANS, G2_PYTHON, GATE_ARG, NODE, POOL,
                        committed, priority_receipt, proc_fields)


PRIOR = 'c4-1202-edge-g2-features-resume-v2'
CONTROL = 'c4-1202-edge-world4scorer-window-v1'
WORLD = 'c4-1202-edge-world4scorer-fit-v1'
WINDOW_END = 'c4-1202-edge-world4scorer-window-end-v1'
NEXT = 'c4-1202-edge-g2-features-resume-v3'
STATE = ROOT / 'world-gpu-window'
SPLITS = ['TRAIN', 'TEST', 'TUNE']


def check_own(pid, *, group, args):
    p = proc_fields(pid)
    required = dict(COMPUTE_POOL_TASK=PRIOR, COMPUTE_POOL_NODE=NODE,
                    COMPUTE_POOL_RUN_DIR=str(POOL / 'claims' / PRIOR))
    if (p['argv'][1:] != args or p['environment'] != required or p['pgid'] != group
            or p['owner_uid'] != os.getuid() or p['cwd'] != teacher.TASK or p['state'] == 'Z'):
        raise RuntimeError(f'Unmatched process identity {pid}')
    return p


def kids(parent):
    path = Path(f'/proc/{parent}/task/{parent}/children')
    return [int(pid) for pid in path.read_text().split()]


def claim_identity():
    start = read(POOL / 'claims' / PRIOR / 'STARTED.json')
    leader = start['identity']
    root = leader['pid']
    expected_boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if (start['task'] != PRIOR or start['pgid'] != root or start['owner']['node'] != NODE
            or start['allocation']['devices'] != list(range(16)) or leader['boot'] != expected_boot):
        raise RuntimeError('No matching G2 continuation started on this physical node')
    main = check_own(root, group=root, args=['-B', 'src/edge_backbone/g2_handoff.py', 'resume'])
    if main['start_ticks'] != leader['start_ticks'] or main['pid_namespace'] != leader['pid_namespace']:
        raise RuntimeError('G2 continuation process identity changed')
    launcher, = kids(root)
    new = check_own(launcher, group=root, args=['-B', str(EDGE / 'launch.py'), 'formal', G2_PLAN_ARG, G2_OUTPUT_ARG,
                                                '--gate', GATE_ARG, '--splits', *SPLITS])
    if new['parent'] != root:
        raise RuntimeError('G2 launcher parent mismatch')
    candidates = []
    for pid in kids(launcher):
        args = proc_fields(pid)['argv']
        rank = args[args.index('--rank') + 1]
        detail = check_own(pid, group=root, args=['-Bu', str(EDGE / 'extract.py'), 'run', G2_PLAN_ARG,
                                                G2_OUTPUT_ARG, '--rank', rank, '--ranks', '32', '--splits', *SPLITS])
        if detail['parent'] != launcher or detail['argv'][0] != str(G2_PYTHON) or not 0 <= int(rank) < 32:
            raise RuntimeError(f'Unexpected G2 worker identity: {pid}')
        candidates.append(detail)
    if not 1 <= len(candidates) <= 32:
        raise RuntimeError('No parented G2 ranks to safely release')
    return root, launcher, candidates


def checkpoint():
    cfg = read(POOL / 'tasks' / f'{WORLD}.json')
    if (cfg['id'] != WORLD or cfg['argv'][-3:] != ['src/edge_world/export.py', 'launch',
                                                  'runtime/edge-world-teacher/exports/priority-fit']
            or cfg['resources']['gpus'] != 16 or CONTROL not in cfg['after']
            or f'/dev/shm/icml-candidate4-1202-edge-20261204/{NODE.removesuffix("-master-0")}' not in cfg['required_paths']):
        raise RuntimeError('The fixed World4Scorer job is not queued and bound to the same node')
    plan, _ = validated_rows(ROOT / 'priority-fit')
    if plan['cohort'] != 'priority-fit' or plan['count'] != 5120:
        raise RuntimeError('Expected the short 5120-scene FIT export')
    priority_receipt('sft-g2')
    priority_receipt('release')
    leader, launcher, ranks = claim_identity()
    chosen = ranks[0]
    receipts = committed(G2_OUTPUT)
    now = datetime.now(timezone.utc).isoformat()
    STATE.mkdir(exist_ok=True, parents=True)
    intent = dict(status='controlled-stop-request', node=NODE, previous=PRIOR, world=WORLD, resume=NEXT,
                  leader=leader, launcher=launcher, worker=chosen['pid'], rank_start_ticks=chosen['start_ticks'],
                  committed_before=receipts, time=now)
    fd = os.pidfd_open(chosen['pid'])
    try:
        exact = proc_fields(chosen['pid'])
        if exact['state'] == 'Z' or any(chosen[k] != exact[k] for k in exact if k != 'state'):
            raise RuntimeError('Worker identity changed at World4Scorer window boundary')
        write_json(STATE / 'stop-intent.json', intent)
        signal.pidfd_send_signal(fd, signal.SIGTERM)
    finally:
        os.close(fd)
    previous = POOL / 'results' / f'{PRIOR}.json'
    deadline = monotonic() + 180
    while not previous.is_file():
        if monotonic() > deadline:
            raise TimeoutError('G2 queue allocation did not release')
        sleep(2)
    if read(previous)['status'] != 'FAILED':
        raise RuntimeError('The continued G2 queue task should exit as a controlled partial completion')
    after = committed(G2_OUTPUT)
    if any(after[s]['receipts'].get(k) != v for s, r in receipts.items() for k, v in r['receipts'].items()):
        raise RuntimeError('Published G2 receipts changed during checkpoint')
    write_json(STATE / 'partial-completion.json', dict(status='accepted-controlled-partial-completion',
               previous=PRIOR, world=WORLD, resume=NEXT, queue_result_sha256=teacher.sha(previous),
               committed=after, time=datetime.now(timezone.utc).isoformat()))
    print({k: (v['scenes'], v['chunks']) for k, v in after.items()}, flush=True)


def resume():
    before = read(STATE / 'partial-completion.json')
    world_end = STATE / 'world-window-end.json'
    exit_status = read(world_end)
    if (before['status'] != 'accepted-controlled-partial-completion' or before['resume'] != NEXT
            or exit_status['status'] not in ('world-accepted', 'world-ended-without-acceptance')):
        raise RuntimeError('World4Scorer GPU window or G2 restart gate is incomplete')
    current = committed(G2_OUTPUT)
    if any(current[s]['receipts'].get(k) != v for s, r in before['committed'].items() for k, v in r['receipts'].items()):
        raise RuntimeError('A previously committed G2 byte identity differs')
    subprocess.run(['python3', '-B', str(EDGE / 'launch.py'), 'formal', G2_PLAN_ARG, G2_OUTPUT_ARG,
                    '--gate', GATE_ARG, '--splits', *SPLITS], cwd=teacher.TASK, check=True)
    complete = committed(G2_OUTPUT)
    if any(complete[s]['receipts'].get(k) != v for s, r in before['committed'].items() for k, v in r['receipts'].items()):
        raise RuntimeError('Final merge replaced a checkpointed G2 block')
    counts = {s: v['scenes'] for s, v in complete.items()}
    if counts != dict(TRAIN=85813, TUNE=17475, TEST=12146):
        raise RuntimeError('G2 final population incomplete')
    write_json(STATE / 'resumed-completion.json', dict(status='accepted-resumed-full-completion', previous=PRIOR,
               current=NEXT, counts=counts, prior_scenes={s: r['scenes'] for s, r in before['committed'].items()},
               split_plan_hashes={s: teacher.sha(G2_PLANS / s / 'plan.json') for s in counts},
               teacher_window_sha256=teacher.sha(world_end), time=datetime.now(timezone.utc).isoformat()))


def watch_world():
    result = POOL / 'results' / f'{WORLD}.json'
    deadline = monotonic() + 900
    while not result.is_file():
        if monotonic() > deadline:
            raise TimeoutError('No terminal World4Scorer GPU receipt after the short window')
        sleep(5)
    outcome = read(result)
    science = ROOT / 'priority-fit/complete.json'
    accepted = (outcome['status'] == 'COMPLETE' and science.is_file()
                and read(science)['status'] == 'accepted' and read(science)['count'] == 5120)
    write_json(STATE / 'world-window-end.json', dict(status='world-accepted' if accepted else 'world-ended-without-acceptance',
              task=WORLD, pool_status=outcome['status'], pool_sha256=teacher.sha(result),
              scientific_sha256=teacher.sha(science) if accepted else None,
              time=datetime.now(timezone.utc).isoformat()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['checkpoint', 'watch-world', 'resume'])
    mode = p.parse_args().mode
    if socket.gethostname() != NODE or os.environ.get('COMPUTE_POOL_TASK') != {'checkpoint': CONTROL,
            'watch-world': WINDOW_END, 'resume': NEXT}[mode]:
        raise RuntimeError('World4Scorer window can modify only the owned G2 node and explicitly named task')
    {'checkpoint': checkpoint, 'watch-world': watch_world, 'resume': resume}[mode]()


if __name__ == '__main__':
    main()
