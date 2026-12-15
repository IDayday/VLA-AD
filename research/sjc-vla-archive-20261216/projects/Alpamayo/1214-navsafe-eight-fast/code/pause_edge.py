"""Pause the original Edge run and record a checkpoint for its remaining scene roster."""

import argparse
import json
import os
from pathlib import Path
from runpy import run_path
import signal
import socket
import time

from campaign import BATCH, LEDGER, POOL_PATH, RECORDS, atomic, read, sha, stamp


PAUSE = RECORDS / 'edge-pause.json'


def request():
    job = read(LEDGER)['jobs']['edge']
    ident = job['id']
    folder = POOL_PATH / 'claims' / ident
    owner, started = (read(folder / f'{name}.json') for name in ('OWNER', 'STARTED'))
    assert started['task'] == ident and started['pgid'] == started['identity']['pid']
    assert owner['node'] in read(BATCH / 'records/admission.json')['navtest_allowed_nodes']
    assert not (POOL_PATH / 'results' / f'{ident}.json').exists()
    assert not PAUSE.exists()
    atomic(PAUSE, dict(status='REQUESTED', time=stamp(), id=ident, output=job['output'],
                      owner=owner, identity=started['identity']))


def remote():
    target = read(PAUSE)
    assert target['status'] == 'REQUESTED' and target['id'] == 'edge1214-navsafe-generic8-edge'
    assert socket.gethostname() == target['owner']['node']
    identity = target['identity']
    proc = Path('/proc')
    assert (proc / 'sys/kernel/random/boot_id').read_text().strip() == identity['boot']
    assert os.readlink(proc / 'self/ns/pid') == identity['pid_namespace']
    helpers = run_path(str(BATCH / 'work/stop_navsafe_task.py'))
    process_info, carries_task, descendants, signal_verified = (
        helpers[key] for key in ('process_info', 'carries_task', 'descendants', 'signal_verified'))
    root = identity['pid']
    marker = b'COMPUTE_POOL_TASK=' + target['id'].encode()
    info = process_info(root)
    assert info is not None and info[2:] == (root, root, identity['start_ticks']) and carries_task(root, marker)
    before = descendants(root, marker)
    signal_verified(root, identity['start_ticks'], signal.SIGTERM)

    def settle(seconds):
        deadline = time.monotonic() + seconds
        while True:
            live = descendants(root, marker)
            for pid, original in before.items():
                info = process_info(pid)
                if info is not None and info[0] not in ('Z', 'X') and info[4] == original[4]:
                    live[pid] = info
            if not live or time.monotonic() >= deadline:
                return live
            time.sleep(.5)

    remaining = settle(30)
    for pid, info in remaining.items():
        signal_verified(pid, info[4], signal.SIGTERM)
    live = settle(10) if remaining else {}
    for pid, info in live.items():
        signal_verified(pid, info[4], signal.SIGKILL)
    assert not settle(5)
    print(json.dumps(dict(status='STOPPED', node=socket.gethostname(), task=target['id'], root=root,
                          observed_processes=len(before), forced=len(live), remaining=0)))


def finalize(connection):
    target = read(PAUSE)
    assert target['status'] == 'REQUESTED'
    response = read(connection)
    proof = json.loads(response['Stdout'])
    node = target['owner']['node']
    assert (response['Code'], response['RemoteExitCode'], response['Target']['PodId']) == ('Success', 0, node)
    assert (proof['status'], proof['task'], proof['node'], proof['remaining']) == ('STOPPED', target['id'], node, 0)
    pool_result = POOL_PATH / 'results' / f"{target['id']}.json"
    result = read(pool_result)
    assert result['status'] == 'FAILED' and result['node'] == node
    run = Path(target['output']) / 'evaluation'
    config = read(run / 'run.json')
    assert config['harmonizer'] and config['frames'] == 1200 and config['seed'] == 20261122
    assert config['mode'] == 'fast' and len(config['starts']) == 280
    completed = {}
    for p in sorted((run/'receipts').glob('*.json')):
        row = read(p)
        token = row['token']
        assert config['starts'][row['index']] == token and token not in completed
        scene = run / 'scenarios' / token
        assert row['status'] == read(scene / 'navsafe_metrics.json')['status'] == 'scored'
        for file, field in (('vehicle_states.npy', 'vehicle'), ('trajectory.npy', 'trajectory')):
            assert sha(scene / file) == row[field]
        completed[token] = dict(receipt=str(p), scene=str(scene), sha256=sha(p))
    remaining = [token for token in config['starts'] if token not in completed]
    assert 0 < len(completed) < 280
    rest = RECORDS/'edge-remaining-scenes.txt'
    temp=rest.with_suffix('.tmp')
    temp.write_text('\n'.join(remaining) + '\n')
    temp.replace(rest)
    checkpoint = RECORDS / 'edge-resume-manifest.json'
    atomic(checkpoint, dict(status='PAUSED', config=config, completed=completed,
                            remaining=remaining, remaining_list=str(rest), source=str(run)))
    atomic(PAUSE, dict(target,status='PAUSED', frozen=stamp(), completed=len(completed), total=280,
                       remaining=len(remaining), manifest=str(checkpoint), result=str(pool_result),
                       termination=str(connection), remaining_list=str(rest)))
    print(len(completed), len(remaining), checkpoint)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('request', 'remote', 'finalize'))
    parser.add_argument('--connection', type=Path)
    args = parser.parse_args()
    if args.action == 'request':
        request()
    elif args.action == 'remote':
        remote()
    else:
        finalize(args.connection)
