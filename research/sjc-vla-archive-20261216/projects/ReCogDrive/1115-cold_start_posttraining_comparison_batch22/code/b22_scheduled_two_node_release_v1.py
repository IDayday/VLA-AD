"""User-authorized one-shot release; never touches the two retained nodes."""
from pathlib import Path
import argparse
import concurrent.futures
import datetime as dt
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'resources/node_release_20261117_v1'
POOL = Path('/mnt/workspace/compute-pool/pools/main')
CLI = Path('/mnt/workspace/compute-pool/bin/pool')
EXPECTED = {
    'dlc1h9na4r4joe5k': 'VLA_zhangtian_16gpu_node4_clone',
    'dlc15m4c2309jj0m': 'WM_yehongrui_16gpu_node5_clone',
}
RETAIN = {'dlc1ehrcazodele4', 'dlc1840oi3immu3h'}
sys.path.insert(0, str(ROOT.parent / '1016-rl_representation_analysis/code'))
from cloud_api import request


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(p):
    for n in range(8):
        try:
            return json.loads(Path(p).read_text())
        except OSError as e:
            if e.errno not in (2, 116) or n == 7:
                raise
            time.sleep(.25 * (n + 1))


def save(p, d):
    p = Path(p)
    for n in range(8):
        try:
            tmp = p.with_name(p.name + '.' + str(os.getpid()) + '.tmp')
            with tmp.open('w') as f:
                json.dump(d, f, ensure_ascii=False, indent=2)
                f.write('\n')
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(p)
            return
        except OSError as e:
            if e.errno not in (2, 116) or n == 7:
                raise
            time.sleep(.25 * (n + 1))


def cloud(job):
    d = request('pai-dlc', '2020-12-03', 'GetJob', 'GET', '/api/v1/jobs/' + job)
    assert d['JobId'] == job
    return {k: d.get(k) for k in ('JobId', 'DisplayName', 'Status', 'WorkspaceId')}


def pending(node):
    tasks = []
    for p in (POOL / 'claims').iterdir():
        if (POOL / 'results' / (p.name + '.json')).exists():
            continue
        owner = p / 'OWNER.json'
        if owner.exists() and read(owner).get('node') == node:
            tasks.append(p.name)
    return tasks


def validate(auth):
    assert auth['identity_confirmed_by_user'] is True
    assert set(auth['release_jobs']) == set(EXPECTED)
    assert set(auth['retain_jobs']) == RETAIN
    assert not set(auth['release_jobs']) & RETAIN
    due = dt.datetime.fromisoformat(auth['due_utc'])
    assert due.tzinfo is not None
    assert str(auth['workspace_id']) == os.environ['PAI_WORKSPACE_ID']
    return due.timestamp()


def inspect(auth):
    rows = []
    jobs = auth['release_jobs'] + auth['retain_jobs']
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        clouds = dict(zip(jobs, ex.map(cloud, jobs)))
    for job in jobs:
        node = job + '-master-0'
        b = read(POOL / 'bindings' / (node + '.json'))
        live = read(POOL / 'nodes' / node / 'LIVE.json')
        c = clouds[job]
        assert str(c['WorkspaceId']) == str(auth['workspace_id'])
        assert b['instance_id'] == job and b['node'] == node
        if job in EXPECTED:
            assert c['DisplayName'] == EXPECTED[job]
        rows.append(dict(job=job, node=node, cloud=c, binding=b,
                         heartbeat_time=live['time'], status=live['status'],
                         tasks=live.get('tasks', []), unfinished_claims=pending(node),
                         idle_fill=live.get('idle_fill'),
                         lifetime_utilization=live.get('lifetime_utilization')))
    return rows


def cli(*args):
    r = subprocess.run([str(CLI), *args], text=True, capture_output=True, timeout=90)
    if r.returncode:
        raise RuntimeError('pool node operation failed: ' + r.stderr[-1200:])
    return json.loads(r.stdout)


def release(job, auth, frozen):
    assert job in EXPECTED and job not in RETAIN
    assert time.time() >= validate(auth), 'No release before authorized deadline'
    node = job + '-master-0'
    out = STATE / (job + '_RELEASE.json')
    c = cloud(job)
    assert c['DisplayName'] == EXPECTED[job]
    assert str(c['WorkspaceId']) == str(auth['workspace_id'])
    receipt = dict(job=job, node=node, started=now(), prior_cloud=c)
    if c['Status'] == 'Running':
        b = read(POOL / 'bindings' / (node + '.json'))
        assert b['fingerprint'] == frozen['binding']['fingerprint']
        assert b['shared_id'] == frozen['binding']['shared_id']
        assert b['instance_id'] == job
        receipt['drain'] = cli('node', 'drain', node)
        receipt['status'] = 'DRAINING_AT_AUTHORIZED_DEADLINE'
        save(out, receipt)
        end = time.time() + 600
        while True:
            live = read(POOL / 'nodes' / node / 'LIVE.json')
            fresh = time.time() - dt.datetime.fromisoformat(live['time']).timestamp() < 120
            if fresh and not live.get('tasks') and not pending(node):
                break
            if time.time() > end:
                raise RuntimeError('Refusing StopJob without fresh task-free heartbeat: ' + job)
            time.sleep(10)
        receipt['final_task_free_heartbeat'] = live
        receipt['stop_request_time'] = now()
        save(out, receipt)
        response = request('pai-dlc', '2020-12-03', 'StopJob', 'POST',
                           '/api/v1/jobs/' + job + '/stop', payload={})
        receipt['stop_response'] = {k: response[k] for k in ('JobId', 'RequestId') if k in response}
        receipt['status'] = 'STOP_REQUEST_ACCEPTED_WAITING_FOR_CLOUD_TERMINAL'
        save(out, receipt)
    elif c['Status'] not in ('Stopped', 'Succeeded', 'Failed', 'Stopping'):
        raise RuntimeError('Unexpected cloud state; no stop issued: ' + job + ':' + c['Status'])
    end = time.time() + 900
    while True:
        c = cloud(job)
        if c['Status'] in ('Stopped', 'Succeeded', 'Failed'):
            break
        if time.time() > end:
            raise RuntimeError('Cloud terminal confirmation timed out: ' + job)
        time.sleep(15)
    receipt['final_cloud'] = c
    assert not pending(node)
    receipt['retired_binding'] = cli('node', 'retire', node, '--confirm-stopped')
    receipt['status'] = 'RELEASED_CLOUD_TERMINAL_AND_POOL_RETIRED'
    receipt['completed'] = now()
    save(out, receipt)
    print(json.dumps(dict(event=receipt['status'], job=job, time=now())), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    a = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    auth = read(STATE / 'AUTHORIZATION.json')
    due = validate(auth)
    if a.check:
        rows = inspect(auth)
        save(STATE / 'PREFLIGHT.json', dict(time=now(), rows=rows, no_mutations=True))
        print(json.dumps(dict(status='READ_ONLY_PREFLIGHT_PASS', due_utc=auth['due_utc'],
                             rows=[dict(job=r['job'], cloud=r['cloud']['Status'], tasks=r['tasks'],
                                        unfinished=r['unfinished_claims']) for r in rows])), flush=True)
        return
    lock = (STATE / 'LOCK').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (STATE / 'COMPLETE.json').exists():
        print('RELEASE_ALREADY_COMPLETE', flush=True)
        return
    frozen = {r['job']: r for r in read(STATE / 'PREFLIGHT.json')['rows']}
    auth_sha = hashlib.sha256((STATE / 'AUTHORIZATION.json').read_bytes()).hexdigest()
    print(json.dumps(dict(event='RELEASE_TIMER_ARMED', due_utc=auth['due_utc'],
                         release=auth['release_jobs'], retained=auth['retain_jobs'])), flush=True)
    while time.time() < due:
        if (STATE / 'CANCEL').exists():
            save(STATE / 'CANCELLED.json', dict(time=now(), status='CANCELLED_NO_RELEASE'))
            print('RELEASE_CANCELLED', flush=True)
            return
        assert hashlib.sha256((STATE / 'AUTHORIZATION.json').read_bytes()).hexdigest() == auth_sha
        save(STATE / 'LIVE.json', dict(status='WAITING_AUTHORIZED_RELEASE_TIME', pid=os.getpid(),
             time=now(), due_utc=auth['due_utc'], release_jobs=auth['release_jobs'],
             retain_jobs=auth['retain_jobs'], remaining_seconds=max(0, due-time.time())))
        time.sleep(min(30, max(0, due-time.time())))
    if (STATE / 'CANCEL').exists():
        print('RELEASE_CANCELLED_AT_DEADLINE', flush=True)
        return
    assert hashlib.sha256((STATE / 'AUTHORIZATION.json').read_bytes()).hexdigest() == auth_sha
    receipts, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futures = {ex.submit(release, j, auth, frozen[j]): j for j in auth['release_jobs']}
        for future in concurrent.futures.as_completed(futures):
            try:
                receipts.append(future.result())
            except Exception as e:
                errors.append(dict(job=futures[future], error=repr(e)))
    kept = [cloud(j) for j in auth['retain_jobs']]
    result = dict(status='PASS_TWO_RELEASED_TWO_RETAINED' if not errors else 'RELEASE_NEEDS_REVIEW',
                  time=now(), released=receipts, retained=kept, errors=errors,
                  retained_nodes_never_drained_stopped_or_retired=True,
                  authorization=auth, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(STATE / ('COMPLETE.json' if not errors else 'ATTENTION.json'), result)
    save(STATE / 'LIVE.json', dict(time=now(), status=result['status'], pid=os.getpid()))
    print(json.dumps(dict(event=result['status'], retained=kept, errors=errors)), flush=True)
    if errors:
        raise SystemExit(2)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        save(STATE / 'ATTENTION.json', dict(time=now(), error=repr(e), status='TIMER_NEEDS_REVIEW'))
        raise
