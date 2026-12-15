"""Supervise the DSW-only Super annotation worker and publish durable progress."""
import argparse
import errno
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time

from train_autolabel import ROOT, TASK, read, utc_now, write

SCRIPT = TASK / 'code/train_autolabel.py'
POLL_SECONDS = 20
STALL_SECONDS = 30 * 60
MAX_NO_PROGRESS_RESTARTS = 3
TERMINAL = {'COMPLETE', 'COMPLETE_WITH_FAILURES', 'FAILED', 'STOPPED'}


def read_telemetry(path):
    last_error = None
    for delay in (0, 0.15, 0.4, 0.9, 1.5):
        if delay:
            time.sleep(delay)
        try:
            return read(path)
        except OSError as error:
            if error.errno not in (errno.ESTALE, errno.ENOENT):
                raise
            last_error = error
    raise last_error


def progress():
    path = ROOT / 'progress.json'
    try:
        return read_telemetry(path) if path.is_file() else {}
    except FileNotFoundError:
        return {}


def log_event(name, **payload):
    row = {'at': utc_now(), 'event': name, **payload}
    with (ROOT / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(row, ensure_ascii=False), flush=True)


def card_ready():
    try:
        out = subprocess.run(['ppu-smi'], check=True, capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError) as error:
        return False, f'ppu-smi failed: {error}'
    slots = re.findall(r'(\d+)MiB\s*/\s*(\d+)MiB', out)
    if len(slots) != 1:
        return False, f'Expected one recognized DSW card, saw {len(slots)}'
    used, capacity = map(int, slots[0])
    return used <= 32, f'{used}/{capacity} MiB in use'


def publish(state, worker_process=None, **specific):
    status = progress()
    if not status:
        scope = read(ROOT / 'scope.json')
        status = {
            'total': scope['total'], 'ready': scope['ready'], 'labeled': scope['reused'],
            'reused': scope['reused'], 'new_attempted': 0, 'new_required': scope['new_pending'],
            'new_remaining': scope['new_pending'], 'missing_input': scope['missing_input'], 'failed': 0,
        }
    write(ROOT / 'LIVE.json', status | {
        'worker_status': status.get('status', 'WAITING'), 'status': state, 'heartbeat_utc': utc_now(),
        'heartbeat_epoch': time.time(), 'supervisor_pid': os.getpid(),
        'worker_pid': worker_process.pid if worker_process is not None else None,
        **specific,
    })


def stop_child(proc, grace_seconds):
    proc.terminate()
    try:
        return proc.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.wait()


def finalize():
    with (ROOT / 'worker.log').open('a') as log:
        result = subprocess.run([sys.executable, '-B', str(SCRIPT), 'verify'], stdout=log,
                                stderr=subprocess.STDOUT)
        if result.returncode:
            publish('FAILED', reason='archive verification failed')
            log_event('acceptance_failed', returncode=result.returncode)
            return 1
    result = read(ROOT / 'ACCEPTED.json')
    state = 'COMPLETE' if result['status'] == 'PASS' else 'COMPLETE_WITH_FAILURES'
    with (ROOT / 'worker.log').open('a') as log:
        report = subprocess.run([sys.executable, '-B', str(TASK / 'code/report.py')], stdout=log,
                                stderr=subprocess.STDOUT)
    publish(state, accepted=result)
    if report.returncode:
        publish(state, accepted=result, report_error='report renderer exited with error')
        log_event('report_render_failed', returncode=report.returncode)
    log_event('finished', status=state, labeled=result['labeled'], failed=result['failed'],
              missing_input=result['missing_input'])
    return int(state != 'COMPLETE' or report.returncode != 0)


def supervise():
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    if not (ROOT / 'scope.json').is_file():
        raise RuntimeError('Freeze the training manifest before launching the monitor')
    with (ROOT / 'supervisor.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('The task already has a supervisor') from error
        log_event('supervisor_started', pid=os.getpid())
        attempts = 0
        blocked = None
        while not stopping:
            snapshot = progress()
            if snapshot.get('status') == 'ALL_ATTEMPTED':
                publish('VERIFYING')
                return finalize()
            ready, message = card_ready()
            if not ready:
                publish('WAITING_FOR_CARD', device=message)
                if blocked != message:
                    log_event('waiting_for_card', device=message)
                    blocked = message
                time.sleep(POLL_SECONDS)
                continue
            blocked = None
            started = time.monotonic()
            before = snapshot.get('new_attempted', 0)
            last_signature = (snapshot.get('new_attempted'), snapshot.get('status'))
            with (ROOT / 'worker.log').open('a') as log:
                worker = subprocess.Popen(
                    [sys.executable, '-B', str(SCRIPT), 'worker'],
                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                )
                log_event('worker_started', pid=worker.pid, already_attempted=before)
                last_change = started
                while worker.poll() is None and not stopping:
                    snapshot = progress()
                    signature = (snapshot.get('new_attempted'), snapshot.get('status'))
                    now = time.monotonic()
                    if last_signature != signature:
                        last_signature = signature
                        last_change = now
                    if now - last_change > STALL_SECONDS:
                        log_event('worker_stalled', pid=worker.pid, seconds_without_progress=int(now - last_change))
                        stop_child(worker, 40)
                        break
                    publish('RUNNING', worker, restarts_without_progress=attempts)
                    try:
                        worker.wait(timeout=POLL_SECONDS)
                    except subprocess.TimeoutExpired:
                        pass
                if worker.poll() is None:
                    stop_child(worker, 120)
            snapshot = progress()
            log_event('worker_exited', pid=worker.pid, returncode=worker.returncode,
                      attempted=snapshot.get('new_attempted', 0))
            if stopping:
                break
            if snapshot.get('status') == 'ALL_ATTEMPTED':
                publish('VERIFYING')
                return finalize()
            attempts = 0 if snapshot.get('new_attempted', 0) > before else attempts + 1
            if attempts >= MAX_NO_PROGRESS_RESTARTS:
                publish('FAILED', reason='several worker attempts failed without committing a sample',
                        restarts_without_progress=attempts)
                log_event('supervisor_stopped_after_worker_failures', restarts_without_progress=attempts)
                return 1
            publish('RESTARTING', restarts_without_progress=attempts, previous_exit=worker.returncode)
            time.sleep(POLL_SECONDS)
        publish('STOPPED')
        log_event('supervisor_stopped_by_signal')
    return 0


def show(watch):
    path = ROOT / 'LIVE.json'
    telemetry = None
    while True:
        try:
            live = read_telemetry(path)
        except FileNotFoundError:
            if not watch:
                print('The DSW supervisor has not yet created a heartbeat.', flush=True)
                return 1
        except OSError as error:
            print(json.dumps({'status': 'STATUS_READ_FAILED', 'errno': error.errno,
                              'path': str(path), 'message': str(error)}, ensure_ascii=False), flush=True)
            return 1
        else:
            if not watch:
                print(json.dumps(live, ensure_ascii=False, indent=2), flush=True)
                return 0
            if live['status'] in TERMINAL:
                print(json.dumps(live, ensure_ascii=False, indent=2), flush=True)
                return int(live['status'] != 'COMPLETE' or bool(live.get('report_error')))
            if time.time() - live['heartbeat_epoch'] > 3 * POLL_SECONDS:
                print(json.dumps({'status': 'STALE_HEARTBEAT', 'live': live}, ensure_ascii=False), flush=True)
                return 1
            signature = (live['status'], live.get('failed', 0))
            if signature != telemetry and (live['status'] != 'RUNNING' or live.get('failed', 0)):
                print(json.dumps(live, ensure_ascii=False), flush=True)
            telemetry = signature
        time.sleep(POLL_SECONDS)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('supervise', 'status', 'watch'))
    mode = cli.parse_args().mode
    raise SystemExit(supervise() if mode == 'supervise' else show(mode == 'watch'))
