#!/usr/bin/env python3
"""Admit the one authorized second DLC node using the public worker and queue."""
import argparse
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading

from datetime import datetime, timedelta, timezone


TASK = Path(__file__).resolve().parents[1]
WORKSPACE = TASK.parents[1]
POOL_ROOT = WORKSPACE / 'compute-pool'
POOL = POOL_ROOT / 'pools/main'
CLI = POOL_ROOT / 'bin/pool'
RECORDS = TASK / 'records/dlc-second-admission'
JOB = 'dlch36bkb1sl1c3u'
NODE = f'{JOB}-master-0'
GROUP = 'c4-vla1202'
REGION, CLOUD_WORKSPACE = 'cn-wulanchabu', '245760'
CPU_RAW, MEM_RAW, CPU_RESERVE, MEM_RESERVE = 176, 1758.0, 1, .25
CPU_REQUEST, MEM_REQUEST = 2, MEM_RAW - MEM_RESERVE
DEVICES, GPU_NAME = list(range(16)), 'PPU-ZW810E'
FRESH_SECONDS = 50
SOURCE_PATHS = [TASK / 'PLAN.md', Path('/mnt/data/navsim'),
    Path('/mnt/zhangt_workspace/ddp_drs_assets/drivesuprim/test_8192_kmeans.npy'),
    Path('/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/ReCogDrive-VLM-2B/model.safetensors')]
TERMINAL_CLOUD = {'Stopped', 'Succeeded', 'Failed', 'Deleted'}

sys.path.insert(0, str(POOL_ROOT))
sys.path.insert(0, str(WORKSPACE / 'dlc-job-monitor'))
from poollib.common import Pool, atomic, digest, read, retry, sha  # noqa: E402
from poollib.queue import unmet  # noqa: E402
from wait_for_jobs import QueryError, get_job, observation  # noqa: E402


class Hold(Exception):
    def __init__(self, reason, **evidence):
        self.reason, self.evidence = reason, evidence


def when(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError('expected a timezone-aware time')
    return parsed


def now():
    return datetime.now(timezone.utc)


def optional(path):
    try:
        return read(path)
    except FileNotFoundError:
        return None


def names(directory):
    return retry(lambda: set(os.listdir(directory)))


def is_fresh(record, clock):
    return bool(record) and -5 <= (clock - when(record['time'])).total_seconds() <= FRESH_SECONDS


def matching_worker(hello, live):
    return bool(hello and live) and all(hello[k] == live.get(k) for k in
        ('node', 'instance_id', 'session', 'identity')) and when(live['time']) >= when(hello['time'])


def bound_matches(binding, hello):
    return bool(binding and hello) and binding.get('status') == 'BOUND' and all(
        binding.get(k) == hello[k] for k in ('node', 'instance_id', 'shared_id', 'fingerprint'))


def valid_target(hello, live, boot, pool_id, clock):
    if not hello or not live or not boot:
        raise Hold('WAIT_WORKER_PREFLIGHT')
    if (hello.get('node') != NODE or hello.get('instance_id') != JOB or
        hello.get('shared_id') != pool_id or hello.get('test_mode') is not False or
        hello.get('labels', {}).get('mode') != 'production'):
        raise Hold('WAIT_TARGET_IDENTITY')
    identity = hello['identity']
    basis = {k: value for k, value in hello.items() if k not in ('identity', 'time', 'session', 'fingerprint')}
    basis.update(boot=identity['boot'], pid_namespace=identity['pid_namespace'])
    if (digest(basis) != hello['fingerprint'] or not re.fullmatch(r'[0-9a-f]{32}', hello['session']) or
        identity.get('pid', 0) <= 0 or not identity.get('boot') or not identity.get('pid_namespace')):
        raise Hold('WAIT_TARGET_FINGERPRINT')
    if (not matching_worker(hello, live) or not is_fresh(live, clock) or
        boot.get('node') != NODE or boot.get('identity') != identity or
        boot.get('status') != 'WORKER_RUNNING' or when(boot['time']) < when(hello['time'])):
        raise Hold('WAIT_FRESH_WORKER')
    cpu_ids = hello['cpu_ids']
    if (hello['devices'] != DEVICES or hello['gpu_names'] != [GPU_NAME] * 16 or
        hello['memory_gb'] != MEM_RAW or hello['cpu_count'] != CPU_RAW or
        len(cpu_ids) != CPU_RAW or len(set(cpu_ids)) != CPU_RAW or
        any(type(core) is not int or core < 0 for core in cpu_ids)):
        raise Hold('WAIT_TARGET_RESOURCES')
    if (live['status'] not in ('UNBOUND', 'READY_IDLE', 'COMPUTING') or live.get('unresolved')):
        raise Hold('WAIT_WORKER_STATE', worker_status=live['status'])


def candidate_capacity(hello, binding, clock, live):
    """Upper envelope: ignore instantaneous busy resources of other nodes."""
    if not binding:
        # Fresh arrivals could get bound while the project task is pending.
        if not is_fresh(live, clock) or not matching_worker(hello, live) or live['status'] == 'STOPPED':
            return False
        memory, cpus = hello['memory_gb'], len(hello['cpu_ids'])
    elif binding.get('status') == 'RETIRED':
        return False
    elif not hello:
        return True
    elif binding.get('status') != 'BOUND':
        return True
    elif not bound_matches(binding, hello):
        return candidate_capacity(hello, None, clock, live)
    else:
        if matching_worker(hello, live) and live['status'] == 'STOPPED' and not live.get('tasks'):
            return False
        reserves = binding['reserve_cpus'], binding['reserve_memory_gb']
        if type(reserves[0]) is not int or reserves[0] < 0 or not math.isfinite(reserves[1]) or reserves[1] < 0:
            return True
        cpus = len(hello['cpu_ids'][reserves[0]:])
        memory = hello['memory_gb'] - reserves[1]
    if not math.isfinite(memory) or not isinstance(hello['devices'], list):
        return True
    return (hello['labels'].get('mode') == 'production' and len(hello['devices']) >= 16 and
            cpus >= CPU_REQUEST and memory >= MEM_REQUEST)


def clean_binding(binding, hello):
    return (bound_matches(binding, hello) and binding.get('reserve_cpus') == CPU_RESERVE and
            binding.get('reserve_memory_gb') == MEM_RESERVE and binding.get('expires_at') is None and
            binding.get('manual_instance_id_binding') is True)


def cloud_probe():
    return observation(JOB, get_job(REGION, JOB, 10), CLOUD_WORKSPACE)


def queue_task(pool, fingerprint, attempt, local):
    script = pool.portable(TASK / 'src/admit_second_dlc.py')
    node_script = pool.portable(TASK / 'src/node.py')
    permit = pool.portable(local / 'PERMIT.json')
    return dict(id=f'c4-1202-admit-second-{fingerprint[:16]}-{attempt}', group=GROUP, priority=1,
        cwd=pool.portable(TASK), resources=dict(gpus=16, cpus=CPU_REQUEST, memory_gb=MEM_REQUEST),
        argv=['{python}', '-B', script, '--worker-fingerprint', fingerprint],
        environment={}, after=[], requires_status=[{'path': permit, 'status': f'ALLOW:{fingerprint}'}],
        labels={'mode': 'production'}, required_paths=[pool.portable(p) for p in SOURCE_PATHS],
        code_files={script: sha(TASK / 'src/admit_second_dlc.py'), node_script: sha(TASK / 'src/node.py')},
        exclusive=True, allow_idle_fill=False, stall_seconds=None, timeout_seconds=None)


def allocation_matches(allocation, hello, task_id):
    return (allocation is not None and allocation.get('task') == task_id and
        allocation.get('memory_gb') == MEM_REQUEST and allocation.get('exclusive') is True and
        allocation.get('devices') == DEVICES and len(allocation.get('cpu_ids', [])) == CPU_REQUEST and
        len(set(allocation['cpu_ids'])) == CPU_REQUEST and
        set(allocation['cpu_ids']).issubset(hello['cpu_ids'][CPU_RESERVE:]))


class Admission:
    def __init__(self, pool, local=RECORDS, command=None, project_receipt=None):
        self.pool, self.local = pool, local
        self.command = command or self.public_command
        self.folder = pool.path / 'nodes' / NODE
        self.binding_file = pool.path / 'bindings' / f'{NODE}.json'
        self.binding_receipt = local / 'BINDING.json'
        self.project_receipt = project_receipt or TASK / 'records' / f'admitted-{JOB}.json'

    @staticmethod
    def public_command(*args):
        result = subprocess.run([str(CLI), *args], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25, check=False)
        return result.returncode

    def target(self, clock):
        if self.pool.config.get('test_mode') is not False or self.pool.workspace != WORKSPACE:
            raise Hold('WAIT_SHARED_POOL_IDENTITY')
        if read(self.pool.path / 'CONTROL.json').get('status') != 'RUNNING':
            raise Hold('WAIT_POOL_STATE')
        local = optional(self.folder / 'CONTROL.json')
        if local and local.get('drain'):
            raise Hold('WAIT_TARGET_DRAINED')
        hello, live, boot = (optional(self.folder / f'{name}.json') for name in ('HELLO', 'LIVE', 'BOOT'))
        valid_target(hello, live, boot, self.pool.shared_id, clock)
        return hello, live, optional(self.binding_file)

    def uniqueness(self, clock):
        bindings = {Path(p).stem for p in names(self.pool.path / 'bindings') if p.endswith('.json')}
        hostnames = names(self.pool.path / 'nodes') | bindings
        competing = 0
        for host in sorted(hostnames - {NODE}):
            folder = self.pool.path / 'nodes' / host
            binding = optional(self.pool.path / 'bindings' / f'{host}.json')
            if binding and binding.get('status') == 'RETIRED':
                continue
            control = optional(folder / 'CONTROL.json')
            if control and control.get('drain') is True:
                continue
            hello, live = optional(folder / 'HELLO.json'), optional(folder / 'LIVE.json')
            competing += candidate_capacity(hello, binding, clock, live)
        if competing:
            raise Hold('WAIT_NONUNIQUE_CAPACITY', other_possible_nodes=competing)
        return len(hostnames - {NODE})

    def check_claims(self, live, own_id):
        for t in live['tasks']:
            if t.get('id') != own_id:
                raise Hold('WAIT_NODE_OTHER_ALLOCATION')
        claims = self.pool.path / 'claims'
        results = names(self.pool.path / 'results')
        for claim in names(claims):
            if claim == own_id or f'{claim}.json' in results:
                continue
            owner = optional(claims / claim / 'OWNER.json')
            if owner is None:
                raise Hold('WAIT_CLAIM_PUBLICATION')
            if owner.get('node') == NODE or owner.get('instance_id') == JOB:
                raise Hold('WAIT_NODE_OTHER_CLAIM')

    def known_rebind(self, binding):
        prior = optional(self.binding_receipt)
        return bool(prior and binding == prior.get('binding') and binding.get('status') == 'BOUND' and
            binding.get('node') == NODE and binding.get('instance_id') == JOB and
            binding.get('shared_id') == self.pool.shared_id)

    def set_permit(self, status):
        path = self.local / 'PERMIT.json'
        previous = optional(path)
        if status == 'CLOSED' and (not previous or previous.get('status') == status):
            return
        clock = now()
        atomic(path, dict(status=status, job_id=JOB, updated_at=clock.isoformat(),
            expires_at=(clock + timedelta(seconds=FRESH_SECONDS)).isoformat()))

    def ensure_bound(self, hello, binding):
        if clean_binding(binding, hello):
            return False
        if binding is not None and not self.known_rebind(binding):
            raise Hold('WAIT_BINDING_OWNERSHIP')
        if optional(self.binding_file) != binding:
            raise Hold('WAIT_BINDING_CHANGED')
        self.command('bind', '--job-id', JOB, '--node', NODE, '--reserve-cpus', '1', '--reserve-mem-gb', '.25')
        updated = optional(self.binding_file)
        if not clean_binding(updated, hello):
            raise Hold('WAIT_BIND_READBACK')
        atomic(self.binding_receipt, dict(job_id=JOB, binding=updated, time=now().isoformat()))
        return True

    def claim_state(self, spec, hello):
        ident = spec['id']
        task = optional(self.pool.path / 'tasks' / f'{ident}.json')
        claim_dir = self.pool.path / 'claims' / ident
        owner = optional(claim_dir / 'OWNER.json')
        result = optional(self.pool.path / 'results' / f'{ident}.json')
        invalid = optional(self.pool.path / 'invalid' / f'{ident}.json')
        if not task:
            if owner or result or invalid or retry(lambda: claim_dir.exists()):
                raise Hold('WAIT_TASK_PUBLICATION')
            return 'ABSENT', None
        if any(task.get(key) != value for key, value in spec.items()):
            raise Hold('WAIT_TASK_ID_COLLISION')
        if invalid:
            raise Hold('WAIT_TASK_INVALID')
        if owner:
            if (owner.get('node') != NODE or owner.get('instance_id') != JOB or
                owner.get('shared_id') != self.pool.shared_id or owner.get('task_digest') != digest(task) or
                not allocation_matches(owner.get('allocation'), hello, ident)):
                raise Hold('WAIT_CLAIM_OWNERSHIP')
        if result:
            if not owner or result.get('node') != NODE or result.get('task') != ident:
                raise Hold('WAIT_RESULT_OWNERSHIP')
            if result['status'] == 'COMPLETE' and (
                result.get('returncode') != 0 or result.get('task_digest') != digest(task) or
                result.get('allocation') != owner['allocation']):
                raise Hold('WAIT_RESULT_ALLOCATION')
            return result['status'], owner
        if owner or retry(lambda: claim_dir.exists()):
            return 'CLAIMED', owner
        return 'PENDING', None

    def admitted(self, spec, hello, owner):
        project_receipt = optional(self.project_receipt)
        if not project_receipt:
            raise Hold('WAIT_PROJECT_ADMISSION_RECEIPT')
        started = optional(self.pool.path / 'claims' / spec['id'] / 'STARTED.json')
        identity = started.get('node_identity', {}) if started else {}
        if (not started or started.get('owner') != owner or
            any(identity.get(k) != hello['identity'][k] for k in ('boot', 'pid_namespace')) or
            project_receipt.get('job') != JOB or project_receipt.get('host') != NODE or
            project_receipt.get('devices') != [GPU_NAME] * 16 or
            project_receipt.get('sources') != [str(p) for p in SOURCE_PATHS] or
            when(project_receipt['utc']) < when(owner['time'])):
            raise Hold('WAIT_PROJECT_ADMISSION_IDENTITY')
        return dict(admitted_at=project_receipt['utc'], host=NODE, devices=16)

    def submit(self, spec):
        args = ['submit', '--id', spec['id'], '--group', GROUP, '--priority', '1',
            '--gpus', '16', '--cpus', str(CPU_REQUEST), '--mem-gb', str(MEM_REQUEST),
            '--exclusive', '--no-fill', '--cwd', spec['cwd'], '--label', 'mode=production']
        for path in spec['required_paths']:
            args.extend(['--require-path', path])
        condition = spec['requires_status'][0]
        args.extend(['--require-status', f"{condition['path']}={condition['status']}"])
        for path in spec['code_files']:
            args.extend(['--code', path])
        self.command(*args, '--', *spec['argv'])

    def step(self, cloud_status, clock, apply):
        if cloud_status != 'Running':
            return 'CLOUD_TERMINAL' if cloud_status in TERMINAL_CLOUD else 'WAIT_CLOUD_RUNNING', {}
        hello, live, binding = self.target(clock)
        fingerprint = hello['fingerprint']
        if binding is not None and not clean_binding(binding, hello) and not self.known_rebind(binding):
            raise Hold('WAIT_BINDING_OWNERSHIP')
        evidence = dict(worker_session=hello['session'], fingerprint=fingerprint,
            expected_node=NODE, cpu_count=CPU_RAW, raw_memory_gib=MEM_RAW,
            allocatable_memory_gib=MEM_REQUEST, ppu_count=16)
        spec = queue_task(self.pool, fingerprint, 1, self.local)
        claim_status, owner = self.claim_state(spec, hello)
        if claim_status == 'FAILED':
            spec = queue_task(self.pool, fingerprint, 2, self.local)
            claim_status, owner = self.claim_state(spec, hello)
        evidence.update(task_id=spec['id'], queue_status=claim_status)
        if claim_status == 'COMPLETE':
            if not clean_binding(binding, hello):
                raise Hold('WAIT_COMPLETED_TASK_CURRENT_BINDING')
            return 'ADMITTED', evidence | self.admitted(spec, hello, owner)
        if claim_status not in ('ABSENT', 'PENDING', 'CLAIMED'):
            raise Hold('WAIT_TASK_TERMINAL', **evidence)
        if claim_status == 'CLAIMED':
            if not clean_binding(binding, hello):
                raise Hold('WAIT_CLAIMED_TASK_CURRENT_BINDING')
            return 'WAIT_ADMISSION_RESULT', evidence
        self.check_claims(live, spec['id'])
        evidence['other_workers_inspected'] = self.uniqueness(clock)
        if unmet(self.pool, spec | {'requires_status': []}, hello | {
            'cpu_count': CPU_RAW - CPU_RESERVE, 'memory_gb': MEM_REQUEST}):
            raise Hold('WAIT_REQUIRED_PATHS')
        if not apply:
            return 'READY_TO_ADMIT', evidence
        if not clean_binding(binding, hello):
            self.set_permit('CLOSED')
        self.ensure_bound(hello, binding)
        checked, live, binding = self.target(now())
        if checked['session'] != hello['session'] or not clean_binding(binding, checked):
            raise Hold('WAIT_TARGET_CHANGED')
        self.check_claims(live, spec['id'])
        self.uniqueness(now())
        if claim_status == 'ABSENT':
            self.submit(spec)
        state, _ = self.claim_state(spec, checked)
        if state == 'CLAIMED':
            return 'WAIT_ADMISSION_RESULT', evidence
        if state != 'PENDING':
            raise Hold('WAIT_ADMIT_SUBMIT_READBACK', queue_status=state)
        latest, live, binding = self.target(now())
        if latest['session'] != checked['session'] or not clean_binding(binding, latest):
            raise Hold('WAIT_TARGET_CHANGED')
        self.check_claims(live, spec['id'])
        self.set_permit(f'ALLOW:{fingerprint}')
        return 'WAIT_ADMISSION_CLAIM', evidence


def worker_exec(expected):
    # Even if a later external pool binding changes the eligible set, the task
    # cannot run the admission payload on an unintended host or boot.
    if socket.gethostname() != NODE or os.getenv('COMPUTE_POOL_NODE') != NODE:
        raise SystemExit('admission assignment is not the authorized host')
    permit = read(RECORDS / 'PERMIT.json')
    if (permit.get('status') != f'ALLOW:{expected}' or permit.get('job_id') != JOB or
        when(permit['expires_at']) <= now()):
        raise SystemExit('admission permit expired or closed')
    pool = Pool(POOL)
    hello = read(pool.path / 'nodes' / NODE / 'HELLO.json')
    binding = read(pool.path / 'bindings' / f'{NODE}.json')
    if (hello['fingerprint'] != expected or not clean_binding(binding, hello) or
        hello['identity']['boot'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip() or
        hello['identity']['pid_namespace'] != os.readlink('/proc/self/ns/pid')):
        raise SystemExit('admission worker identity changed')
    os.execv(sys.executable, [sys.executable, '-B', str(TASK / 'src/node.py'), 'admit', JOB])


def tick(admission, probe, apply):
    evidence = {'job_id': JOB, 'node': NODE, 'cloud_status': None, 'mode': 'apply' if apply else 'observe'}
    try:
        cloud = probe()
        evidence['cloud_status'] = cloud['status']
        evidence['cloud_checked_at_utc'] = cloud['checked_at_utc']
        phase, details = admission.step(cloud['status'], now(), apply)
    except Hold as error:
        phase, details = error.reason, error.evidence
    except QueryError as error:
        phase, details = 'WAIT_CLOUD_QUERY', {'error': error.code}
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
        phase, details = 'WAIT_IO_OR_STATE', {'error_type': type(error).__name__}
        if isinstance(error, OSError) and error.errno in (errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT):
            details['errno'] = error.errno
    if apply and phase not in ('WAIT_ADMISSION_CLAIM', 'WAIT_ADMISSION_RESULT'):
        admission.set_permit('CLOSED')
    return evidence | details | {'phase': phase, 'checked_at_utc': now().isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--once', action='store_true', help='Read-only snapshot')
    mode.add_argument('--watch', action='store_true')
    mode.add_argument('--worker-fingerprint', help=argparse.SUPPRESS)
    parser.add_argument('--observe', action='store_true', help='Read only, including when the job is Running')
    parser.add_argument('--poll-seconds', type=float, default=15)
    args = parser.parse_args()
    if args.worker_fingerprint:
        return worker_exec(args.worker_fingerprint)
    if not math.isfinite(args.poll_seconds) or args.poll_seconds < 5:
        parser.error('--poll-seconds must be at least 5 seconds')
    RECORDS.mkdir(parents=True, exist_ok=True)
    apply = args.watch and not args.observe
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())

    def run():
        last = None
        admission = None
        try:
            while not stop.is_set():
                try:
                    admission = admission or Admission(Pool(POOL))
                    state = tick(admission, cloud_probe, apply)
                    atomic(RECORDS / ('STATE.json' if apply else 'OBSERVED.json'), state)
                except OSError as error:
                    if error.errno not in (errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT):
                        raise
                    state = dict(job_id=JOB, node=NODE, phase='WAIT_IO_OR_STATE',
                        errno=error.errno, checked_at_utc=now().isoformat())
                signature = {k: v for k, v in state.items() if 'checked_at_utc' not in k}
                if signature != last:
                    print(json.dumps(state), flush=True)
                last = signature
                if args.once or state['phase'] in ('ADMITTED', 'CLOUD_TERMINAL'):
                    return 0
                stop.wait(args.poll_seconds)
        finally:
            if apply and admission and (not last or last['phase'] != 'WAIT_ADMISSION_RESULT'):
                admission.set_permit('CLOSED')
        return 0

    if not apply:
        return run()
    with (RECORDS / 'watcher.lock').open('a') as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({'job_id': JOB, 'phase': 'WATCHER_ALREADY_RUNNING'}), flush=True)
            return 0
        return run()


if __name__ == '__main__':
    raise SystemExit(main())
