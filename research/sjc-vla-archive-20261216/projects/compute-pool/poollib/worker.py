"""One resident per node, owning all local CPU/GPU allocations."""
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
import time
import uuid
from .common import Pool, age, atomic, digest, effective_resources, identifier, process_identity, read, stamp
from .queue import RESERVED_ENV, allocation, candidates, claim, verify_code
from .idle_fill import FillManager
from .lifetime import node_lifetime

GPU_PROBE = '''import json,torch
n=torch.cuda.device_count()
print(json.dumps({"count":n,"names":[torch.cuda.get_device_name(i) for i in range(n)]}))
'''


def probe_gpus(python, timeout=60.):
    result = subprocess.run([python, '-B', '-c', GPU_PROBE], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if result.returncode:
        raise ValueError('GPU discovery failed in selected Python: ' + result.stderr[-1500:])
    lines = result.stdout.strip().splitlines()
    if not lines:
        raise ValueError('GPU discovery returned empty output')
    probe = json.loads(lines[-1])
    if (not isinstance(probe, dict) or type(probe.get('count')) is not int or
        probe['count'] < 0 or not isinstance(probe.get('names'), list) or
        len(probe['names']) != probe['count'] or
        not all(isinstance(n, str) for n in probe['names'])):
        raise ValueError('Malformed GPU discovery result')
    return probe


def detect_instance(hostname):
    values = [os.environ[k] for k in ('DLC_JOB_ID', 'PAI_JOB_ID') if os.environ.get(k)]
    match = re.match(r'^(dlc[a-z0-9]+)-', hostname)
    if match:
        values.append(match.group(1))
    if not values or len(set(values)) != 1 or not re.fullmatch(r'dlc[a-z0-9]+', values[0]):
        raise ValueError('Cannot establish DLC identity from hostname/environment; do not bind an assumed ID')
    return values[0]


def discover(pool, a):
    limits = effective_resources()
    if a.simulate:
        if not pool.config['test_mode']:
            raise ValueError('Simulation is permitted only in an explicitly initialized TEST pool')
        node = identifier(a.simulate)
        instance = 'test-' + node
        count = a.virtual_gpus
        if count not in (0, 8, 16):
            raise ValueError('Virtual GPU count must be 0, 8 or 16')
        devices = ['virtual-' + str(i) for i in range(count)]
        names = ['SIMULATED'] * count
    else:
        if pool.config['test_mode']:
            raise ValueError('TEST pool requires --simulate and cannot attach real DLC nodes')
        node = identifier(socket.gethostname())
        instance = detect_instance(node)
        if a.cpu_only:
            devices, names = [], []
        else:
            probe = probe_gpus(a.python, getattr(a, 'probe_timeout_seconds', 60.))
            devices = list(range(probe['count'])); names = probe['names']
            if len(devices) not in (8, 16):
                raise ValueError('GPU workers currently require 8 or 16 visible devices; CPU-only mode remains available')
    cores = limits['cpu_ids']
    count = min(a.capacity_cpus if a.capacity_cpus is not None else len(cores), len(cores))
    requested_memory = a.capacity_memory_gb if a.capacity_memory_gb is not None else limits['memory_gb']
    memory = min(requested_memory, limits['memory_gb'])
    if count < 1 or not math.isfinite(requested_memory) or memory <= 0:
        raise ValueError('Node capacity is empty')
    groups = []
    if a.gpu_groups:
        raw = json.loads(a.gpu_groups)
        # CLI group entries are LOCAL indices in the inherited device mask.
        if not isinstance(raw, list) or not raw or any(not isinstance(g, list) for g in raw):
            raise ValueError('GPU groups must be a nonempty list of lists')
        if any(type(i) is not int or i < 0 or i >= len(devices) for group in raw for i in group):
            raise ValueError('GPU groups must contain integer local indices')
        groups = [[devices[i] for i in group] for group in raw]
        if any(len(g) != 8 for g in groups) or sum(map(len, groups)) != len(devices) or len({v for g in groups for v in g}) != len(devices) or set(v for g in groups for v in g) != set(devices):
            raise ValueError('8-GPU groups must partition all visible devices exactly once')
    elif a.simulate and devices:
        groups = [devices[i:i+8] for i in range(0, len(devices), 8)]
    labels = dict(x.split('=', 1) for x in a.label)
    labels['mode'] = 'test' if a.simulate else 'production'
    identity = process_identity(os.getpid())
    result = {'node': node, 'instance_id': instance, 'shared_id': pool.shared_id,
              'cpu_ids': cores[:count], 'cpu_count': count, 'memory_gb': memory,
              'devices': devices, 'gpu_names': names, 'gpu_groups': groups,
              'labels': labels, 'python': a.python, 'identity': identity,
              'inherited_device_mask': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'test_mode': bool(a.simulate)}
    # PID changes do not invalidate a binding; host reboot/container change,
    # capacity, device grouping, Python or labels do invalidate it.
    fingerprint = {k: v for k, v in result.items() if k != 'identity'}
    fingerprint['boot'] = identity['boot']; fingerprint['pid_namespace'] = identity['pid_namespace']
    result['fingerprint'] = digest(fingerprint)
    result.update(time=stamp(), session=uuid.uuid4().hex)
    return result


def bind(pool, instance, node=None, reserve_cpus=1, reserve_memory_gb=1., expires_at=None):
    if reserve_cpus < 0 or reserve_memory_gb < 0:
        raise ValueError('System reserves cannot be negative')
    if pool.config['test_mode']:
        if not instance.startswith('test-'):
            raise ValueError('TEST pools cannot authorize real DLC IDs')
    elif not re.fullmatch(r'dlc[a-z0-9]+', instance):
        raise ValueError('An actual DLC job ID is required')
    reports = []
    for p in (pool.path / 'nodes').glob('*/HELLO.json'):
        d = read(p)
        if d['instance_id'] == instance and (node is None or d['node'] == node):
            reports.append(d)
    if not reports:
        raise ValueError('No matching preflight report yet. Start the unbound worker in the intended instance first.')
    if expires_at:
        age(expires_at)  # Validate timezone-aware ISO format.
    bound = []
    for d in reports:
        if d['shared_id'] != pool.shared_id or d['cpu_count'] <= reserve_cpus or d['memory_gb'] <= reserve_memory_gb:
            raise ValueError('Shared identity or system reserves do not fit this node')
        record = {'status': 'BOUND', 'time': stamp(), 'node': d['node'], 'instance_id': instance,
                  'shared_id': pool.shared_id, 'fingerprint': d['fingerprint'],
                  'reserve_cpus': reserve_cpus, 'reserve_memory_gb': reserve_memory_gb,
                  'expires_at': expires_at, 'manual_instance_id_binding': True}
        atomic(pool.path / 'bindings' / (d['node'] + '.json'), record)
        bound.append(record)
    if not pool.config['test_mode']:
        try:
            from .lifetime import ensure
            ensure(pool)
        except (OSError,ValueError,RuntimeError) as error:
            pool.event('LIFETIME_COLLECTOR_START_WARNING',reports[0]['node'],type(error).__name__)
    return bound


def authorized(pool, hello):
    p = pool.path / 'bindings' / (hello['node'] + '.json')
    if not p.exists():
        return None
    b = read(p)
    if any(b.get(k) != hello[k] for k in ('node', 'instance_id', 'shared_id', 'fingerprint')) or b.get('status') != 'BOUND':
        return None
    node = dict(hello)
    node['cpu_ids'] = hello['cpu_ids'][b['reserve_cpus']:]
    node['cpu_count'] = len(node['cpu_ids'])
    node['memory_gb'] -= b['reserve_memory_gb']
    return node


def own_unfinished(pool, node):
    rows = []
    for p in (pool.path / 'claims').iterdir():
        owner = p / 'OWNER.json'
        if owner.exists() and not (pool.path / 'results' / (p.name + '.json')).exists():
            d = read(owner)
            if d.get('node') == node:
                rows.append(p.name)
    return rows


def group_alive(pgid):
    # Inspect this PID namespace. Zombies hold no usable resources and cannot
    # be killed; they should not block local allocation after task exit.
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            text = (p / 'stat').read_text(); fields = text[text.rfind(')') + 2:].split()
            if int(fields[2]) == pgid and fields[0] != 'Z':
                return True
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return False


class DuplicateWorkerError(OSError):
    pass


class Worker:
    def __init__(self, pool, hello, poll=15., heartbeat=15.):
        self.pool, self.hello = pool, hello
        self.folder = pool.path / 'nodes' / hello['node']
        self.folder.mkdir(parents=True, exist_ok=True)
        self.poll, self.heartbeat = poll, heartbeat
        self.jobs, self.draining, self.last_live = {}, False, 0.
        self.reported = set()
        self.entered_loop = False
        self.fill = FillManager(pool, hello)

    def alert(self, code, subject, text):
        key = (code, subject)
        if key not in self.reported:
            self.pool.event(code, subject, text, node=self.hello['node'])
            self.reported.add(key)

    def live(self, status, **extra):
        atomic(self.folder / 'LIVE.json', {'time': stamp(), 'status': status,
               'node': self.hello['node'], 'instance_id': self.hello['instance_id'],
               'session': self.hello['session'], 'identity': self.hello['identity'],
               'idle_fill': self.fill.report(),
               'lifetime_utilization': node_lifetime(self.pool, self.hello),
               'tasks': [{'id': k, 'pid': v['child'].pid, 'allocation': v['assigned'],
                          'state': v.get('state', 'RUNNING')} for k, v in self.jobs.items()], **extra})
        self.last_live = time.monotonic()

    def start(self, task, assigned, node):
        # The first binding may give the pre-bind fill CPU to a CPU-only job.
        fill_cpu_assigned = self.fill.child is not None and self.fill.control_cpu in assigned['cpu_ids']
        if assigned['devices'] or task['exclusive'] or not task.get('allow_idle_fill',True) or fill_cpu_assigned:
            try:self.fill.stop('scientific_task_start_barrier')
            except RuntimeError as error:
                self.alert('FILL_STOP_FAILED',self.hello['node'],str(error))
                return False
        owner = claim(self.pool, task, node, assigned)
        if owner is None:
            return False
        run = self.pool.path / 'claims' / task['id']
        try:
            env = os.environ.copy()
            for key in list(env):
                if key in RESERVED_ENV or key.startswith(('COMPUTE_POOL_', 'TORCHELASTIC_', 'RECOG_POOL_')):
                    env.pop(key, None)
            env.update({k: self.pool.resolve(v, node['python']) for k, v in task['environment'].items()})
            for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
                # Conservative BLAS default, explicitly overridable per task.
                if key not in task['environment']:
                    env[key] = '1'
            env.update(PYTHONDONTWRITEBYTECODE='1',
                       COMPUTE_POOL_DIRECTORY=str(self.pool.path), COMPUTE_POOL_TASK=task['id'],
                       COMPUTE_POOL_NODE=node['node'], COMPUTE_POOL_RUN_DIR=str(run),
                       COMPUTE_POOL_DEVICES=json.dumps(assigned['devices']),
                       COMPUTE_POOL_CPU_IDS=json.dumps(assigned['cpu_ids']),
                       COMPUTE_POOL_MEMORY_GB=str(assigned['memory_gb']))
            # Simulation always masks REAL GPUs, even while testing virtual
            # 8/16-device reservations. Test tasks never import torch.
            if node['test_mode']:
                env['CUDA_VISIBLE_DEVICES'] = ''
            else:
                mask = node['inherited_device_mask']
                physical = mask.split(',') if mask is not None else [str(i) for i in node['devices']]
                env['CUDA_VISIBLE_DEVICES'] = ','.join(physical[i] for i in assigned['devices'])
            # Task subprocess affinity applies to its descendants as well.
            # This resident is single-threaded when Popen is called.
            cores = set(assigned['cpu_ids'])
            command = [self.pool.resolve(x, node['python']) for x in task['argv']]
            log = (run / 'output.log').open('x')
            try:
                child = subprocess.Popen(command, cwd=self.pool.resolve(task['cwd']), env=env,
                          stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                          start_new_session=True, preexec_fn=lambda: os.sched_setaffinity(0, cores))
                # Retain ownership before closing the shared log handle: even
                # close() can fail on a remote filesystem after Popen succeeds.
                started = {'time': stamp(), 'task': task['id'], 'identity': None,
                           'pgid': child.pid, 'node_identity': node['identity'],
                           'allocation': assigned, 'command': command, 'owner': owner}
                self.jobs[task['id']] = {'child': child, 'assigned': assigned, 'task': task,
                                        'started': started, 'started_written': False}
            finally:
                log.close()
            started['identity'] = process_identity(child.pid)
            atomic(run / 'STARTED.json', started, exclusive=True)
            self.jobs[task['id']]['started_written'] = True
        except Exception as error:
            if task['id'] in self.jobs:
                self.alert('START_RECEIPT_IO_ERROR', task['id'], repr(error))
            else:
                atomic(self.pool.path / 'results' / (task['id'] + '.json'),
                       {'status': 'FAILED', 'time': stamp(), 'task': task['id'], 'node': node['node'],
                        'reason': 'launch_error', 'error': repr(error), 'owner': owner}, exclusive=True)
                self.alert('TASK_FAILED', task['id'], repr(error))
        return True

    def reap(self):
        for ident, job in list(self.jobs.items()):
            if not job['started_written']:
                atomic(self.pool.path / 'claims' / ident / 'STARTED.json', job['started'], exclusive=True)
                job['started_written'] = True
            rc = job['child'].poll()
            if rc is None:
                continue
            if group_alive(job['child'].pid):
                job['state'] = 'ORPHANED_CHILDREN'
                self.alert('ORPHANED_CHILDREN', ident, 'Task leader exited but descendants remain; allocation is retained')
                continue
            result = {'status': 'COMPLETE' if rc == 0 else 'FAILED', 'time': stamp(),
                      'task': ident, 'node': self.hello['node'], 'returncode': rc,
                      'allocation': job['assigned'], 'task_digest': digest(job['task']),
                      'process_exit_only_not_scientific_acceptance': True}
            atomic(self.pool.path / 'results' / (ident + '.json'), result, exclusive=True)
            if rc:
                self.alert('TASK_FAILED', ident, 'exit code ' + str(rc))
            del self.jobs[ident]

    def run(self):
        with (self.folder / 'worker.lock').open('a+') as lock:
            # Host-local duplicate-worker exclusion only. Distributed task
            # exclusion uses mkdir, never this flock.
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise DuplicateWorkerError('A resident already owns this node') from error
            atomic(self.folder / 'HELLO.json', self.hello)
            previous_claims = own_unfinished(self.pool, self.hello['node'])
            atomic(self.folder / 'BOOT.json', {'time': stamp(), 'status': 'WORKER_RUNNING',
                   'node': self.hello['node'], 'identity': self.hello['identity'], 'tasks': []})
            self.entered_loop = True
            while True:
                try:
                    self.reap()
                    unresolved = [i for i in previous_claims if not (self.pool.path / 'results' / (i + '.json')).exists()]
                    node = authorized(self.pool, self.hello)
                    control = read(self.pool.path / 'CONTROL.json')
                    local = read(self.folder / 'CONTROL.json') if (self.folder / 'CONTROL.json').exists() else {}
                    if unresolved:
                        status = 'RECOVERY_REQUIRED'
                        self.alert(status, self.hello['node'], 'Unfinished earlier claims: ' + ', '.join(unresolved))
                    elif not node:
                        status = 'UNBOUND'
                    elif self.draining or local.get('drain') or control['status'] != 'RUNNING':
                        status = 'DRAINING' if self.jobs else 'DRAINED'
                    else:
                        ready = candidates(self.pool, node)
                        for task in ready:
                            remaining = [t for t in ready if not (self.pool.path / 'claims' / t['id']).exists()]
                            assigned = allocation(task, node, [v['assigned'] for v in self.jobs.values()], remaining)
                            if assigned is None:
                                continue
                            try:
                                verify_code(self.pool, task)
                            except (ValueError, FileNotFoundError) as error:
                                atomic(self.pool.path / 'invalid' / (task['id'] + '.json'),
                                       {'status': 'INVALID', 'time': stamp(), 'error': repr(error)})
                                continue
                            if self.start(task, assigned, node):
                                self.live('COMPUTING')
                        status = 'COMPUTING' if self.jobs else 'READY_IDLE'
                    try:
                        self.fill.update(node,self.jobs,blocked=bool(unresolved or self.draining or local.get('drain')))
                    except RuntimeError as error:
                        self.alert('FILL_SERVICE_ERROR',self.hello['node'],str(error))
                    if time.monotonic() - self.last_live >= self.heartbeat:
                        self.live(status, unresolved=unresolved)
                    if self.draining and not self.jobs:
                        self.live('STOPPED', unresolved=unresolved)
                        return
                except (OSError, ValueError, KeyError) as error:
                    # Shared filesystem trouble prevents NEW allocations but
                    # never kills already running task groups.
                    print(json.dumps({'time': stamp(), 'event': 'WORKER_IO_OR_STATE_ERROR', 'error': repr(error)}), file=sys.stderr, flush=True)
                time.sleep(self.poll)


class StartupStopped(Exception):
    pass


def startup_report(a, status, error):
    raw_node = a.simulate or socket.gethostname()
    try:
        node = identifier(raw_node)
    except ValueError:
        node = 'unidentified-' + digest(raw_node)[:12]
    value = {'time': stamp(), 'status': status, 'node': node,
             'identity': process_identity(os.getpid()), 'error': repr(error), 'tasks': []}
    print(json.dumps({'event': 'BOOTSTRAP_STATUS', **value}), file=sys.stderr, flush=True)
    # If the queue/mount is unavailable, stderr remains the diagnostic channel.
    # Do not overwrite an already-running resident's boot record on duplicate
    # startup. This is a host-local lock, not distributed task exclusion.
    try:
        base = Path(a.pool).resolve()
        if not (base / 'POOL.json').exists():
            return
        config = read(base / 'POOL.json')
        if bool(a.simulate) != bool(config.get('test_mode')):
            return  # Keep TEST/production isolation even for startup reports.
        folder = base / 'nodes' / node
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'worker.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            atomic(folder / 'BOOT.json', value)
    except (OSError, ValueError, KeyError):
        pass


def run_worker(a):
    """Report worker failure; the independent shell keeps the node alive.

    No automatic worker/task restart. Codex can manually start a repaired
    inner worker while the outer keeper remains resident.
    """
    state = {'worker': None}
    def drain(signum, frame):
        w = state['worker']
        if w is None or not w.entered_loop:
            raise StartupStopped()
        w.draining = True
    signal.signal(signal.SIGTERM, drain)
    signal.signal(signal.SIGINT, drain)
    worker = None
    try:
        for value in (a.poll_seconds, a.heartbeat_seconds, a.probe_timeout_seconds):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Polling and probe timeout must be positive and finite')
        pool = Pool(a.pool, a.workspace)
        hello = discover(pool, a)
        worker = Worker(pool, hello, a.poll_seconds, a.heartbeat_seconds)
        state['worker'] = worker
        worker.run()
    except StartupStopped:
        return
    except DuplicateWorkerError:
        print('Duplicate resident rejected; existing worker unchanged', file=sys.stderr, flush=True)
        raise
    except Exception as error:
        status = 'WORKER_FAILED' if worker is not None and worker.entered_loop else 'STARTUP_FAILED'
        startup_report(a, status, error)
        raise
    finally:
        if worker is not None:
            worker.fill.close()
