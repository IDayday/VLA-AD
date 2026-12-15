"""Small durable I/O and resource primitives; no cloud or model imports."""
import datetime
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
TRANSIENT = {errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT}
FINAL = {'COMPLETE', 'FAILED', 'INVALID', 'LOST'}
ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$')
GIB = 1 << 30


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def identifier(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError('Invalid identifier: ' + repr(value))
    return value


def retry(call):
    for attempt in range(5):
        try:
            return call()
        except OSError as error:
            if error.errno not in TRANSIENT or attempt == 4:
                raise
            time.sleep(.05 * 2 ** attempt)


def read(path):
    return retry(lambda: json.loads(Path(path).read_text()))


def atomic(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        retry(lambda: temporary.write_text(data))
        if exclusive:
            # Hard-link publication is atomic. An ambiguous successful write is
            # accepted only if the complete bytes match our intended value.
            try:
                retry(lambda: os.link(temporary, path))
            except FileExistsError:
                if path.read_text() != data:
                    raise
        else:
            retry(lambda: os.replace(temporary, path))
    finally:
        temporary.unlink(missing_ok=True)


def sha(path):
    def calculate():
        h = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(1 << 20), b''):
                h.update(block)
        return h.hexdigest()
    return retry(calculate)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def age(timestamp):
    return (datetime.datetime.now(datetime.timezone.utc) -
            datetime.datetime.fromisoformat(timestamp)).total_seconds()


def process_identity(pid):
    try:
        text = Path('/proc', str(pid), 'stat').read_text()
        fields = text[text.rfind(')') + 2:].split()
        return {'pid': pid, 'start_ticks': fields[19],
                'boot': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                'pid_namespace': os.readlink('/proc/self/ns/pid')}
    except (FileNotFoundError, ProcessLookupError):
        return None


def effective_resources():
    cores = sorted(os.sched_getaffinity(0))
    cpu_limit = len(cores)
    # Walk the visible cgroup hierarchy: the smallest ancestor limit applies.
    candidates = []
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _, controllers, relative = line.split(':', 2)
        if not controllers:
            candidates.append((Path('/sys/fs/cgroup'), relative, 'v2'))
        else:
            for controller in controllers.split(','):
                if controller in ('cpu', 'memory'):
                    candidates.append((Path('/sys/fs/cgroup') / controller, relative, controller))
    mem = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                   if line.startswith('MemTotal:'))) * 1024
    for mount, relative, kind in candidates:
        leaf = mount / relative.lstrip('/')
        folders = [mount]
        if leaf.is_relative_to(mount):
            folders += [leaf] + [p for p in leaf.parents if p != mount and p.is_relative_to(mount)]
        for folder in folders:
            if kind == 'v2':
                p = folder / 'cpu.max'
                if p.exists():
                    quota, period = p.read_text().split()
                    if quota != 'max':
                        cpu_limit = min(cpu_limit, max(1, math.floor(int(quota) / int(period))))
                p = folder / 'memory.max'
                if p.exists() and p.read_text().strip() != 'max':
                    mem = min(mem, int(p.read_text()))
            if kind == 'cpu':
                p = folder / 'cpu.cfs_quota_us'
                if p.exists() and int(p.read_text()) > 0:
                    cpu_limit = min(cpu_limit, max(1, math.floor(int(p.read_text()) /
                                          int((folder / 'cpu.cfs_period_us').read_text()))))
            if kind == 'memory':
                p = folder / 'memory.limit_in_bytes'
                if p.exists():
                    mem = min(mem, int(p.read_text()))
    return {'cpu_ids': cores[:cpu_limit], 'cpu_count': cpu_limit,
            'memory_gb': mem / GIB, 'memory_is_admission_budget_not_hard_limit': True}


class Pool:
    def __init__(self, path, workspace=None):
        self.path = Path(path).resolve()
        self.config = read(self.path / 'POOL.json')
        if self.config.get('schema') != 1 or self.config.get('kind') != 'compute-pool':
            raise ValueError('Not a compute-pool directory')
        # Portable default: queue may be anywhere beneath this shared root.
        self.workspace = (Path(workspace).resolve() if workspace else
                          (self.path / self.config['workspace_relative_to_pool']).resolve())
        self.shared_id = self.config['shared_id']

    def resolve(self, value, python=None):
        return str(value).replace('{workspace}', str(self.workspace)).replace('{python}', python or 'python3')

    def portable(self, value):
        path = Path(value).resolve()
        if path.is_relative_to(self.workspace):
            return '{workspace}/' + str(path.relative_to(self.workspace))
        return str(path)

    def event(self, code, subject, message, **fields):
        identifier(subject)
        item = dict(time=stamp(), code=code, subject=subject, message=str(message), **fields)
        # One file per event: concurrent nodes never append to the same stream.
        atomic(self.path / 'events' / (uuid.uuid4().hex + '.json'), item, exclusive=True)
        return item


def init_pool(path, workspace, test_mode=False):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise ValueError('Pool initialization requires a new or empty directory')
    path.mkdir(parents=True, exist_ok=True)
    for name in ('tasks', 'claims', 'results', 'nodes', 'bindings', 'events', 'invalid'):
        (path / name).mkdir(exist_ok=True)
    atomic(path / 'POOL.json', {'kind': 'compute-pool', 'schema': 1,
           'shared_id': uuid.uuid4().hex, 'created': stamp(), 'workspace': str(Path(workspace).resolve()),
           'workspace_relative_to_pool': os.path.relpath(Path(workspace).resolve(), path),
           'test_mode': bool(test_mode), 'max_cpu_tasks_per_node': 1}, exclusive=True)
    atomic(path / 'CONTROL.json', {'status': 'RUNNING'})
    return Pool(path, workspace)
