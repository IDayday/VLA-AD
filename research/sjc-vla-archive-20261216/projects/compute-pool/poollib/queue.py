"""Task definitions and a non-preemptive node-local resource scheduler."""
import math
import os
from pathlib import Path
import time
import uuid
from .common import atomic, digest, identifier, read, sha, stamp

RESERVED_ENV = {'CUDA_VISIBLE_DEVICES', 'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'MASTER_ADDR',
                'MASTER_PORT', 'LOCAL_WORLD_SIZE', 'GROUP_RANK', 'ROLE_RANK', 'ROLE_WORLD_SIZE'}


def validate(task):
    identifier(task['id']); identifier(task['group'])
    if task['schema'] != 1:
        raise ValueError('Unsupported task schema')
    if not isinstance(task['argv'], list) or not task['argv'] or not all(isinstance(v, str) and v for v in task['argv']):
        raise ValueError('argv must be a nonempty string list')
    r = task['resources']
    if type(r['gpus']) is not int or r['gpus'] not in (0, 8, 16):
        raise ValueError('gpus must be 0, 8 or 16')
    if type(r['cpus']) is not int or r['cpus'] < 1:
        raise ValueError('cpus must be a positive integer')
    if not isinstance(r['memory_gb'], (int, float)) or not math.isfinite(r['memory_gb']) or r['memory_gb'] <= 0:
        raise ValueError('memory_gb must be positive and finite')
    if type(task['priority']) is not int or not isinstance(task['submitted_ns'], int):
        raise ValueError('priority/submitted_ns must be integers')
    if not isinstance(task['cwd'], str) or not isinstance(task['labels'], dict):
        raise ValueError('Invalid cwd/labels')
    for key, value in task.get('environment', {}).items():
        if not isinstance(key, str) or not isinstance(value, str) or '=' in key:
            raise ValueError('Invalid environment entry')
        if key in RESERVED_ENV or key.startswith('COMPUTE_POOL_'):
            raise ValueError('Environment key is managed by the worker: ' + key)
        if any(word in key.upper() for word in ('SECRET', 'TOKEN', 'PASSWORD', 'API_KEY', 'CREDENTIAL')):
            raise ValueError('Credentials must not be stored in task definitions: ' + key)
    for field in ('stall_seconds', 'timeout_seconds'):
        value = task.get(field)
        if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0):
            raise ValueError(field + ' must be positive')
    if type(task.get('allow_idle_fill', True)) is not bool:
        raise ValueError('allow_idle_fill must be boolean')
    for dependency in task['after']:
        identifier(dependency)
        if dependency == task['id']:
            raise ValueError('A task cannot depend on itself')
    for condition in task['requires_status']:
        if not isinstance(condition['path'], str) or not isinstance(condition['status'], str):
            raise ValueError('Invalid status-file dependency')


def submit(pool, argv, cpus, memory_gb, gpus=16, ident=None, group='default', priority=100,
           cwd=None, environment=None, after=(), requires_status=(), labels=None,
           required_paths=(), code_files=(), exclusive=False, stall_seconds=None,
           timeout_seconds=None, allow_idle_fill=True):
    ident = ident or ('task-' + uuid.uuid4().hex[:16])
    argv = list(argv)
    if argv and argv[0] == '--':
        argv.pop(0)
    command_cwd = str(cwd or pool.workspace)
    if not Path(pool.resolve(command_cwd)).is_absolute():
        command_cwd = str(pool.workspace / command_cwd)
    command_cwd = pool.portable(pool.resolve(command_cwd))
    files = set(code_files)
    # Capture ordinary script arguments automatically; import closures can be
    # supplied explicitly with --code. No model or input file is hashed here.
    for part in argv:
        actual = Path(pool.resolve(part))
        if not actual.is_absolute():
            actual = Path(pool.resolve(command_cwd)) / actual
        if actual.suffix in ('.py', '.sh') and actual.is_file():
            files.add(str(actual))
    code = {}
    for part in files:
        actual = Path(pool.resolve(part))
        if not actual.is_absolute():
            actual = Path(pool.resolve(command_cwd)) / actual
        code[pool.portable(actual)] = sha(actual)
    portable_argv = [pool.portable(pool.resolve(x)) if Path(pool.resolve(x)).is_absolute() and
                     Path(pool.resolve(x)).is_relative_to(pool.workspace) else x for x in argv]
    task = {'schema': 1, 'id': ident, 'group': group, 'priority': priority,
            'submitted': stamp(), 'submitted_ns': time.time_ns(), 'argv': portable_argv,
            'cwd': command_cwd, 'resources': {'gpus': gpus, 'cpus': cpus, 'memory_gb': memory_gb},
            'environment': environment or {}, 'after': list(after), 'requires_status': list(requires_status),
            'labels': labels or {}, 'required_paths': list(required_paths), 'code_files': code,
            'exclusive': bool(exclusive), 'stall_seconds': stall_seconds, 'timeout_seconds': timeout_seconds,
            'allow_idle_fill': allow_idle_fill}
    validate(task)
    if (pool.path / 'tasks' / (identifier(ident) + '.json')).exists():
        raise FileExistsError('Task already exists: ' + ident)
    atomic(pool.path / 'tasks' / (ident + '.json'), task, exclusive=True)
    return task


def order(task):
    # Priority is globally primary. GPU preference applies ONLY within a level.
    return task['priority'], task['resources']['gpus'] == 0, task['submitted_ns'], task['id']


def unmet(pool, task, node=None):
    reasons = []
    for ident in task['after']:
        p = pool.path / 'results' / (ident + '.json')
        if not p.exists() or read(p).get('status') != 'COMPLETE':
            reasons.append('dependency:' + ident)
    for need in task['requires_status']:
        p = Path(pool.resolve(need['path']))
        if not p.exists() or read(p).get('status') != need['status']:
            reasons.append('status:' + need['path'])
    if node is not None:
        if any(node['labels'].get(k) != v for k, v in task['labels'].items()):
            reasons.append('environment_labels')
        for value in task['required_paths']:
            if not os.access(pool.resolve(value), os.R_OK):
                reasons.append('missing_path:' + value)
        r = task['resources']
        if r['cpus'] > node['cpu_count'] or r['memory_gb'] > node['memory_gb']:
            reasons.append('node_total_cpu_or_memory')
        if r['gpus'] > len(node['devices']):
            reasons.append('node_total_gpus')
        if r['gpus'] == 8 and not node.get('gpu_groups'):
            reasons.append('eight_gpu_groups_not_approved')
    return reasons


def candidates(pool, node):
    rows = []
    for p in (pool.path / 'tasks').glob('*.json'):
        if (pool.path / 'results' / p.name).exists() or (pool.path / 'claims' / p.stem).exists() or (pool.path / 'invalid' / p.name).exists():
            continue
        try:
            task = read(p); validate(task)
            if p.stem != task['id']:
                raise ValueError('Task filename/id mismatch')
            if not unmet(pool, task, node):
                rows.append(task)
        except OSError as error:
            pool.event('QUEUE_IO_ERROR', node['node'], repr(error), task_file=p.name)
        except (ValueError, KeyError, TypeError) as error:
            # Bad task definitions are quarantined, never a reason to kill all
            # workers. The original file remains intact for diagnosis.
            atomic(pool.path / 'invalid' / p.name, {'status': 'INVALID', 'time': stamp(),
                   'task': p.stem, 'error': repr(error)})
    return sorted(rows, key=order)


def free_resources(node, running):
    used_cores = {c for a in running for c in a['cpu_ids']}
    used_devices = {d for a in running for d in a['devices']}
    return ([c for c in node['cpu_ids'] if c not in used_cores],
            node['memory_gb'] - sum(a['memory_gb'] for a in running), used_devices)


def allocation(task, node, running, ready):
    r = task['resources']
    if any(a['exclusive'] for a in running) or (task['exclusive'] and running):
        return None
    free, memory, busy = free_resources(node, running)
    if len(free) < r['cpus'] or memory + 1e-9 < r['memory_gb']:
        return None
    if r['gpus']:
        if sum(bool(a['devices']) for a in running) >= 2:
            return None
        if r['gpus'] == 8 and any(t['resources']['gpus'] == 16 and t['priority'] <= task['priority'] for t in ready):
            return None  # Let an occupied half finish; don't endlessly refill it.
        groups = node['gpu_groups'] if r['gpus'] == 8 else [node['devices'][:16]]
        devices = next((list(g) for g in groups if len(g) == r['gpus'] and not busy.intersection(g)), None)
        if devices is None:
            return None
    else:
        if sum(not a['devices'] for a in running) >= 1:
            return None
        # Leave enough CPU/RAM for every equal-or-higher priority ready GPU
        # task on this node. Higher-priority CPU jobs remain truly higher.
        for gpu in ready:
            if gpu['resources']['gpus'] and gpu['priority'] <= task['priority']:
                gr = gpu['resources']
                if len(free) - r['cpus'] < gr['cpus'] or memory - r['memory_gb'] + 1e-9 < gr['memory_gb']:
                    return None
        devices = []
    return {'task': task['id'], 'cpu_ids': free[:r['cpus']], 'devices': devices,
            'memory_gb': r['memory_gb'], 'exclusive': task['exclusive']}


def verify_code(pool, task):
    for path, expected in task['code_files'].items():
        if sha(pool.resolve(path)) != expected:
            raise ValueError('Code changed since submission: ' + path)


def claim(pool, task, node, assigned):
    folder = pool.path / 'claims' / task['id']
    try:
        folder.mkdir(exist_ok=False)
    except FileExistsError:
        return None
    owner = {'time': stamp(), 'node': node['node'], 'instance_id': node['instance_id'],
             'session': node['session'], 'shared_id': pool.shared_id,
             'task_digest': digest(task), 'allocation': assigned}
    atomic(folder / 'OWNER.json', owner, exclusive=True)
    return owner
