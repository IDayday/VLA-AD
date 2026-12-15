"""Generic observation and terminal waits; never restart or kill tasks."""
from pathlib import Path
import json
import time
from .common import age, atomic, read, stamp
from .queue import unmet


def progress(completed, total, phase):
    import os
    folder = Path(os.environ['COMPUTE_POOL_RUN_DIR'])
    if not phase or completed < 0 or total <= 0 or completed > total:
        raise ValueError('Invalid phase/completed/total')
    path = folder / 'PROGRESS.json'
    old = read(path) if path.exists() else None
    if old and old['phase'] == phase:
        if completed < old['completed'] or total != old['total']:
            raise ValueError('Progress cannot move backwards or change total within a phase')
        advanced = completed > old['completed']
    else:
        advanced = True
    now = stamp()
    atomic(path, {'time': now, 'advanced_at': now if advanced else old['advanced_at'],
                 'phase': phase, 'completed': completed, 'total': total})


def snapshot(pool, group=None, heartbeat_seconds=120.):
    nodes, tasks, alerts = [], [], []
    groups_by_node = {}
    for p in sorted((pool.path / 'tasks').glob('*.json')):
        try:
            t = read(p)
            if group and t.get('group') != group:
                continue
            ident = t['id']; result = pool.path / 'results' / (ident + '.json')
            run = pool.path / 'claims' / ident; started = run / 'STARTED.json'
            invalid = pool.path / 'invalid' / (ident + '.json')
            item = {'id': ident, 'group': t['group'], 'priority': t['priority'], 'resources': t['resources']}
            if result.exists():
                item.update(status=read(result)['status'])
                if item['status'] != 'COMPLETE':
                    alerts.append({'code': 'TASK_' + item['status'], 'subject': ident})
            elif invalid.exists():
                item.update(status='INVALID', reason=read(invalid).get('error'))
                alerts.append({'code': 'INVALID_TASK', 'subject': ident})
            elif run.exists():
                item['status'] = 'RUNNING' if started.exists() else 'CLAIMED_NOT_STARTED'
                owner = run / 'OWNER.json'
                if owner.exists():
                    who = read(owner); item['node'] = who['node']; groups_by_node[who['node']] = True
                    if age(who['time']) > heartbeat_seconds and not started.exists():
                        alerts.append({'code': 'CLAIM_NOT_STARTED', 'subject': ident})
                elif time.time() - run.stat().st_mtime > heartbeat_seconds:
                    alerts.append({'code': 'CLAIM_OWNER_MISSING', 'subject': ident})
                if started.exists():
                    s = read(started); elapsed = age(s['time']); item['elapsed_seconds'] = elapsed
                    if t.get('timeout_seconds') and elapsed > t['timeout_seconds']:
                        alerts.append({'code': 'TASK_RUNTIME_EXCEEDED', 'subject': ident})
                    pp = run / 'PROGRESS.json'
                    if pp.exists():
                        d = read(pp); item['progress'] = d
                        if t.get('stall_seconds') and age(d['advanced_at']) > t['stall_seconds']:
                            alerts.append({'code': 'TASK_STALLED', 'subject': ident})
                    elif t.get('stall_seconds') and elapsed > t['stall_seconds']:
                        alerts.append({'code': 'TASK_PROGRESS_MISSING', 'subject': ident})
            else:
                why = unmet(pool, t)
                item.update(status='WAITING_DEPENDENCY' if why else 'QUEUED', reasons=why)
            tasks.append(item)
        except (OSError, ValueError, KeyError, TypeError) as error:
            alerts.append({'code': 'TASK_STATE_UNREADABLE', 'subject': p.stem, 'error': repr(error)})
    for folder in sorted((pool.path / 'nodes').iterdir()):
        p = folder / 'LIVE.json'
        boot_path = folder / 'BOOT.json'
        boot = None
        if boot_path.exists():
            try:
                boot = read(boot_path)
            except (OSError, ValueError, KeyError) as error:
                alerts.append({'code': 'BOOT_STATE_UNREADABLE', 'subject': folder.name, 'error': repr(error)})
        if not p.exists():
            if boot:
                nodes.append(boot)
                if boot['status'] in ('STARTUP_FAILED', 'WORKER_FAILED'):
                    alerts.append({'code': boot['status'], 'subject': folder.name, 'error': boot.get('error')})
            continue
        try:
            d = read(p); stale = age(d['time']); nodes.append(d)
            binding = pool.path / 'bindings' / (folder.name + '.json')
            if binding.exists() and read(binding).get('status') == 'RETIRED':
                continue
            # Nodes are shared infrastructure. A group filter never hides
            # worker health; intentional STOPPED nodes are not false alarms.
            if d['status'] != 'STOPPED' and stale > heartbeat_seconds:
                alerts.append({'code': 'NODE_HEARTBEAT_STALE', 'subject': folder.name, 'age_seconds': stale})
            if d['status'] == 'RECOVERY_REQUIRED':
                alerts.append({'code': 'RECOVERY_REQUIRED', 'subject': folder.name})
            fill=d.get('idle_fill',{})
            if fill.get('status') in ('STOP_FAILED','ERROR'):
                alerts.append({'code':'IDLE_FILL_SERVICE_ERROR','subject':folder.name,'details':fill})
            utilization=d.get('lifetime_utilization',{})
            if utilization.get('status') in ('STALE','ERROR','IDENTITY_MISMATCH'):
                alerts.append({'code':'LIFETIME_UTILIZATION_UNHEALTHY','subject':folder.name,'status':utilization['status']})
            if boot and boot['status'] in ('STARTUP_FAILED', 'WORKER_FAILED') and boot['time'] > d['time']:
                alerts.append({'code': boot['status'], 'subject': folder.name, 'error': boot.get('error')})
            for task in d.get('tasks', []):
                if task['state'] == 'ORPHANED_CHILDREN':
                    alerts.append({'code': 'ORPHANED_CHILDREN', 'subject': task['id']})
            b = binding
            if b.exists():
                end = read(b).get('expires_at')
                if end and d['status'] != 'STOPPED' and age(end) > -3600:
                    alerts.append({'code': 'NODE_EXPIRY_NEAR', 'subject': folder.name, 'expires_at': end})
        except (OSError, ValueError, KeyError) as error:
            alerts.append({'code': 'NODE_STATE_UNREADABLE', 'subject': folder.name, 'error': repr(error)})
    return {'time': stamp(), 'nodes': nodes, 'tasks': tasks, 'alerts': alerts,
            'all_complete': bool(tasks) and all(t['status'] == 'COMPLETE' for t in tasks)}


def watch(pool, group=None, poll=60., heartbeat=120., timeout=None):
    start = time.monotonic()
    while True:
        state = snapshot(pool, group, heartbeat)
        if state['alerts']:
            for item in state['alerts']:
                pool.event(item['code'], item['subject'], 'Monitor requires operator attention', details=item)
            print(json.dumps({'event': 'ATTENTION_REQUIRED', **state}, ensure_ascii=False), flush=True)
            return 2
        if state['all_complete']:
            print(json.dumps({'event': 'GROUP_COMPLETE', **state}, ensure_ascii=False), flush=True)
            return 0
        if timeout is not None and time.monotonic() - start >= timeout:
            print(json.dumps({'event': 'WAIT_TIMEOUT', **state}, ensure_ascii=False), flush=True)
            return 3
        time.sleep(poll)
