"""Explicit lifecycle commands; no cloud API, service installation, or auto-bind."""
import argparse
import json
import os
from pathlib import Path
import sys
import uuid
from .common import ROOT, Pool, age, atomic, identifier, init_pool, process_identity, read, stamp
from .monitor import progress, snapshot, watch
from .queue import submit
from .worker import bind, group_alive, run_worker
from .idle_fill import configure as configure_fill, settings as fill_settings
from . import lifetime


def pairs(values):
    out = {}
    for value in values:
        k, v = value.split('=', 1)
        if not k:
            raise ValueError('Empty key')
        out[k] = v
    return out


def parser():
    p = argparse.ArgumentParser(description='Persistent shared compute queue; non-preemptive, GPU preference at equal priority')
    p.add_argument('--pool', default=str(ROOT / 'pools/main'))
    p.add_argument('--workspace', help='Shared workspace mount point on this machine')
    sub = p.add_subparsers(dest='action', required=True)
    q = sub.add_parser('init', help='Create a new, isolated queue')
    q.add_argument('--test-mode', action='store_true', help='Only simulated workers; real DLC binding prohibited')
    q = sub.add_parser('submit', help='Submit immutable argv; default is 16 GPUs')
    q.add_argument('--id'); q.add_argument('--group', default='default')
    q.add_argument('--gpus', type=int, choices=(0, 8, 16), default=16)
    q.add_argument('--cpus', type=int, required=True); q.add_argument('--mem-gb', type=float, required=True)
    q.add_argument('--priority', type=int, default=100); q.add_argument('--cwd')
    for name in ('env', 'after', 'label', 'require-path', 'require-status', 'code'):
        q.add_argument('--' + name, action='append', default=[])
    q.add_argument('--exclusive', action='store_true')
    q.add_argument('--no-fill', action='store_true', help='Forbid node idle fill while this CPU task is active')
    q.add_argument('--stall-seconds', type=float); q.add_argument('--timeout-seconds', type=float)
    q.add_argument('command', nargs=argparse.REMAINDER)
    q = sub.add_parser('worker', help='Run foreground; remains UNBOUND until operator binds actual instance ID')
    q.add_argument('--python', default=sys.executable)
    q.add_argument('--cpu-only', action='store_true')
    q.add_argument('--gpu-groups', help='Approved local 8-card groups, e.g. [[0,...,7],[8,...,15]]')
    q.add_argument('--label', action='append', default=[])
    q.add_argument('--capacity-cpus', type=int); q.add_argument('--capacity-memory-gb', type=float)
    q.add_argument('--poll-seconds', type=float, default=15.)
    q.add_argument('--heartbeat-seconds', type=float, default=15.)
    q.add_argument('--probe-timeout-seconds', type=float, default=60.)
    q.add_argument('--simulate', help='TEST pools only: logical node name; hides real GPUs')
    q.add_argument('--virtual-gpus', type=int, default=16)
    q = sub.add_parser('bind', help='Authorize an actual DLC ID after its preflight appears')
    q.add_argument('--job-id', required=True); q.add_argument('--node')
    q.add_argument('--reserve-cpus', type=int, default=1)
    q.add_argument('--reserve-mem-gb', type=float, default=1.)
    q.add_argument('--expires-at', help='Optional timezone-aware ISO timestamp for warnings only')
    q = sub.add_parser('node', help='Set drain/accept state without touching running tasks')
    q.add_argument('operation', choices=('drain', 'accept', 'retire')); q.add_argument('name')
    q.add_argument('--confirm-stopped', action='store_true', help='Required to retire a node whose process is no longer observable')
    q = sub.add_parser('control', help='Pause/resume NEW claims only')
    q.add_argument('status', choices=('PAUSED', 'RUNNING'))
    q = sub.add_parser('status'); q.add_argument('--group'); q.add_argument('--json', action='store_true')
    q.add_argument('--heartbeat-seconds', type=float, default=120.)
    q = sub.add_parser('fill', help='Persistent idle-fill service control; no queued fill tasks')
    q.add_argument('operation', choices=('on','off','status'))
    q.add_argument('--node', help='Optional per-node override; otherwise pool-wide default')
    q = sub.add_parser('utilization', help='Asynchronous platform lifetime utilization service')
    q.add_argument('operation', choices=('start','stop','status','once','serve'))
    q.add_argument('--interval-seconds',type=float,default=60.)
    q = sub.add_parser('watch', help='Foreground AI wait; returns on completion, alert or wait timeout')
    q.add_argument('--group'); q.add_argument('--poll-seconds', type=float, default=60.)
    q.add_argument('--heartbeat-seconds', type=float, default=120.); q.add_argument('--timeout-seconds', type=float)
    q = sub.add_parser('events'); q.add_argument('--last', type=int, default=20)
    q = sub.add_parser('progress', help='Task helper, uses COMPUTE_POOL_RUN_DIR')
    q.add_argument('--completed', type=float, required=True); q.add_argument('--total', type=float, required=True)
    q.add_argument('--phase', required=True)
    q = sub.add_parser('resolve', help='Manual LOST receipt; does not kill or restart anything')
    q.add_argument('task'); q.add_argument('--confirm-stopped', action='store_true', required=True)
    q.add_argument('--reason', required=True)
    q = sub.add_parser('retry', help='Clone into a NEW ID/run folder; old dependencies are not rewired')
    q.add_argument('task'); q.add_argument('--new-id', required=True)
    return p


def dispatch(a):
    if a.action == 'init':
        pool = init_pool(a.pool, a.workspace or ROOT.parent, a.test_mode)
        return {'status': 'INITIALIZED', 'pool': str(pool.path), 'test_mode': pool.config['test_mode']}
    if a.action == 'progress':
        progress(a.completed, a.total, a.phase)
        return {'status': 'PROGRESS_RECORDED'}
    # Load the shared queue INSIDE the protected worker startup loop. Admin
    # commands intentionally keep their ordinary fail-fast exit codes.
    if a.action == 'worker':
        run_worker(a)
        return {'status': 'WORKER_STOPPED_AFTER_DRAIN'}
    pool = Pool(a.pool, a.workspace)
    if a.action == 'submit':
        conditions = [{'path': k, 'status': v} for k, v in pairs(a.require_status).items()]
        return submit(pool, a.command, a.cpus, a.mem_gb, a.gpus, a.id, a.group, a.priority,
                      a.cwd, pairs(a.env), a.after, conditions, pairs(a.label), a.require_path,
                      a.code, a.exclusive, a.stall_seconds, a.timeout_seconds,
                      allow_idle_fill=not a.no_fill)
    if a.action == 'fill':
        if a.node:
            identifier(a.node)
            if not (pool.path/'nodes'/a.node/'HELLO.json').exists():raise ValueError('Unknown node')
        if a.operation!='status':return configure_fill(pool,a.operation=='on',a.node)
        nodes=[]
        for p in sorted((pool.path/'nodes').glob('*/LIVE.json')):
            if a.node and p.parent.name!=a.node:continue
            live=read(p);nodes.append(dict(node=p.parent.name,effective=fill_settings(pool,p.parent.name),
                service=live.get('idle_fill',dict(status='LEGACY_WORKER_NO_SERVICE'))))
        return dict(defaults=fill_settings(pool),nodes=nodes)
    if a.action == 'utilization':
        if a.interval_seconds<30:raise ValueError('Collector interval must be at least30 seconds')
        if a.operation in ('start','stop'):
            p=pool.path/'SERVICES.json';d=read(p) if p.exists() else {}
            d.setdefault('lifetime_utilization',{})['enabled']=a.operation=='start';d['time']=stamp();atomic(p,d)
            return lifetime.ensure(pool) if a.operation=='start' else dict(status='STOP_REQUESTED')
        if a.operation=='serve':lifetime.serve(pool,a.interval_seconds);return dict(status='STOPPED')
        if a.operation=='once':
            token=lifetime._claim_owner(pool)
            try:return dict(status='COMPLETE',rows=lifetime.collect_once(pool))
            finally:
                owner=lifetime.service_folder(pool)/'owner/OWNER.json'
                if owner.exists() and read(owner).get('token')==token:
                    import shutil
                    shutil.rmtree(owner.parent)
        live=lifetime.service_folder(pool)/'LIVE.json'
        return dict(enabled=lifetime.enabled(pool),collector=read(live) if live.exists() else None,
            nodes=[dict(node=p.parent.name,statistics=read(p)) for p in (pool.path/'nodes').glob('*/LIFETIME_UTILIZATION.json')])
    if a.action == 'bind':
        return bind(pool, a.job_id, a.node, a.reserve_cpus, a.reserve_mem_gb, a.expires_at)
    if a.action == 'node':
        identifier(a.name)
        if not (pool.path / 'nodes' / a.name / 'HELLO.json').exists():
            raise ValueError('Unknown node')
        if a.operation == 'retire':
            from .worker import own_unfinished
            if own_unfinished(pool, a.name):
                raise ValueError('Resolve all unfinished claims before retiring this node')
            live = read(pool.path / 'nodes' / a.name / 'LIVE.json')
            if live['status'] not in ('STOPPED', 'DRAINED') and not a.confirm_stopped:
                raise ValueError('Drain first, or explicitly confirm this node has stopped')
            binding = pool.path / 'bindings' / (a.name + '.json')
            b = read(binding); b.update(status='RETIRED', retired_at=stamp())
            # Disable future claims first; retirement changes no process.
            atomic(pool.path / 'nodes' / a.name / 'CONTROL.json', {'drain': True, 'time': stamp()})
            atomic(binding, b)
            return b
        value = {'time': stamp(), 'drain': a.operation == 'drain'}
        atomic(pool.path / 'nodes' / a.name / 'CONTROL.json', value)
        return value
    if a.action == 'control':
        atomic(pool.path / 'CONTROL.json', {'time': stamp(), 'status': a.status})
        return {'status': a.status}
    if a.action == 'status':
        d = snapshot(pool, a.group, a.heartbeat_seconds)
        if a.json:
            return d
        print('NODE                             STATUS                 FILL          AVG%     RUNNING')
        for row in d['nodes']:
            fill=row.get('idle_fill',{}).get('status','LEGACY')
            average=row.get('lifetime_utilization',{}).get('average_percent')
            average=f'{average:.2f}' if average is not None else 'unknown'
            if row.get('lifetime_utilization',{}).get('status') not in ('OK','FINAL',None):average+='*'
            print(f"{row['node']:<32} {row['status']:<22} {fill:<13} {average:>6}   " + ', '.join(t['id'] for t in row.get('tasks',[])))
        print('\nTASK                             PRIORITY  GPU  CPU  RAM_GB  STATUS')
        for row in sorted(d['tasks'], key=lambda t: (t['priority'], t['id'])):
            r = row['resources']
            print(f"{row['id']:<32} {row['priority']:>8} {r['gpus']:>4} {r['cpus']:>4} {r['memory_gb']:>7g}  {row['status']} " + ','.join(row.get('reasons', [])))
        for row in d['alerts']:
            print('ALERT', json.dumps(row, ensure_ascii=False))
        return None
    if a.action == 'watch':
        if a.poll_seconds <= 0 or a.heartbeat_seconds <= 0:
            raise ValueError('Polling/heartbeat intervals must be positive')
        raise SystemExit(watch(pool, a.group, a.poll_seconds, a.heartbeat_seconds, a.timeout_seconds))
    if a.action == 'events':
        rows = [read(p) for p in (pool.path / 'events').glob('*.json')]
        return sorted(rows, key=lambda r: r['time'])[-a.last:]
    if a.action == 'resolve':
        ident = identifier(a.task); run = pool.path / 'claims' / ident
        if not run.exists() or (pool.path / 'results' / (ident + '.json')).exists():
            raise ValueError('Task is not an unresolved claim')
        p = run / 'STARTED.json'
        if p.exists():
            s = read(p); local = process_identity(os.getpid()); old = s['node_identity']
            if all(local[k] == old[k] for k in ('boot', 'pid_namespace')) and group_alive(s['pgid']):
                raise ValueError('Task process group is still alive here; refusing to release its reservation')
        value = {'status': 'LOST', 'task': ident, 'time': stamp(), 'reason': a.reason,
                 'operator_confirmed_stopped': True, 'no_process_signal_sent': True}
        atomic(pool.path / 'results' / (ident + '.json'), value, exclusive=True)
        return value
    if a.action == 'retry':
        old = read(pool.path / 'tasks' / (identifier(a.task) + '.json'))
        outcome = pool.path / 'results' / (a.task + '.json')
        if not outcome.exists() and not (pool.path / 'invalid' / (a.task + '.json')).exists():
            raise ValueError('Resolve an unfinished claim before creating a retry')
        return submit(pool, old['argv'], old['resources']['cpus'], old['resources']['memory_gb'],
                      old['resources']['gpus'], a.new_id, old['group'], old['priority'], old['cwd'],
                      old['environment'], old['after'], old['requires_status'], old['labels'],
                      old['required_paths'], list(old['code_files']), old['exclusive'],
                      old['stall_seconds'], old['timeout_seconds'],
                      allow_idle_fill=old.get('allow_idle_fill',True))
    raise ValueError('Unknown command')


def main(argv=None):
    try:
        value = dispatch(parser().parse_args(argv))
        if value is not None:
            print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)
    except (ValueError, OSError, KeyError) as error:
        print(json.dumps({'status': 'ERROR', 'error': str(error)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)
