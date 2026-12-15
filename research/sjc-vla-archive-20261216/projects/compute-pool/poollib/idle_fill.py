"""Optional node service: disposable GPU work, never a queued scientific task."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid
from .common import ROOT, atomic, process_identity, read, stamp

DEFAULTS = dict(enabled=True, idle_grace_seconds=30., matrix_dimension=32768,
                batch_operations=4, stop_timeout_seconds=15., lease_seconds=90.)


def settings(pool, node=None):
    value = dict(DEFAULTS)
    master_enabled=True
    for path in [pool.path / 'SERVICES.json'] + ([pool.path / 'nodes' / node / 'SERVICES.json'] if node else []):
        if path.exists():
            incoming = read(path).get('idle_fill', {})
            if not isinstance(incoming, dict):raise ValueError('Invalid idle_fill settings')
            value.update(incoming)
            if path==pool.path/'SERVICES.json':master_enabled=value['enabled']
    if type(master_enabled) is not bool:raise ValueError('idle_fill.enabled must be boolean')
    if not master_enabled:value['enabled']=False
    if type(value['enabled']) is not bool:raise ValueError('idle_fill.enabled must be boolean')
    for key in ('idle_grace_seconds', 'stop_timeout_seconds', 'lease_seconds'):
        if not isinstance(value[key], (float, int)) or not 0 <= value[key] <= 3600:
            raise ValueError('Invalid idle fill time setting: ' + key)
    if value['stop_timeout_seconds'] <= 0 or value['lease_seconds'] < 30:
        raise ValueError('Unsafe idle fill stop/lease setting')
    for key in ('matrix_dimension', 'batch_operations'):
        if type(value[key]) is not int or value[key] < 1:raise ValueError('Invalid idle fill shape')
    return value


def configure(pool, enabled, node=None):
    path = pool.path / 'nodes' / node / 'SERVICES.json' if node else pool.path / 'SERVICES.json'
    data = read(path) if path.exists() else {}
    data.setdefault('idle_fill', {})['enabled'] = enabled
    data['time'] = stamp();atomic(path, data)
    return dict(scope=node or 'pool', idle_fill=settings(pool, node), time=stamp())


class FillManager:
    def __init__(self, pool, hello):
        self.pool, self.hello = pool, hello
        # bind() reserves a prefix of this same ordered CPU list.
        self.control_cpu = hello['cpu_ids'][0]
        self.child = None;self.session = None;self.buffer = b''
        self.idle_since = None;self.failures = 0;self.retry_at = 0.
        self.state = dict(status='STOPPED', reason='worker_start', scientific_task=False)
        self.last_config = dict(DEFAULTS)

    def _consume(self):
        if self.child is None:return
        while True:
            try:part = os.read(self.child.stdout.fileno(), 65536)
            except BlockingIOError:break
            if not part:break
            self.buffer += part
            while b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                try:
                    event = json.loads(line)
                    self.state['last_event'] = event
                    if event.get('event') == 'READY':self.state['status'] = 'RUNNING'
                    if event.get('event') == 'FINISHED':self.state['last_summary'] = event
                except ValueError:self.state['diagnostic_tail'] = line.decode(errors='replace')[-1000:]
            self.buffer = self.buffer[-65536:]

    def report(self):
        self._consume()
        return dict(self.state, enabled=self.last_config['enabled'],
                    pid=self.child.pid if self.child else None, service='idle_fill',
                    scientific_task=False, queue_allocation=False)

    def _own_group(self):
        if self.child is None:return []
        rows=[]
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():continue
            try:
                text=(p/'stat').read_text();parts=text[text.rfind(')')+2:].split()
                if int(parts[2]) != self.child.pid or parts[0]=='Z':continue
                env=(p/'environ').read_bytes().split(b'\0')
                if ('COMPUTE_POOL_FILL_SESSION='+self.session).encode() not in env:
                    raise RuntimeError('Fill process group contains an unverified process')
                rows.append(int(p.name))
            except (FileNotFoundError, ProcessLookupError):continue
        return rows

    def stop(self, reason):
        self.idle_since = None
        if self.child is None:
            self.state.update(status='STOPPED', reason=reason);return
        began=time.monotonic();child=self.child
        try:
            if child.poll() is None:
                try:child.stdin.write(b'stop\n');child.stdin.flush();child.stdin.close()
                except (OSError, BrokenPipeError):pass
                try:child.wait(timeout=self.last_config['stop_timeout_seconds'])
                except subprocess.TimeoutExpired:
                    if self._own_group():os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=5.)
                    except subprocess.TimeoutExpired:
                        if self._own_group():os.killpg(child.pid,signal.SIGKILL)
                        child.wait(timeout=5.)
            if self._own_group():
                os.killpg(child.pid,signal.SIGTERM)
                deadline=time.monotonic()+5.
                while self._own_group() and time.monotonic()<deadline:time.sleep(.05)
            if self._own_group():raise RuntimeError('Fill descendants remain; GPU task must not start')
            self._consume()
            self.state.update(status='STOPPED',reason=reason,stop_seconds=time.monotonic()-began,
                              last_returncode=child.returncode)
            child.stdout.close()
            self.child=None
        except Exception:
            self.state.update(status='STOP_FAILED',reason=reason)
            raise

    def update(self, node, running, blocked=False):
        self._consume()
        if self.child is not None and self.child.poll() is not None:
            code=self.child.returncode;self.stop('service_exit')
            self.failures+=1;self.retry_at=time.monotonic()+min(300.,30.*self.failures)
            self.state.update(status='ERROR',last_returncode=code,restart_count=self.failures)
        try:self.last_config=settings(self.pool,self.hello['node'])
        except (OSError,ValueError,KeyError):
            self.stop('invalid_or_unreadable_control');raise
        # A new worker can fill after preflight. An existing binding rejected
        # by authorized() (e.g. retired or mismatched) must still stop fill.
        if node is None:
            binding = self.pool.path / 'bindings' / (self.hello['node'] + '.json')
            blocked = blocked or bool(running) or binding.exists()
        deny = (not self.last_config['enabled'] or blocked or
                not self.hello['devices'] or any(j['assigned']['devices'] or
                    j['task']['exclusive'] or not j['task'].get('allow_idle_fill',True)
                    for j in running.values()))
        if deny:
            if not self.last_config['enabled']:self.failures=0;self.retry_at=0.
            self.stop('disabled_or_GPU_exclusive_recovery_drain');return
        if node is not None and self.control_cpu in node['cpu_ids']:
            self.stop('no_reserved_service_CPU')
            self.state['status'] = 'BLOCKED'
            return
        if self.child is not None:
            try:self.child.stdin.write(b'lease\n');self.child.stdin.flush()
            except (OSError,BrokenPipeError):self.stop('control_pipe_closed')
            return
        if time.monotonic()<self.retry_at:return
        if self.failures>=3:
            self.state.update(status='ERROR',reason='bounded_restart_limit');return
        if self.idle_since is None:self.idle_since=time.monotonic()
        if not running and time.monotonic()-self.idle_since<self.last_config['idle_grace_seconds']:
            self.state.update(status='WAITING_GRACE',reason='short_scheduler_gap');return
        cores = {self.control_cpu}
        self.session = uuid.uuid4().hex
        env=os.environ.copy()
        for key in list(env):
            if key.startswith(('COMPUTE_POOL_TASK','COMPUTE_POOL_RUN_DIR','RANK','LOCAL_RANK','WORLD_SIZE')):env.pop(key,None)
        env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1',COMPUTE_POOL_FILL_SESSION=self.session,
                   COMPUTE_POOL_DIRECTORY=str(self.pool.path),COMPUTE_POOL_NODE=self.hello['node'])
        mask=self.hello.get('inherited_device_mask')
        physical=mask.split(',') if mask is not None else [str(i) for i in self.hello['devices']]
        env['CUDA_VISIBLE_DEVICES']=','.join(physical[i] for i in self.hello['devices']) if not self.hello['test_mode'] else ''
        command=[self.hello['python'],'-u','-B',str(ROOT/'services/idle_fill_kernel.py'),
                 '--devices',str(len(self.hello['devices'])),
                 '--dimension',str(self.last_config['matrix_dimension']),
                 '--operations',str(self.last_config['batch_operations']),
                 '--lease-seconds',str(self.last_config['lease_seconds'])]
        if self.hello['test_mode']:command.append('--simulate')
        log=self.pool.path/'nodes'/self.hello['node']/'idle_fill.log'
        if log.exists() and log.stat().st_size>1048576:
            os.replace(log,log.with_suffix('.previous.log'))
        with log.open('ab') as errorlog:
            self.child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=errorlog,env=env,start_new_session=True,
                preexec_fn=lambda:os.sched_setaffinity(0,cores))
        os.set_blocking(self.child.stdout.fileno(),False)
        self.buffer=b''
        self.state.update(status='STARTING',reason='CPU_only_or_idle',started_at=stamp(),
                          devices=list(self.hello['devices']),control_cpu_ids=sorted(cores),
                          session=self.session,process_identity=process_identity(self.child.pid))

    def close(self):self.stop('worker_exit')
