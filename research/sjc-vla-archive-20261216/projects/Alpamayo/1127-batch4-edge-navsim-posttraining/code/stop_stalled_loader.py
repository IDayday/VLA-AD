"""Gracefully stop only this run's torchrun supervisor after confirmed loader IPC failure."""
import json,os,signal,socket
from pathlib import Path
task=Path(__file__).resolve().parents[1]
jobs=json.loads((task/'configs/nodes.json').read_text())
node=socket.gethostname()
group,= [g for g,j in jobs.items() if node==j+'-master-0']
ident='edge1127-b4-'+group+'-r1'
pool=task.parent.parent/'compute-pool/pools/main'
claim=pool/'claims'/ident
receipt=json.loads((claim/'STARTED.json').read_text())
owner=json.loads((claim/'OWNER.json').read_text())
assert owner['node']==node and receipt['task']==ident
assert 'OSError: [Errno 95] Operation not supported' in (task/'records'/ident/'train.log').read_text()
assert not (task/'runs'/f'{group}-r1'/'progress.json').exists()
leader=receipt['identity']['pid']
def stat(pid):
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
assert stat(leader)[19]==receipt['identity']['start_ticks']
matches=[]
for p in Path('/proc').glob('[0-9]*'):
    try:
        pid=int(p.name); args=p.joinpath('cmdline').read_bytes().decode().split('\0')
        if 'torch.distributed.run' in args and group in args and str(task/'configs') in args and os.getpgid(pid)==receipt['pgid'] and int(stat(pid)[1])==leader:
            matches.append(pid)
    except (FileNotFoundError,ProcessLookupError): pass
pid,=matches
fd=os.pidfd_open(pid)
signal.pidfd_send_signal(fd,signal.SIGTERM)
os.close(fd)
print(f'{ident}: loader stalled before first step, terminated torchrun supervisor {pid}')
