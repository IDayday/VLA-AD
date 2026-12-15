"""Stop the explicitly selected candidate4 pool task and its own descendants."""
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

root=Path(__file__).resolve().parents[2]/'1202-vla-action-head/runtime/edge-external/dlc-dec07-production'
job,task=sys.argv[1:]
expected={'dlcxixhcbhkobgqd':'c4-dec07-scale-navsafe-gate-long-new-0',
          'dlc11yqzgrwk2fdt':'c4-dec07-alpa-synthetic-full-02-new-1',
          'dlcjguzuzzb9f98u':'c4-dec07-scale-navsafe-00-long-new-2'}
if expected.get(job)!=task or socket.gethostname()!=job+'-master-0':
    raise ValueError('Different job or task')
claim=root/'claims'/task
start=json.loads((claim/'STARTED.json').read_bytes()); owner=json.loads((claim/'OWNER.json').read_bytes())
if owner['instance_id']!=job or start['task']!=task or start['owner']!=owner:
    raise ValueError('Unexpected node and task claim')
identity=start['identity']; leader=identity['pid']
if (identity['pid_namespace']!=os.readlink('/proc/self/ns/pid') or
        identity['boot']!=Path('/proc/sys/kernel/random/boot_id').read_text().strip()):
    raise ValueError('Unexpected pod instance')


def processes():
    own={}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields=(entry/'stat').read_text().rsplit(')',1)[1].split()
            if fields[0]=='Z':
                continue
            env=(entry/'environ').read_bytes().split(b'\0')
            if ('COMPUTE_POOL_TASK='+task).encode() in env:
                own[int(entry.name)]=fields[19]
        except (OSError, IndexError):
            continue
    return own


active=processes()
if leader in active and (active[leader]!=identity['start_ticks'] or os.getpgid(leader)!=start['pgid']):
    raise ValueError('The process leader no longer matches the task')
for sign,wait in ((signal.SIGTERM,7),(signal.SIGKILL,3)):
    active=processes()
    if not active: break
    for pid,ticks in active.items():
        if processes().get(pid)==ticks:
            try: os.kill(pid,sign)
            except ProcessLookupError: pass
    deadline=time.monotonic()+wait
    while time.monotonic()<deadline and processes(): time.sleep(.25)
remaining=processes()
print(json.dumps({'task':task,'job':job,'remaining':sorted(remaining)}),flush=True)
if remaining:raise SystemExit(1)
