"""CPU coordinator: R33 device job names only. No metrics or GPU imports."""
import json
import fcntl
from jobs import agenda, read_states, guard
from panels import output

if __name__=='__main__':
    import os
    from pathlib import Path
    os.umask(0o077)
    os.environ.setdefault('G',str(Path(__file__).resolve().parents[3]))
    guard()
    groups={k:[] for k in ('ready','running','waiting','finished')}
    states=read_states()
    for j in agenda('device',(5,10,15,20),('dev','extra'),'ABCDEF'):
        if j.dest.exists():
            key='finished'
        elif not j.ready(states):
            key='waiting'
        else:
            with (output()/'locks'/(j.name+'.lock')).open('a') as handle:
                try:
                    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    key='ready'
                except BlockingIOError:
                    key='running'
        groups[key].append(j.name)
    print(json.dumps(groups))
