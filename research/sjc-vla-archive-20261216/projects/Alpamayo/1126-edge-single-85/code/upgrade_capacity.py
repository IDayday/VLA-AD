"""Increase CPU-scoring concurrency on an assigned node after existing work finishes normally."""
import socket
import subprocess
import sys
import time
from checkpoint import TASK,read,save,now
from node_handover import ALLOWED,FACILITY
def get(p):
    for i in range(8):
        try:return read(p)
        except OSError:
            if i==7:raise
            time.sleep(.2)
def main():
    node=socket.gethostname();job=node.removesuffix('-master-0');assert job in ALLOWED
    root=FACILITY/'pools/main';n=root/'nodes'/node;d=TASK/'records/dedicated';entry=d/(job+'-capacity-ready.json')
    if entry.exists():raise FileExistsError(entry)
    current=get(n/'LIVE.json');assert current['instance_id']==job and all(t['id'].startswith('edge85-') for t in current['tasks'])
    assert get(n/'BOOT.json')['identity']['pid']==get(d/(job+'-handover.json'))['new']
    subprocess.run([FACILITY/'bin/pool','node','drain',node],check=True)
    for i in range(360):
        live=get(n/'LIVE.json')
        if live['status']=='DRAINED' and not live['tasks']:break
        time.sleep(5)
    else:raise RuntimeError('Existing work still active; verify before replacing')
    for action in ('capacity-inspect','capacity-replace'):subprocess.run([sys.executable,'-B',TASK/'code/node_handover.py',action],check=True)
    pid=get(d/(job+'-capacity-handover.json'))['new'];bind=get(root/'bindings'/(node+'.json'))
    for i in range(40):
        h=get(n/'HELLO.json');l=get(n/'LIVE.json')
        if h['identity']['pid']==pid and h['fingerprint']==bind['fingerprint'] and l['status']=='DRAINED' and l['identity']['pid']==pid:break
        time.sleep(1)
    else:raise RuntimeError('Replacement identity or binding mismatch')
    subprocess.run([FACILITY/'bin/pool','node','accept',node],check=True)
    save(entry,dict(status='accepted',time=now(),pid=pid,node=node,job=job,original_completed=True,cpus=h['cpu_count'],gpus=len(h['devices'])))
if __name__=='__main__':main()
