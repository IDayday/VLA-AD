"""Reconfigure the sole public worker on the explicitly authorized eight-card node."""
import os,json,signal,socket,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
POOL=ROOT.parents[2]/'compute-pool'
pod=socket.gethostname();assert pod=='dlc16bhki3gai6gb-master-0'
folder=POOL/'pools/main/nodes'/pod
live=json.loads((folder/'LIVE.json').read_text());hello=json.loads((folder/'HELLO.json').read_text())
assert not live['tasks'] and not live['unresolved'] and len(hello['devices'])==8
record=ROOT/'records/temp8-navtest03/worker-restart.json'
identity=hello['identity'];pid=identity['pid']
assert os.readlink('/proc/self/ns/pid')==identity['pid_namespace']
fd=os.pidfd_open(pid)
try:
 s=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
 argv=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
 assert s[19]==str(identity['start_ticks']) and b'worker' in argv and any(b'/compute-pool/pool.py' in v for v in argv)
 record.write_text(json.dumps(dict(status='STOP_REQUESTED',old_pid=pid,old_identity=identity)))
 signal.pidfd_send_signal(fd,signal.SIGTERM)
finally:os.close(fd)
for _ in range(60):
 try:
  stat=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
  if stat[0] in ('Z','X') or stat[19]!=str(identity['start_ticks']):break
 except FileNotFoundError:break
 time.sleep(.5)
else:raise RuntimeError('Previous public worker did not stop; no replacement started')
cmd=[sys.executable,'-u','-B',str(POOL/'pool.py'),'--pool',str(POOL/'pools/main'),'worker','--python','python3','--gpu-groups','[[0,1,2,3,4,5,6,7]]']
with (ROOT/'records/temp8-navtest03/public-worker.log').open('ab') as log:
 process=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record.write_text(json.dumps(dict(status='STARTED',old_pid=pid,new_pid=process.pid,argv=cmd,time=time.time()))+'\n')
print(json.dumps(dict(status='STARTED',new_pid=process.pid,groups=[[0,1,2,3,4,5,6,7]])))
