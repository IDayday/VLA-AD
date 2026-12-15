"""Stop only the public claim owned by the canceled rotation attempt."""
import json,os,signal,socket,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
rank=int(sys.argv[1]);action=sys.argv[2]
foreign=rank==2
pool=Path('/mnt/zhangt_workspace/dlc-infra/compute-pool/pools/main') if foreign else ROOT.parents[2]/'compute-pool/pools/main'
ident=f'edge1210-s6-rotation-v1-e02-04-r{rank}'
claim=pool/'claims'/ident/'STARTED.json'
if not claim.exists():
 print(json.dumps(dict(status='NOT_STARTED',rank=rank)));raise SystemExit(0)
c=json.loads(claim.read_text());pid=c['identity']['pid'];pgid=c['pgid']
assert c['owner']['node']==socket.gethostname()
def peers():
 found=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdecimal():continue
  try:
   stat=(p/'stat').read_text().rsplit(')',1)[1].split()
   if int(stat[2])==pgid and stat[0] not in ('Z','X'):found.append(int(p.name))
  except (FileNotFoundError,ProcessLookupError,PermissionError):pass
 return found
if action=='signal':
 try:
  fd=os.pidfd_open(pid)
  try:
   stat=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
   argv=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
   assert str(stat[19])==str(c['identity']['start_ticks'])
   assert os.readlink('/proc/self/ns/pid')==c['identity']['pid_namespace']
   assert any(b'rotation_node.py' in v or b'rotation'==v for v in argv),argv
   signal.pidfd_send_signal(fd,signal.SIGTERM)
  finally:os.close(fd)
 except (FileNotFoundError,ProcessLookupError):pass
print(json.dumps(dict(status='CHECKED' if action=='verify' else 'SIGTERM_SENT',rank=rank,remaining=peers())))
