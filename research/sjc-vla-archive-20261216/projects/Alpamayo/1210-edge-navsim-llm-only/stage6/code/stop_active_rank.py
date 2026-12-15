"""Stop only a verified claim from the explicitly held training attempt."""
import os,json,signal,socket,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
request=json.loads((ROOT/'records/node-rotation/stop-active-request.json').read_text())
rank=int(sys.argv[1]);action=sys.argv[2]
a=request['active'];base=ROOT.parents[2]/'compute-pool/pools/main'
ident=a["tasks"][rank] if "tasks" in a else f'{a["group"]}-r{rank}'
c=json.loads((base/'claims'/ident/'STARTED.json').read_text())
assert c['owner']['node']==socket.gethostname()==a['jobs'][rank]+'-master-0'
pid=c['identity']['pid'];pgid=c['pgid']
result='VERIFIED'
if action=='signal':
 try:
  fd=os.pidfd_open(pid)
  try:
   stat=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
   if stat[0] not in ('Z','X'):
    argv=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    assert stat[19]==str(c['identity']['start_ticks']) and os.fsencode(a['run']) in argv
    assert any(b'adaptive_node_v2.py' in x or b'adaptive_node_v3.py' in x for x in argv)
    assert os.readlink('/proc/self/ns/pid')==c['identity']['pid_namespace']
    signal.pidfd_send_signal(fd,signal.SIGTERM);result='SIGTERM_SENT'
  finally:os.close(fd)
 except (FileNotFoundError,ProcessLookupError):result='ALREADY_EXITED'
remaining=[]
for p in Path('/proc').iterdir():
 if not p.name.isdecimal():continue
 try:
  stat=(p/'stat').read_text().rsplit(')',1)[1].split()
  if int(stat[2])==pgid and stat[0] not in ('Z','X'):remaining.append(int(p.name))
 except (FileNotFoundError,ProcessLookupError,PermissionError):pass
print(json.dumps(dict(status=result,task=ident,remaining=remaining)))
