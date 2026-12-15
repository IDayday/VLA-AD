"""Suspend this experiment's evaluator to free its reserved trainer node."""
import os,json,signal,socket,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
base=ROOT.parents[2]/'compute-pool/pools/main'
ident='edge1210-s6-adaptive-v1-navtest-e01'
c=json.loads((base/'claims'/ident/'STARTED.json').read_text())
assert c['owner']['node']==socket.gethostname()=='dlc1lm9slngzahc4-master-0'
pid=c['identity']['pid'];pgid=c['pgid']
if sys.argv[1]=='signal':
 fd=os.pidfd_open(pid)
 try:
  stat=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
  cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
  assert stat[19]==str(c['identity']['start_ticks']) and b'/stage6/code/eval_stage6.py' in cmd
  assert os.readlink('/proc/self/ns/pid')==c['identity']['pid_namespace']
  os.killpg(pgid,signal.SIGTERM)
 finally:os.close(fd)
remaining=[]
for p in Path('/proc').iterdir():
 if not p.name.isdecimal():continue
 try:
  stat=(p/'stat').read_text().rsplit(')',1)[1].split()
  if int(stat[2])==pgid and stat[0] not in ('Z','X'):remaining.append(int(p.name))
 except (FileNotFoundError,ProcessLookupError,PermissionError):pass
print(json.dumps(dict(status='SIGTERM_SENT' if sys.argv[1]=='signal' else 'VERIFIED',remaining=remaining)))
