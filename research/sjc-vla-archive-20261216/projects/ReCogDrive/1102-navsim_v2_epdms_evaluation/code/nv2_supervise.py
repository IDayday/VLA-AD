"""Bounded restart of this task's own scoring coordinator after progress stalls."""
from nv2_common import *
import argparse,signal
def descendants(pid):
 pending=[pid];seen=set();rows=[]
 while pending:
  p=pending.pop();base=Path('/proc')/str(p)
  if p in seen or not base.exists():continue
  seen.add(p)
  try:
   stat=(base/'stat').read_text().split();args=(base/'cmdline').read_bytes().replace(b'\0',b' ').decode();rows.append(dict(pid=p,start_ticks=stat[21],args=args))
   for tid in (base/'task').iterdir():pending.extend(map(int,(tid/'children').read_text().split()))
  except OSError:pass
 return rows
def stop_owned(pid,script):
 rows=descendants(pid);root=next((r for r in rows if r['pid']==pid),None)
 if root is None:return rows
 assert str(script) in root['args'],root
 for sig in [signal.SIGTERM,signal.SIGKILL]:
  for row in reversed(rows):
   base=Path('/proc')/str(row['pid'])
   try:
    if (base/'stat').read_text().split()[21]!=row['start_ticks']:continue
    fd=os.pidfd_open(row['pid']);signal.pidfd_send_signal(fd,sig);os.close(fd)
   except ProcessLookupError:pass
   except FileNotFoundError:pass
  time.sleep(2)
 return rows
def main(a):
 setup('supervisor/'+os.getenv('RECOG_POOL_TASK','DSW'));check_code();script=Path(__file__).parent/a.script;assert script.is_relative_to(ROOT) and script.exists();args=a.arguments[1:] if a.arguments[:1]==['--'] else a.arguments;out=ROOT/'supervision'/os.getenv('RECOG_POOL_TASK','DSW');out.mkdir(parents=True,exist_ok=True)
 for attempt in range(3):
  if Path(a.done).exists():return
  logpath=out/f'attempt{attempt}.log'
  if logpath.exists():raise RuntimeError('Use a new task ID for an already supervised attempt')
  last=time.monotonic();start=last;signature=None;stalled=False
  with logpath.open('x') as log:
   child=subprocess.Popen([sys.executable,'-u','-B',str(script),*args],env=dict(os.environ,PYTHONUNBUFFERED='1'),stdout=log,stderr=subprocess.STDOUT)
   while child.poll() is None:
    now=time.monotonic();live=Path(a.live)
    if live.exists():
     try:
      st=live.stat();new=(st.st_mtime_ns,st.st_size)
      if new!=signature:signature=new;last=now
     except OSError:pass
    # Existing receipts remain authoritative; a stalled current case can be replayed.
    active=descendants(child.pid);workers=[r for r in active if r['pid']!=child.pid and 'resource_tracker' not in r['args']]
    if now-start>120 and not workers or now-last>a.stale:
     stopped=stop_owned(child.pid,script);atomic(out/f'ATTEMPT{attempt}_STALL.json',dict(time=stamp(),seconds=now-start,no_progress_seconds=now-last,processes=stopped,resume_saved_receipts=True),True);stalled=True;break
    time.sleep(15)
   try:code=child.wait(timeout=10)
   except subprocess.TimeoutExpired:stop_owned(child.pid,script);code=child.wait(timeout=10)
  if code==0:
   assert Path(a.done).exists();print('SUPERVISED_SCORING_COMPLETE',a.script,flush=True);return
  text=logpath.read_text()[-20000:];transient=stalled or code<0 or any(k in text for k in ['BrokenProcessPool','disk I/O error','Stale file handle','Input/output error'])
  if not transient or attempt==2:raise RuntimeError(dict(script=a.script,returncode=code,stalled=stalled,log=str(logpath),tail=text[-1500:]))
 raise AssertionError('Unreachable')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--script',required=True);p.add_argument('--live',required=True);p.add_argument('--done',required=True);p.add_argument('--stale',type=float,default=300);p.add_argument('arguments',nargs=argparse.REMAINDER);main(p.parse_args())
