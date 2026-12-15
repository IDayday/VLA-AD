"""One-time handover at a shard boundary. No signals or duplicate downloads."""
import os,sys,time,psutil,fcntl,json
from pathlib import Path
from catalog import ROOT,write
from budget import train,ceiling
from fetch import rows,ok,log
os.chdir(ROOT)
guard=open('work/change-phase.lock','a+')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
old=int(Path('work/fetch.pid').read_text())
p=psutil.Process(old)
assert p.uids().real==os.getuid() and Path(p.cwd())==ROOT
assert p.cmdline()[1:]==['-B','-u','code/stream.py','--workers','10']
assert ceiling(True)==ceiling(False)==15000000
pause=Path('work/fetch.pause')
with pause.open('x') as f:f.write(f'phase transition from {old}')
log('finishing in-flight shard, then switching to two-phase limits',old)
lock=open('work/fetch.lock','a+')
while True:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:time.sleep(1);continue
    break
assert int(Path('work/fetch.pid').read_text())==old and pause.read_text()==f'phase transition from {old}'
if p.is_running() and p.status()!='zombie':
    try:p.wait(10)
    except psutil.TimeoutExpired:raise RuntimeError('check process identity')
for proc in psutil.process_iter(['name']):
    try:
        if proc.info['name']=='curl' and Path(proc.cwd())==ROOT:raise RuntimeError('in-flight transfer')
    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
pause.unlink()
write('receipts/phase-handoff.json',dict(at=time.time(),old_pid=old,pid=os.getpid(),complete=sum(map(ok,rows)),
    train_complete=sum(ok(r) for r in rows if train(r)),non_train_bps=ceiling(False),train_bps=ceiling(True)))
os.execv(sys.executable,[sys.executable,'-B','-u','code/stream.py','--workers','10'])
