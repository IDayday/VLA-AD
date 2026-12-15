from pathlib import Path
import os,sys,psutil,signal,time,json
from catalog import ROOT,write
os.chdir(ROOT)
pid=int(Path('work/fetch.pid').read_text());p=psutil.Process(pid)
assert p.pid==1058448 and p.cmdline()[1:]==['-B','-u','code/stream.py','--workers','12'] and Path(p.cwd())==ROOT and p.uids().real==os.getuid()
assert not list(Path('original/data').rglob('*.joining'))
p.suspend()
try:
    children=[]
    for ch in p.children():
        try:
            if ch.status()=='zombie':continue
            args=ch.cmdline()
            assert ch.name()=='curl' and Path(ch.cwd())==ROOT and any(s.startswith('tmp/parts/') and s.endswith('.writing') for s in args)
            children.append(ch)
        except psutil.NoSuchProcess:pass
    for ch in children:
        try:ch.terminate()
        except psutil.NoSuchProcess:pass
    p.terminate()
finally:
    try:p.resume()
    except psutil.NoSuchProcess:pass
p.wait(12)
_,left=psutil.wait_procs(children,timeout=4)
for ch in left:
    try:assert ch.status()=='zombie'
    except psutil.NoSuchProcess:pass
write(ROOT/'receipts/rate-change.json',dict(stopped_own_pid=pid,prior_children=len(children),workers=10,total_Bps=20_000_000,per_worker_Bps=2_000_000,at=time.time()))
os.execv(sys.executable,[sys.executable,'-B','-u','code/stream.py','--workers','10'])
