"""Switch only this task's bootstrap downloader once both initial archives are verified."""
from pathlib import Path
import sys,os,signal,time,json,subprocess
from catalog import ROOT,write
from fetch import rows,ok,ms
import psutil
os.chdir(ROOT)
def check(pid,started):
    p=psutil.Process(pid)
    if p.create_time()!=started or Path(p.cwd())!=ROOT or p.cmdline()[1:]!=['-u','-B','code/fetch.py','--workers','16'] or p.uids().real!=os.getuid():
        raise RuntimeError('ownership mismatch')
    return p
def run():
    pid=int(Path('work/fetch.pid').read_text());started=psutil.Process(pid).create_time()
    pilot=[i for i in rows if i['path'].endswith(('navtrain/assets/part129.tar.gz','navtest/assets/part015.tar.gz'))]
    assert len(pilot)==2
    while not all(ok(r) for r in pilot):
        check(pid,started)
        time.sleep(10)
    if not all(ms.get(r['path'])==r['sha256'] for r in rows if not ok(r)):raise RuntimeError('missing manifest')
    p=check(pid,started)
    # Only our initial process; leave all unrelated hosts, workers and services alone.
    p.send_signal(signal.SIGSTOP)
    try:
        children=p.children()
        mine=[c for c in children if c.is_running() and c.status()!='zombie']
        if any(Path(c.cwd())!=ROOT or Path(c.cmdline()[0]).name!='curl' or not any(s.startswith('tmp/parts/') for s in c.cmdline()) for c in mine):
            raise RuntimeError('foreign child')
        for c in mine:
            if c.is_running():c.terminate()
        p.terminate()
    finally:
        if p.is_running():p.send_signal(signal.SIGCONT)
    p.wait(timeout=30)
    for c in mine:
        try:
            if c.is_running() and c.status()!='zombie':c.wait(timeout=30)
        except psutil.NoSuchProcess:pass
    write('receipts/handoff.json',dict(initial_pid=pid,initial_start=started,at=time.time(),pilot=[r['sha256'] for r in pilot]))
    os.execv(sys.executable,[sys.executable,'-u','-B','code/stream.py','--workers','12'])
if __name__=='__main__':run()
