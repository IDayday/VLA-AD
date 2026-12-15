from pathlib import Path
import psutil,time,json,collections
from catalog import ROOT,write
import os
os.chdir(ROOT)
pid=int(Path('work/fetch.pid').read_text())
def sample():
    now=time.time();p=psutil.Process(pid);assert Path(p.cwd())==ROOT
    caps=[]
    for child in p.children():
        try:
            cmd=child.cmdline()
            if not cmd:continue
            assert child.name()=='curl' and '--limit-rate' in cmd
            caps.append(int(cmd[cmd.index('--limit-rate')+1]))
        except (psutil.NoSuchProcess,psutil.ZombieProcess):pass
    assert len(caps)<=10 and sum(caps)<=15000000
    size=0
    for d in Path('tmp/parts').iterdir():
        if (Path('receipts/downloads')/(d.name+'.json')).exists():continue
        totals={}
        for f in d.iterdir():
            if not(f.name.isnumeric() or f.name.endswith('.writing')):continue
            try:b=f.stat().st_size
            except FileNotFoundError:
                try:b=f.with_suffix('').stat().st_size
                except FileNotFoundError:continue
            totals[f.name.split('.')[0]]=max(b,totals.get(f.name.split('.')[0],0))
        size+=sum(totals.values())
    return dict(t=now,lanes=len(caps),max_Bps=sum(caps),range_bytes=size)
samples=[]
for i in range(13):
    if i:time.sleep(5)
    s=sample();samples.append(s)
    dt=s['t']-samples[0]['t'];rate=(s['range_bytes']-samples[0]['range_bytes'])/1e6/dt if i else None
    print(i,s,rate,flush=True)
    write('receipts/rate-15-check.json',dict(samples=samples,elapsed=dt,avg_MBps=rate))
