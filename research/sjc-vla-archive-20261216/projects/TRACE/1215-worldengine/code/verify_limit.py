"""Check that every active task lane has adopted the requested rate. No data transfer."""
import json,os,time,psutil
from pathlib import Path
from catalog import ROOT,write
from budget import train,ceiling,baseline
from fetch import rows
os.chdir(ROOT)
idx={r['sha256']:r for r in rows}
def snapshot():
    p=psutil.Process(int(Path('work/fetch.pid').read_text()))
    assert p.uids().real==os.getuid() and Path(p.cwd())==ROOT and 'code/stream.py' in p.cmdline()
    rates=[];matches=[]
    for c in p.children():
        try:
            opts=c.cmdline()
            if not opts or c.name()!='curl':continue
            row=idx[opts[opts.index('-o')+1].split('/')[2]]
            rates.append(int(opts[opts.index('--limit-rate')+1]));matches.append(row)
        except psutil.NoSuchProcess:continue
    assert len(rates)<=10
    if not matches:return None
    current=matches[0];training=train(current)
    assert all(train(r)==training for r in matches)
    cap=ceiling(training)
    if len(rates)<10 or any(r!=cap//10 for r in rates) or sum(rates)>cap:return None
    return dict(phase='navtrain' if training else 'other',asset=current['path'],total_Bps=sum(rates),
                workers=len(rates),per_worker_Bps=rates[0],pid=p.pid,at=time.time(),base_Bps=baseline(training))
if __name__=='__main__':
    for _ in range(150):
        sample=snapshot()
        if sample:
            write('receipts/active-budget.json',sample)
            print(sample,flush=True);break
        time.sleep(1)
    else:raise SystemExit('inspect shard boundary, no complete live window')
