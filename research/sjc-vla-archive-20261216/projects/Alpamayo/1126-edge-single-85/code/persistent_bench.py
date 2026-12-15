"""Measure equal TUNE workloads per physical PPU and verify same-seed results against the original entry."""
from collections import defaultdict
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import numpy as np
from checkpoint import TASK,read,save,digest,now,checked
from native_cohorts import REC,SEEDS
from persistent_launch import EXEC,WORK,start

NAME='v023-stock-rig-motion'
VARIANTS=[('original',1,True),('overlap1',1,False),('overlap2',2,False),('overlap4',4,False)]
def prepare():
    rows=read(REC/'cohorts/native384/loc-00.json')
    # Four short log-local windows, equally assigned to every physical device.
    bylog=defaultdict(list)
    for r in rows:bylog[r['raw_path']].append(r)
    cases=[c for group in sorted(bylog.values(),key=lambda v:(-len(v),v[0]['raw_path']))[:4] for c in group[:10]]
    assert len(cases)==40
    for name,values in [('performance-locators',cases),('smoke-locators',cases[:4])]:
        f=EXEC/(name+'.json')
        if f.exists():assert values==read(f)
        else:save(f,values)
def reference(token):
    return read(TASK/'work/native384'/NAME/'part-00/predictions'/(token+'.json'))
def test(group,rows,out):
    worst=0.
    for c in rows:
        t=c['token'];a=read(out/(t+'.json'));b=reference(t)
        assert a['token']==b['token']==t and a['archive']==b['archive'] and a['candidate_count']==1
        diff=np.asarray(a['plans'])-np.asarray(b['plans'])
        assert diff.shape==(3,8,3) and np.isfinite(diff).all()
        worst=max(worst,float(abs(diff).max()))
    if worst!=0:raise ValueError(f'{group}: changed same-seed trajectory by {worst}')
    return worst
def telemetry():
    q=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],
                     text=True,capture_output=True,timeout=8)
    if q.returncode:return []
    return [[int(x.strip()) for x in line.split(',')] for line in q.stdout.splitlines()]
def main(mode):
    loc=EXEC/('smoke-locators.json' if mode=='smoke' else 'performance-locators.json')
    cases=read(loc);folder=WORK/('dsw-cache-smoke' if mode=='smoke' else 'benchmark')
    cores=sorted(os.sched_getaffinity(0));devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    assert mode=='smoke' or len(devices)==16
    specs=[]
    for i,device in enumerate(devices):
        label,lanes,plain=VARIANTS[i%4] if mode!='smoke' else ('overlap1',1,False)
        for lane in range(lanes):specs.append((i,device,label,lanes,plain,lane))
    samples=[];procs=[];timings=defaultdict(list);opened=time.time()
    for ix,(i,dev,label,lanes,plain,lane) in enumerate(specs):
        root=folder/f'{label}-{i:02}';log=root/f'worker-{lane}.json';timings[(label,i)].append(log)
        procs.append(start(NAME,loc,root/'predictions',log,SEEDS,lane,lanes,dev,cores[ix::len(specs)],plain))
    while any(p.poll() is None for p in procs):
        if mode!='smoke':samples.append((time.time(),telemetry()))
        time.sleep(2)
    assert all(p.wait()==0 for p in procs),[(i,p.returncode) for i,p in enumerate(procs) if p.returncode]
    detail=defaultdict(list)
    for (label,i),files in timings.items():
        root=files[0].parent
        equality=test(label,cases,root/'predictions')
        stats=[read(f) for f in files]
        t0=min(s['loaded'] for s in stats);end=max(s['finished'] for s in stats)
        # Exclude all warm-up trajectories completed by the point the last lane initializes.
        warm=max(s['first'] for s in stats);count=sum(1 for f in (root/'predictions').glob('*.json') if f.stat().st_mtime>warm+0.01)
        util=[row for t,devs in samples if warm<t<end for row in devs if row[0]==int(devices[i])]
        detail[label].append(dict(device=i,trajectories=len(cases)*len(SEEDS),elapsed_s=end-t0,
               post_load_rate=len(cases)*len(SEEDS)/(end-t0),steady_rate=count*len(SEEDS)/(end-warm),
               wall_rate=len(cases)*len(SEEDS)/(end-opened),utilization=statistics.mean(x[1] for x in util) if util else None,
               max_device_memory_mib=max((x[2] for x in util),default=None),max_abs_difference=equality,lanes=len(files)))
    summary={k:{metric:statistics.mean(x[metric] for x in rows) for metric in ('post_load_rate','steady_rate','wall_rate')} for k,rows in detail.items()}
    choice=max((k for k in summary if k!='original'),key=lambda k:summary[k]['steady_rate']) if mode!='smoke' else 'overlap1'
    save(EXEC/('DSW.json' if mode=='smoke' else 'PERFORMANCE.json'),dict(status='accepted',utc=now(),mode=mode,
        version=NAME,archive=digest(checked(NAME)/'CHECKPOINT.json'),seeds=SEEDS,unique_cases=len(cases),
        devices=len(devices),variants=detail,mean_per_ppu=summary,chosen=choice,chosen_lanes=int(choice.removeprefix('overlap'))))
    print(summary,choice,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:main(sys.argv[1])
