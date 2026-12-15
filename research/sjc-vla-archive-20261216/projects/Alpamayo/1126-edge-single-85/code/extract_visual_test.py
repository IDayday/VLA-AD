"""Run 16 real Edge vision encoders; validate aggregate coverage, physical devices and DSW parity."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
TASK=HERE.parent
HERE=TASK/'fits/f003-vision'
sys.path.insert(0,str(TASK/'code'))
from checkpoint import read,save,digest

def main():
    name=os.environ['EDGE85_POLICY'];assert name=='v010-original-visual'
    a=argparse.Namespace(stage='test')
    selected=TASK/'records'/name/'fulltest';assert read(selected/'FREEZE.json')['version']==name
    out=TASK/'work/f003-vision'/a.stage;out.mkdir(parents=True,exist_ok=True)
    manifest=selected/'visual-inputs.json';rows=read(manifest);cpus=sorted(os.sched_getaffinity(0))
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(set(devices))==len(devices)==16
    def rank(i):
        with (out/f'rank-{i:02}.log').open('a') as log:
            subprocess.run(['taskset','-c',','.join(map(str,cpus[i::16])),'bash',HERE/'run.sh',manifest,out,'--rank',str(i),'--ranks','16'],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i]),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(16) as pool:list(pool.map(rank,range(16)))
    observed=set();unique=set();dsw=TASK/'work/f003-vision-smoke/rank-00/000000.npz'
    with np.load(dsw,allow_pickle=False) as smoke:ref=dict(zip(smoke['tokens'].tolist(),smoke['image'],strict=True))
    matched=[];shards={}
    for i in range(16):
        d=out/f'rank-{i:02}';r=read(d/'ACCEPTED.json')
        assert r['manifest']==digest(manifest) and r['rows']==len(rows[i::16]) and r['source']==digest(HERE/'front_features.py')
        unique.add(r['device'])
        for filename,sha in r['shards'].items():
            f=d/filename;assert digest(f)==sha
            with np.load(f,allow_pickle=False) as dat:
                tokens=dat['tokens'].tolist();assert not observed.intersection(tokens);observed.update(tokens)
                if a.stage=='gate':
                    for t,z in zip(tokens,dat['image'],strict=True):
                        if t in ref:matched.append(float(np.abs(z.astype('float32')-ref[t].astype('float32')).max()))
            shards[str(f.relative_to(out))]=sha
    assert observed=={c['token'] for c in rows} and len(unique)==16
    if a.stage=='gate' and (len(matched)!=4 or max(matched)>.02):raise RuntimeError(f'DSW parity {matched}')
    save(out/'ACCEPTED.json',dict(status='accepted',rows=len(observed),manifest=digest(manifest),source=digest(HERE/'front_features.py'),
         devices=sorted(unique),dsw_max_abs=max(matched) if matched else None,shards=shards))
if __name__=='__main__':main()
