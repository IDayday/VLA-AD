"""Extract the current camera features for a separately frozen follow-up full test."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from checkpoint import TASK,read,save,digest
def main(name,stream):
    config={'front':('f003-vision','f003-vision','front_features.py'),'side':('f007-three-views','f007-sides','side_features.py')}
    fit,cache,source=config[stream];d=TASK/'fits'/fit;out=TASK/'work'/cache/'test';out.mkdir(exist_ok=True,parents=True)
    r=TASK/'records'/name/'fulltest';freeze=read(r/'FREEZE.json');assert freeze['version']==name
    path=r/'visual-inputs.json';rows=read(path);assert len(rows)==len({c['token'] for c in rows})==12146
    assert all(set(c)=={'token','raw_path','frame_index','sensor_root'} for c in rows)
    devs=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(set(devs))==len(devs)==16
    cpus=sorted(os.sched_getaffinity(0))
    def run(rank):
        with (out/f'rank-{rank:02}.log').open('a') as log:
            subprocess.run(['taskset','-c',','.join(map(str,cpus[rank::16])),'bash',d/'run.sh',path,out,'--rank',str(rank),'--ranks','16'],
              env=dict(os.environ,CUDA_VISIBLE_DEVICES=devs[rank]),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(16) as pool:list(pool.map(run,range(16)))
    hw=set();tokens=set();shards={}
    for i in range(16):
        folder=out/f'rank-{i:02}';receipt=read(folder/'ACCEPTED.json')
        assert receipt['status']=='accepted' and receipt['manifest']==digest(path) and receipt['source']==digest(d/source)
        hw.add(receipt['device'])
        for file,sha in receipt['shards'].items():
            f=folder/file;assert digest(f)==sha
            with np.load(f,allow_pickle=False) as batch:
                keys=batch['tokens'].tolist();assert not tokens.intersection(keys);tokens.update(keys)
            shards[str(f.relative_to(out))]=sha
    assert len(hw)==16 and tokens=={c['token'] for c in rows}
    save(out/'ACCEPTED.json',dict(status='accepted',rows=len(rows),manifest=digest(path),source=digest(d/source),devices=sorted(hw),shards=shards))
if __name__=='__main__':main(*sys.argv[1:])
