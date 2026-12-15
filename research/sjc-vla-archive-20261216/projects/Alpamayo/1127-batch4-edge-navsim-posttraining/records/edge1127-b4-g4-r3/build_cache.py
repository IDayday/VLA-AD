"""Produce immutable frame packs on unused CPUs of each explicitly assigned DLC node."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import time
import zlib
from cache_format import TASK, OPT, INDEX, CAMERAS, CACHE, HEADER, identity, make_frame, load
import torch

def publish(item):
    log,indices=item
    target=CACHE/log
    if target.is_dir():
        h=json.loads((target/HEADER).read_bytes())
        if h['identity']!=identity() or h['frames']!=indices: raise ValueError(log)
        return len(indices)
    tmp=Path(tempfile.mkdtemp(prefix=f'.{log}.',dir=CACHE))
    try:
        root,frames,_=load(INDEX/f'{log}.inputs.pkl')
        sizes=None; crcs=[]
        with (tmp/'frames.bin').open('wb',buffering=4<<20) as out:
            for i in indices:
                images=make_frame(root,frames[i])
                shapes=[list(frame.shape) for frame in images]
                if sizes is not None and sizes!=shapes: raise ValueError(f'Camera sizes changed in {log}')
                sizes=shapes; crc=0
                for frame in images:
                    buf=memoryview(frame.numpy()).cast('B')
                    out.write(buf);crc=zlib.crc32(buf,crc)
                crcs.append(crc)
        header=dict(identity=identity(),cameras=CAMERAS,shapes=sizes,log=log,frames=indices,crc32=crcs)
        (tmp/HEADER).write_text(json.dumps(header,separators=(',',':')))
        os.rename(tmp,target)
        return len(indices)
    finally:
        if tmp.exists(): shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=12);p.add_argument('--pilot',action='store_true')
    a=p.parse_args();logs=json.loads((OPT/'config/logs.json').read_bytes());CACHE.mkdir(exist_ok=True,parents=True)
    if a.pilot:
        log=next(l for l,frames in logs.items() if 4<=len(frames)<=16)
        print(log,publish((log,logs[log])));return
    jobs=json.loads((TASK/'configs/nodes.json').read_text())
    group,=[g for g,j in jobs.items() if socket.gethostname()==j+'-master-0']
    pool=TASK.parent.parent/'compute-pool/pools/main'
    claim=json.loads((pool/'claims'/f'edge1127-b4-{group}-r2'/'OWNER.json').read_bytes())
    assert claim['node']==socket.gethostname()
    cores=sorted(os.sched_getaffinity(0)-set(claim['allocation']['cpu_ids'])-{0})
    if len(cores)<a.workers: raise ValueError((cores,a.workers))
    os.sched_setaffinity(0,set(cores));os.nice(8)
    # Assign whole logs to one node, balancing the number of unique camera times.
    partitions=[[] for _ in jobs];loads=[0]*len(jobs)
    for log,times in sorted(logs.items(),key=lambda pair:(-len(pair[1]),pair[0])):
        i=loads.index(min(loads));partitions[i].append((log,times));loads[i]+=len(times)
    items=partitions[list(jobs).index(group)]
    now=time.time();total=0;done=0;report=OPT/'records'/f'producer-{group}.json'
    def status(state):
        record=dict(group=group,state=state,workers=a.workers,affinity=cores,completed_logs=done,total_logs=len(items),frames=total,total_frames=sum(len(v) for _,v in items),start=now,updated=time.time())
        tmp=report.with_suffix('.tmp');tmp.write_text(json.dumps(record));tmp.replace(report)
    status('running')
    with ProcessPoolExecutor(max_workers=a.workers) as workers:
        futures=[workers.submit(publish,item) for item in items]
        for future in as_completed(futures):
            total+=future.result();done+=1;status('running')
    status('complete')

if __name__=='__main__':
    torch.set_num_threads(1)
    main()
