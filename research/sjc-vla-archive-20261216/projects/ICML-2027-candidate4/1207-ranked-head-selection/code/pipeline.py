"""Execute four physical-device lanes and stream signed forecasts to the stock 32-process scorers."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from device_actor import DeviceActor
from selected_actor import HOME, ORIGINAL, read, selection, removals, signature

CHUNK=64
ROLES={'TEST':('A','B'),'NAVHARD':('B',)}


def write(path, obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    pending=path.with_name(f'.{path.name}.{os.getpid()}.pending')
    pending.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    pending.replace(path)


def source(split):
    sys.path.insert(0,str(ORIGINAL/'src/edge_target_explore'))
    from navhard_a_search import inputs
    return inputs(split)


def folder(stage,split):
    return HOME/'results'/stage/split


def create(stage):
    if stage=='selection':
        roster=selection()
    else:
        roster=removals(read(HOME/'results/selected.json')['configuration'])
    for split,count in (('TEST',12146),('NAVHARD',5912)):
        _, tokens,_=source(split)
        keys=sorted(tokens)
        if len(keys)!=count or len(set(keys))!=count:
            raise ValueError('Expected exact complete evaluation population')
        path=folder(stage,split)/'input.json'
        plan={'split':split,'stage':stage,'tokens':keys,'candidates':roster,'roles':ROLES[split],
              'files':{name:signature(HOME/'code'/name) for name in ('selected_actor.py','device_actor.py','pipeline.py')},'chunk':CHUNK}
        if path.is_file() and read(path)!=plan: raise ValueError('The research roster changed')
        if not path.is_file(): write(path,plan)


def piece_path(path,number):
    return path/'chunks'/f'{number:03}.npy'


def run_lane(stage,split,rank,world,device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    root=folder(stage,split)
    lock=read(root/'input.json')
    matrix,tokens,aux=source(split)
    order=np.argsort(tokens,kind='stable')
    if tokens[order].tolist()!=lock['tokens'] or (device=='cuda' and torch.cuda.device_count()!=1):
        raise ValueError('The causal inputs or assigned physical lane changed')
    actor=DeviceActor(lock['candidates'],'cuda:0' if device=='cuda' else 'cpu')
    chunks=(len(order)+CHUNK-1)//CHUNK
    for chunk in range(rank,chunks,world):
        path=piece_path(root,chunk)
        proof=path.with_suffix('.json')
        if proof.is_file() and read(proof)['sha256']==signature(path)['sha256']:
            continue
        rows=order[chunk*CHUNK:(chunk+1)*CHUNK]
        values=[]
        for lo in range(0,len(rows),16):
            ids=rows[lo:lo+16]
            observed=matrix.gather(ids)
            data=torch.from_numpy(np.asarray(aux[ids]).copy())
            for i in range(len(ids)):
                values.append(actor.bank(observed['z'][i:i+1],observed['query'][i:i+1],data[i:i+1],lock['roles'])[0])
        output=np.stack(values)
        if output.shape!=(len(rows),len(lock['roles'])*len(lock['candidates']),8,3) or not np.isfinite(output).all():
            raise ValueError('Invalid neural head output')
        path.parent.mkdir(exist_ok=True,parents=True)
        scratch=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        with scratch.open('wb') as stream: np.save(stream,output,allow_pickle=False)
        scratch.replace(path)
        write(proof,{'sha256':signature(path)['sha256'],'chunk':chunk,'rows':len(rows),'input':signature(root/'input.json'),'rank':rank})


def produce(stage,split):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:
        raise ValueError('Expected sixteen physical devices for production')
    root=folder(stage,split)
    assignment=devices*4
    device=read(HOME/'records/numeric-smoke.json')['device']
    processes=[]
    try:
        for i,visible in enumerate(assignment):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=visible,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            with (root/f'worker-{i:02}.log').open('a') as log:
                processes.append(subprocess.Popen([sys.executable,'-Bu',__file__,'worker',stage,split,str(i),str(len(assignment)),device],env=env,stdout=log,stderr=subprocess.STDOUT))
        total=(len(read(root/'input.json')['tokens'])+CHUNK-1)//CHUNK
        sys.path.insert(0,'/mnt/workspace/compute-pool')
        from poollib.monitor import progress
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None,0) for p in processes):
                raise RuntimeError('At least one physically assigned inference worker failed')
            progress(len(list((root/'chunks').glob('*.json'))) if (root/'chunks').is_dir() else 0,total,'inference')
            time.sleep(10)
        if any(p.returncode for p in processes):
            raise RuntimeError('At least one physically assigned inference worker failed')
        actual=len(list((root/'chunks').glob('*.json')))
        if actual!=total: raise ValueError('Incomplete forecast population')
        write(root/'produced.json',{'chunks':actual,'device':device,'physical_devices':devices,'lanes_per_card':4})
    finally:
        for p in processes:
            if p.poll() is None: p.terminate()
        for p in processes: p.wait()


class InferenceChunks:
    def __init__(self,root,lock,role):
        self.root,self.lock=root,lock
        count=len(lock['candidates']); begin=lock['roles'].index(role)*count
        self.columns=slice(begin,begin+count)
        self.current=-1

    def __getitem__(self,index):
        group,offset=divmod(index,CHUNK)
        if group!=self.current:
            source=piece_path(self.root,group)
            receipt=source.with_suffix('.json')
            deadline=time.monotonic()+900
            while time.monotonic()<deadline:
                try:
                    meta=read(receipt)
                    if meta['chunk']!=group or meta['input']!=signature(self.root/'input.json') or meta['sha256']!=signature(source)['sha256']:
                        raise ValueError('Forecast source identity changed')
                    self.values=np.load(source,allow_pickle=False)
                    if len(self.values)!=meta['rows']:
                        raise ValueError('Incomplete forecast chunk')
                    break
                except (FileNotFoundError,OSError): time.sleep(.8)
            else: raise TimeoutError(f'Waited for missing forecast chunk {group} at {self.root}')
            self.current=group
        return self.values[offset,self.columns].astype(np.float64)


def score(stage,protocol):
    sys.path.insert(0,str(ORIGINAL/'src'))
    import score_policies as scorer
    scorer.native.TASK=HOME
    split='NAVHARD' if protocol=='navhard' else 'TEST'
    role='A' if protocol=='v1' else 'B'
    root=folder(stage,split)
    lock=read(root/'input.json')
    planned=signature(root/'input.json')
    def inputs(args,cohort):
        if set(cohort)!=set(lock['tokens']): raise ValueError('Scorer received an incomplete frozen population')
        metadata={tag:{'forecast_manifest':planned,'source_scene_count':len(lock['tokens']),'role':role} for tag in lock['candidates']}
        return lock['tokens'],InferenceChunks(root,lock,role),metadata
    scorer.inputs=inputs
    output=root/'official'/protocol
    output.parent.mkdir(parents=True,exist_ok=True)
    scorer.evaluate(SimpleNamespace(output=output,protocol=protocol,split=split,verification=None,verify_scenes=4,workers=32,smoke=False,panel=None))


if __name__=='__main__':
    action,stage,*args=sys.argv[1:]
    if action=='create': create(stage)
    elif action=='produce': produce(stage,args[0])
    elif action=='worker': run_lane(stage,args[0],int(args[1]),int(args[2]),args[3])
    elif action=='score': score(stage,args[0])
    else: raise ValueError('Unknown stage action')
