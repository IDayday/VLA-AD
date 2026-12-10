"""Atomic optimizer-boundary snapshots with deterministic replay of data and RNG."""
import os
import json
import random
from pathlib import Path

import numpy as np
import torch


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def rng_state():
    # One process uses one CUDA device. Reading every device's RNG would create
    # unnecessary CUDA contexts on the other seven GPUs in a torchrun worker.
    cuda = {'device':torch.cuda.current_device(),'state':torch.cuda.get_rng_state()} if torch.cuda.is_available() else None
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch_cpu':torch.get_rng_state(),'torch_cuda':cuda}


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda'] is not None:
        if not torch.cuda.is_available():raise RuntimeError('CUDA RNG cannot be resumed on CPU')
        if torch.cuda.current_device()!=state['torch_cuda']['device']:raise ValueError('CUDA device changed during exact replay')
        torch.cuda.set_rng_state(state['torch_cuda']['state'])


def atomic_torch_save(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    try:
        with tmp.open('wb') as f:
            torch.save(value,f);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        directory=os.open(path.parent,os.O_DIRECTORY)
        try:os.fsync(directory)
        finally:os.close(directory)
    finally:
        if tmp.exists():tmp.unlink()


def save_training_state(path,model,optimizer,scheduler,progress,scaler=None,rank_rng=None):
    atomic_torch_save({'schema':'qwendrive64_training_state_v1','model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict() if scaler is not None else None,'progress':dict(progress),'rank_rng':rank_rng if rank_rng is not None else [rng_state()]},path)


def load_training_state(path,model,optimizer,scheduler,scaler=None,rank=0,world_size=1,restore_random=True):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state['schema']!='qwendrive64_training_state_v1':raise ValueError('unknown training checkpoint')
    if len(state['rank_rng'])!=world_size:raise ValueError('exact replay requires the same distributed world size')
    model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
    if scaler is not None:
        if state['scaler'] is None:raise ValueError('scaler state missing')
        scaler.load_state_dict(state['scaler'])
    if restore_random:restore_rng(state['rank_rng'][rank])
    return state['progress']


class DeterministicSceneStream:
    """The committed global sample cursor completely determines the next batch."""
    def __init__(self,size,global_batch,seed,rank=0,world_size=1,cursor=0):
        if size<=0 or global_batch<=0 or global_batch%world_size:raise ValueError('invalid data stream size/batch/world size')
        self.size=size;self.batch=global_batch;self.seed=seed;self.rank=rank;self.world=world_size;self.cursor=cursor;self._epoch=-1;self._order=None

    def next(self):
        selected=[]
        for offset in range(self.batch):
            index=self.cursor+offset;epoch,position=divmod(index,self.size)
            if epoch!=self._epoch:
                self._order=torch.randperm(self.size,generator=torch.Generator().manual_seed(self.seed+epoch)).tolist();self._epoch=epoch
            selected.append(self._order[position])
        self.cursor+=self.batch
        local=self.batch//self.world
        return selected[self.rank*local:(self.rank+1)*local]
