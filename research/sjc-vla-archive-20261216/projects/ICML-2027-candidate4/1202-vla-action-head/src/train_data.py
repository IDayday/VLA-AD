"""Device-resident data for reproducible single-node training and validation."""
from pathlib import Path
import json

import numpy as np
import torch
from scipy.spatial import cKDTree

from matched_data import eligible_actions, command_keys
from score_pack import PackedDriveSuprim


def tensor(array,device):
    return torch.from_numpy(np.ascontiguousarray(array).copy()).to(device=device)


def embedding(poses):
    x,y,yaw=np.moveaxis(np.asarray(poses),-1,0)
    return np.stack((x/5,y/2,1.5*np.sin(yaw),1.5*(np.cos(yaw)-1)),axis=-1).reshape(len(x),-1)


class Corpus:
    def __init__(self,folder,split,device,labels=Path('results/drivesuprim-pack'),v1=Path('results/dawam-v1-pack'),action_count=2048,with_labels=True):
        self.device=device;self.split=split;root=Path(folder)/split
        self.info=json.loads((root/'complete.json').read_text());self.size=self.info['rows']
        load=lambda key:np.load(root/(key+'.npy'),mmap_mode='r',allow_pickle=False)
        self.token=load('token');self.index=load('index')
        self.z=tensor(load('z'),device).view(torch.bfloat16)
        self.mask=tensor(load('mask'),device);self.aux=tensor(load('aux'),device)
        self.gt=tensor(load('gt'),device) if (root/'gt.npy').exists() else None
        if not with_labels:return
        if split not in ('TRAIN','TUNE'):raise ValueError('Label ingestion limited to training/development')
        bank=PackedDriveSuprim(labels);total=len(bank.poses_2hz)
        ids=np.sort(np.random.default_rng(270403).choice(total,action_count,replace=False)) if action_count<total else np.arange(total)
        self.action_ids=ids;poses=np.ascontiguousarray(bank.poses_2hz[ids]);self.poses=tensor(poses,device)
        self.local=tensor(eligible_actions(load('aux'),poses,min(192,action_count)),device).long()
        self.expert=tensor(cKDTree(embedding(poses)).query(embedding(load('gt')),k=min(32,action_count),workers=1)[1].astype('int32'),device).long()
        m=load('partners');self.partners=tensor(m,device).long();self.valid=tensor(np.flatnonzero(m[:,0]>=0),device).long()
        rows=load('label_row');self.labels=torch.empty((self.size,len(ids),14),device=device,dtype=torch.float16)
        v1_dir=Path(v1);v1_arr=None
        if (v1_dir/'complete.json').is_file():
            v1_arr=np.load(v1_dir/(split+'.npy'),mmap_mode='r');
            if v1_arr.shape!=(bank.split_rows[split],total,6):raise ValueError('Unexpected v1 axis')
        self.has_v1=v1_arr is not None
        blocks=rows//bank.block_size
        for block in np.unique(blocks):
            sel=np.flatnonzero(blocks==block); offsets=rows[sel]%bank.block_size
            components=bank._block(split,int(block))[offsets[:,None],ids[None,:]]
            buf=np.zeros((len(sel),len(ids),14),np.float16);buf[:,:,:8]=components
            if v1_arr is not None:buf[:,:,8:]=v1_arr[rows[sel,None],ids[None,:]]
            self.labels[tensor(sel,device)]=tensor(buf,device)
        self.cmd=command_keys(load('aux'))

    def sample(self,pairs,local_slots,global_slots,generator,random_pairs=False):
        def rand(upper,shape):return torch.randint(upper,shape,device=self.device,generator=generator)
        left=self.valid[rand(len(self.valid),(pairs,))];neighbors=self.partners[left]
        choice=rand(neighbors.shape[1],(pairs,1));right=neighbors.gather(1,choice).squeeze(1)
        right=torch.where(right>=0,right,neighbors[:,0]);right=right.roll(1) if random_pairs else right
        scenes=torch.stack((left,right),dim=1)
        k=local_slots//2
        choose=lambda x,n:x.gather(1,rand(x.shape[1],(pairs,n)))
        lids=choose(self.local[left],k);rids=choose(self.local[right],k)
        # An anchor can be spatially close to either submitted path. The exact queries are shared across contexts.
        ids=torch.cat((lids,rids,rand(len(self.poses),(pairs,global_slots)),choose(self.expert[left],4),choose(self.expert[right],4)),dim=1)
        labels=self.labels[scenes[:,:,None],ids[:,None]].float()
        return scenes,ids,labels


def utilities(labels,has_v1,mix):
    nc,dac,ttc,ep,ddc,lk,tlc,hc=labels[...,:8].unbind(-1)
    v2=nc*dac*ddc*tlc*(5*ep+5*ttc+2*lk+2*hc)/14
    v1=labels[...,13] if has_v1 else v2
    return mix*v1+(1-mix)*v2,v1,v2
