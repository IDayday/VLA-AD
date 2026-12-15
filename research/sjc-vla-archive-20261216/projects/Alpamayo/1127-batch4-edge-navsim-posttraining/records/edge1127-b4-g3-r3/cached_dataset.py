"""Read exact official Edge SFT inputs from shared lossless per-frame packs."""
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from alpamayo2edge_sft.processor import normalize_image_patches
from cache_format import CAMERAS,CACHE,INDEX,OPT,BOUNDS,read_frame,identity
from navsim_data import NavsimDataset,load,COMMANDS,resample

class CachedNavsimDataset(NavsimDataset):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        options=self.preprocess.keywords
        if not self.wide or self.bounds!=BOUNDS or (options['generation_mode'] or list(options['components_order'])!=['image','traj_history','nav_instruction','prompt','traj_future'] or list(options['label_components'])!=['traj_future'] or list(options['components_prompt'])!=['traj_future']):
            raise ValueError('Cache requires the approved v023 visual mapping and joint-nav SFT prompt')
        artifact=torch.load(OPT/'config/nav-templates.pt',map_location='cpu',weights_only=True)
        if artifact['identity']!=identity(): raise ValueError('Template revision mismatch')
        self.templates=artifact['by_nav']
        self.image_processor=self.preprocess.func.__self__.processor.image_processor
        self.counts=[0,0]
        self.group=os.environ.get('B4_CACHE_GROUP')
    def note(self,cached):
        self.counts[0 if cached else 1]+=1
        count=sum(self.counts)
        if self.group and (count==1 or count%32==0):
            p=OPT/'records/hits'/f'{self.group}-{os.getpid()}.json'
            temp=p.with_suffix('.tmp')
            temp.write_text(json.dumps(dict(hit=self.counts[0],online=self.counts[1],time=time.time())))
            temp.replace(p)
    def __getitem__(self,pos):
        token,log,i=self.rows[pos]
        if not (CACHE/log/'header.json').exists():
            item=super().__getitem__(pos);self.note(False);return item
        _,_,inputs=load(self.directory/f'{log}.inputs.pkl')
        history,command=inputs[i]
        frames=read_frame(log,range(i-3,i+1))
        images=[frames[j][c] for c in CAMERAS for j in ((0,1,2,2,3) if c in (1,6) else (1,2,3))]
        visual=self.image_processor(images=images,do_resize=False,do_rescale=False,do_normalize=False,return_tensors='pt')
        meta=self.templates[COMMANDS[command]]
        if set(visual)!= {'pixel_values','image_grid_thw'} or not torch.equal(visual['image_grid_thw'],meta['image_grid_thw']):
            raise ValueError(f'Wrong cached image grid {token}')
        data=dict(meta)
        data['pixel_values']=normalize_image_patches(visual['pixel_values'],self.image_processor)
        xyz,rot=resample(np.arange(-3,1)*500000,history,np.arange(-19,1)*100000)
        ts,labels=load(self.directory/f'{log}.targets.pkl')[i]
        fx,fr=resample(ts,labels,np.arange(1,65)*100000)
        self.note(True)
        return dict(clip_id=token,t0_us=0,requested_t0_us=0,tokenized_data=data,ego_history_xyz=xyz,ego_history_rot=rot,ego_future_xyz=fx,ego_future_rot=fr)
