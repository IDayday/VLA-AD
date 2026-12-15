"""Reuse per-frame GA visual outputs. Never share history between rollouts."""
from types import SimpleNamespace

import numpy as np
import torch
from input_fast import InterpolationMode, smart_resize, resize, normalize_image_patches
import navsim_data as nav

# The GA SDK processes still images in camera-major order. Time and camera
# embeddings enter the language model, after the independent image encoders.
LAYOUT = [(cam,slot) for cam in nav.RAW
          for slot in ((0,1,2,2,3) if cam in (1,6) else (1,2,3))]
NEW = [i for i,(_,slot) in enumerate(LAYOUT) if slot==3]

class History:
    def __init__(self,actor,bounds,options):
        self.bounds=bounds
        self.options=options
        self.processor=actor.processor
        self.im=actor.processor.processor.image_processor
        self.templates={}
        self.sessions={}
        vlm=actor.model.edge.vlm.model
        self.original=vlm.get_image_features
        vlm.get_image_features=self.encode

    def reset(self,sid):
        self.sessions.pop(sid,None)

    def __call__(self,images,sid,times,views,history,command):
        if len(times)!=4 or not all(a<b for a,b in zip(times,times[1:])):
            raise ValueError('invalid GA history timestamps')
        self.sid=sid
        self.keys=[(times[slot],cam) for cam,slot in LAYOUT]
        previous=self.sessions.get(sid,{})
        self.incremental=bool(previous) and all(key in previous for i,key in enumerate(self.keys) if i not in NEW)
        im=self.im
        if self.incremental:
            decoded={}
            frames=[]
            for cam in nav.RAW:
                pixels=nav.image_at(images,views[-1],cam,False,decoded)
                frame=torch.from_numpy(pixels).permute(2,0,1)
                shape=smart_resize(*frame.shape[-2:],factor=im.patch_size*im.merge_size,
                                   min_pixels=self.bounds[cam][0],max_pixels=self.bounds[cam][1])
                frames.append(resize(frame,shape,interpolation=InterpolationMode.BICUBIC).contiguous())
            packed=im(images=frames,do_resize=False,do_rescale=False,do_normalize=False,return_tensors='pt')
            sizes=tuple(map(tuple,packed['image_grid_thw'].tolist()))
            template=self.templates.get((command,sizes))
            if template is not None:
                tokens=dict(template)
                tokens['pixel_values']=normalize_image_patches(packed['pixel_values'],im)
                xyz,rot=nav.resample(np.arange(-3,1)*500000,history,np.arange(-19,1)*100000)
                return xyz,rot,tokens
        # First decision and any change in prompt or image geometry use the full SDK.
        self.incremental=False
        sample=nav.observation(images,views,history,command,False,self.bounds)
        tokens=self.processor.preprocess(sample,**self.options)
        grid=tokens['image_grid_thw']
        if len(grid)!=len(LAYOUT):raise ValueError('unexpected GA camera packing')
        sizes=tuple(map(tuple,grid[NEW].tolist()))
        self.templates[command,sizes]={k:v for k,v in tokens.items() if k!='pixel_values'}
        return sample['ego_history_xyz'],sample['ego_history_rot'],tokens

    def encode(self,pixel_values,grid):
        if self.incremental:
            features=self.sessions[self.sid]
            fresh=self.original(pixel_values,grid[NEW]).pooler_output
            if len(fresh)!=len(NEW):raise ValueError('short GA vision output')
            features.update(zip((self.keys[i] for i in NEW),fresh,strict=True))
            ordered=tuple(features[k] for k in self.keys)
        else:
            ordered=self.original(pixel_values,grid).pooler_output
        self.sessions[self.sid]=dict(zip(self.keys,ordered,strict=True))
        return SimpleNamespace(pooler_output=ordered)
