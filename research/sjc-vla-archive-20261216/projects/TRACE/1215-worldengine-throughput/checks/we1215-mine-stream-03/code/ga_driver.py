"""GA model adapter, executed in the model's own interpreter."""
import io, sys, os, json, time, hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import navsim_data as nav
import input_fast
from planner import SimulatorPlanner, BOUNDS, OPTIONS

original_image_at=nav.image_at
def memory_image_at(root,views,camera,wide,cache):
    key=views[nav.RAW[camera]][0]
    if key not in cache:
        with Image.open(io.BytesIO(root[key])) as im:cache[key]=np.array(im.convert("RGB"))
    return original_image_at(None,views,camera,wide,cache)
nav.image_at=input_fast.image_at=memory_image_at

class Driver:
    cameras=tuple(dict.fromkeys(nav.RAW.values()))
    def __init__(self,name,seed):
        self.seed=seed
        torch.manual_seed(seed)
        choice=json.loads((Path(os.environ['GA'])/f'records/{name}-selected.json').read_bytes())
        ck=Path(choice['checkpoint'])
        with open(ck/'state.pt','rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=choice['checkpoint_sha256']:raise ValueError('GA checkpoint hash')
        self.info={k:choice[k] for k in ('model','epoch','checkpoint_sha256')}
        self.ec=name=='ga2-ec'
        cls=SimulatorPlanner
        if self.ec:
            import closed_policy
            root=Path(os.environ['WORLDENGINE_ROOT'])/'runtime'
            closed_policy.runtime=lambda v:sys.path.extend(str(root/n) for n in ('navsim2','common','deps','geometry'))
            cls=closed_policy.InertialPolicy
        self.actor=cls(ck)
        self.fast=input_fast.FastObservation(self.actor.processor,BOUNDS,OPTIONS)
        self.reuse=os.environ.get('WE_GA_REUSE')=='1'
        if self.reuse:
            from ga_frames import History
            self.fast=History(self.actor,BOUNDS,OPTIONS)
        self.previous={}
        self.caches={}
    def reset(self,sid):
        self.previous.pop(sid,None)
        self.caches.pop(sid,None)
        if self.reuse:self.fast.reset(sid)
    @torch.inference_mode()
    def plan(self,sid,frames):
        views=[]; images={}; poses=[]; times=[]
        for h in frames:
            t=h['timestamp']; times.append(t)
            for cam in self.cameras:images[t,cam]=h['images'][cam]
            views.append({c:((t,c),np.array(h['K'][c]).ravel()) for c in self.cameras})
            m=np.array(h['pose'])
            poses.append([m[0,3],m[1,3],np.arctan2(m[1,0],m[0,0])])
        pose=poses[-1]; local=np.array(poses)-pose
        c,s=np.cos(pose[2]),np.sin(pose[2])
        local[:,:2]=local[:,:2]@np.array([[c,-s],[s,c]])
        local[:,2]=np.arctan2(np.sin(local[:,2]),np.cos(local[:,2]))
        command=int(np.argmax(h['command']))
        if not np.isclose(np.sum(h['command']),1):raise ValueError('navigation command')
        from collections import OrderedDict
        if not self.reuse:self.fast.recent=self.caches.setdefault(sid,OrderedDict())
        xyz,rot,tokens=self.fast(images,sid,times,views,local.astype('float32'),command)
        item=dict(clip_id=sid,requested_t0_us=0,t0_us=0,tokenized_data=tokens,ego_history_xyz=xyz,ego_history_rot=rot)
        args=(item,h['motion'][:2],h['motion'][2:],command,self.seed)
        if self.ec:
            track,self.previous[sid]=self.actor.plan_for_session(*args,pose,t,self.previous.get(sid))
            return track
        return self.actor.predict(*args)
