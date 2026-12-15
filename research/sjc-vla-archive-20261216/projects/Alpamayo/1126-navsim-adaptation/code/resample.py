"""Sample model-native image slots using causal logged 10 Hz images or flow interpolation."""
from dataclasses import replace
from functools import lru_cache
from types import MethodType

import cv2
import numpy as np
import torch
from adapter import infer, Alpamayo2EdgeModel

cv2.setNumThreads(1)

@lru_cache(maxsize=2)
def grid(h,w):
    y,x=np.indices((h,w),dtype=np.float32)
    return np.stack((x,y),axis=-1)

def interpolate(images, offsets):
    times=np.array([f.timestamp_us for f in images])
    targets=times[-1]+np.array(offsets)
    flows={}
    frames=[]
    for t in targets:
        nearest=np.abs(times-t).argmin()
        if t<=times[0] or abs(times[nearest]-t)<=50_000:
            frames.append(images[nearest])
            continue
        right=int(np.searchsorted(times,t))
        a,b=images[right-1].image,images[right].image
        h,w=a.shape[:2]
        alpha=(t-times[right-1])/(times[right]-times[right-1])
        if right not in flows:
            small=(w//4,h//4)
            gray=[cv2.cvtColor(cv2.resize(im,small,interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY) for im in (a,b)]
            dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            def displacement(x,y):
                flow=cv2.resize(dis.calc(x,y,None),(w,h))
                return flow*np.array([w/small[0],h/small[1]],dtype=np.float32)
            flows[right]=displacement(*gray),displacement(*gray[::-1])
        fwd,back=flows[right]
        def warp(im,flow,factor):
            return cv2.remap(im,grid(h,w)-np.float32(factor)*flow,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        out=cv2.addWeighted(warp(a,fwd,alpha),1-alpha,warp(b,back,1-alpha),alpha,0)
        frames.append(infer.CameraFrame(int(t),out))
    return frames

def prepare(case,model,name,variant):
    obs=infer.observations(case,'edge-single',model.camera_ids)
    t0=obs['ego_pose_history'][-1].timestamp_us
    idx=case['frame_index']
    meta=infer.log(case['raw_path'])[idx]
    captures=[]
    sampled={}
    for cam,images in obs['camera_images'].items():
        offsets=((-300000,-200000,-100000,0) if name=='1.5' else
                 (model.FRONT_OFFSETS_US if 'camera_front_' in cam else model.OTHER_OFFSETS_US))
        if variant=='flow':
            selected=interpolate(images,offsets)
        else:
            view=infer.CAMERAS[cam]
            k=meta['cams'][view]['cam_intrinsic']
            crop=(float(k[0,0]),float(k[0,2]),float(k[1,2])) if 'tele' in cam else None
            selected=[]
            for offset in offsets:
                stamp,path=case['dense'][view][str(offset)]
                if stamp>t0:
                    raise ValueError('Future capture')
                selected.append(infer.CameraFrame(stamp,infer.rgb(path,crop)))
        sampled[cam]=[infer.CameraFrame(t0+o,f.image) for o,f in zip(offsets,selected,strict=True)]
        captures.extend(f.timestamp_us for f in selected)
    if name!='1.5':
        def edge_sample(self,pred,t0_us):
            prepared=Alpamayo2EdgeModel._prepare_sample(self,pred,t0_us)
            prepared['sample']['absolute_timestamps']=torch.tensor(captures,dtype=torch.int64)
            return prepared
        model._prepare_sample=MethodType(edge_sample,model)
    obs['camera_images']=sampled
    return obs
