"""Cylindrical virtual cameras from calibrated, contemporaneous NAVSIM images."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from adapter import infer

cv2.setNumThreads(1)
FRONT = 'camera_front_wide_120fov'
LEFT = 'camera_cross_left_120fov'
RIGHT = 'camera_cross_right_120fov'
VIEWS = {
    FRONT: ('CAM_F0','CAM_L0','CAM_R0'),
    LEFT: ('CAM_L0','CAM_F0','CAM_L1'),
    RIGHT: ('CAM_R0','CAM_F0','CAM_R1'),
}

def calibration(view):
    fields = [np.asarray(view[key]).reshape(-1) for key in ('cam_intrinsic','sensor2lidar_rotation','distortion')]
    if [len(v) for v in fields] != [9,9,5]:
        raise ValueError('Expected 3×3 intrinsics, 3×3 rotation and five Brown coefficients')
    return tuple(np.concatenate(fields))

@lru_cache(maxsize=8)
def maps(height,width,params):
    y,x = np.indices((height,width),dtype=np.float32)
    target_k = np.array(params[0][:9],np.float32).reshape(3,3)
    target_r = np.array(params[0][9:18],np.float32).reshape(3,3)
    theta = np.deg2rad((x+0.5-width/2)*120/width)
    rays = np.stack((np.sin(theta),(y-target_k[1,2])/target_k[1,1],np.cos(theta)),axis=-1)
    best = np.full((height,width),-np.inf,dtype=np.float32)
    mx,my = np.zeros_like(best),np.zeros_like(best)
    owner = np.zeros((height,width),dtype=np.uint8)
    for i,p in enumerate(params):
        k=np.array(p[:9],np.float32).reshape(3,3)
        r=np.array(p[9:18],np.float32).reshape(3,3)
        k1,k2,p1,p2,k3=p[18:]
        cam=rays@(target_r.T@r)
        z=cam[:,:,2]
        # Ignore rays outside the forward hemisphere and keep invalid arithmetic bounded.
        denom=np.where(z>.2,z,1)
        a,b=cam[:,:,0]/denom,cam[:,:,1]/denom
        rr=a*a+b*b
        radial=1+rr*(k1+rr*(k2+rr*k3))
        u=k[0,0]*(a*radial+2*p1*a*b+p2*(rr+2*a*a))+k[0,2]
        v=k[1,1]*(b*radial+p1*(rr+2*b*b)+2*p2*a*b)+k[1,2]
        # Exclude the folded, nonphysical branch of the radial polynomial.
        monotone=(1+rr*(3*k1+rr*(5*k2+7*k3*rr)))>0
        valid=(z>.2)&monotone&(u>=0)&(u<=width-1)&(z>best)
        owner[valid]=i
        mx[valid],my[valid],best[valid]=u[valid],v[valid],z[valid]
    if np.any(~np.isfinite(best)):
        raise ValueError('Uncovered horizontal rays in calibrated mosaic')
    return mx,my,owner

def stitch(images,views,target,geometry):
    h,w=images[0].shape[:2]
    params=tuple(calibration(v) for v in views)
    if geometry=='native-ftheta':
        from native_lens import native_maps
        mx,my,owner=native_maps(h,w,params,target)
    else:
        mx,my,owner=maps(h,w,params)
    dst=np.empty_like(images[0])
    for i,image in enumerate(images):
        mask=owner==i
        columns=np.flatnonzero(mask.any(axis=0))
        if columns.size:
            span=slice(columns[0],columns[-1]+1)
            warped=cv2.remap(image,mx[:,span],my[:,span],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            np.copyto(dst[:,span],warped,where=mask[:,span,None])
    return dst

def apply_geometry(inputs,case,model,cfg):
    frames=infer.log(case['raw_path'])
    idx=case['frame_index']
    history=frames[idx-3:idx+1]
    if len(history)!=4 or history[-1]['token']!=case['token']:
        raise ValueError('Invalid official history window')
    cams=inputs['camera_images']
    # Read all sources from the original observations before replacing a virtual view.
    raw_slots={infer.CAMERAS[key]:cams[key] for key in (FRONT,LEFT,RIGHT)}
    for target in cfg['virtual_views']:
        names=VIEWS[target]
        sampled=[]
        for i,frame in enumerate(history):
            views=[frame['cams'][n] for n in names]
            images=[]
            for name,view in zip(names,views):
                if name in raw_slots:
                    captured=raw_slots[name][i]
                    if captured.timestamp_us!=int(frame['timestamp']):
                        raise ValueError('Time mismatch across physical cameras')
                    image=captured.image
                else:
                    image=infer.rgb(str(Path(case['sensor_root'])/view['data_path']),None)
                images.append(image)
            sampled.append(infer.CameraFrame(int(frame['timestamp']),stitch(images,views,target,cfg['geometry'])))
        cams[target]=sampled
