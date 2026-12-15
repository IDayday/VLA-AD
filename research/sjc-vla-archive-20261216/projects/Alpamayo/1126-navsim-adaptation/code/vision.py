"""Image-space approximations computed only from frames available at planning time."""
from functools import lru_cache

import cv2
import numpy as np

cv2.setNumThreads(1)

@lru_cache(maxsize=4)
def panorama_map(height,width,params):
    # Cylindrical horizontal view, retaining the measured vertical field of view.
    # Rotational stitching approximates distant scenery. No assumed scene depth.
    y,x=np.indices((height,width),dtype=np.float32)
    theta=np.deg2rad((x+0.5-width/2)*120/width)
    ks=[np.array(p[:9],np.float32).reshape(3,3) for p in params]
    rs=[np.array(p[9:],np.float32).reshape(3,3) for p in params]
    rays=np.stack((np.sin(theta),(y-ks[0][1,2])/ks[0][1,1],np.cos(theta)),axis=-1)
    mx=np.zeros_like(x)
    my=np.zeros_like(y)
    best=np.full_like(x,-np.inf)
    owner=np.zeros_like(x,dtype=np.uint8)
    for i,(k,r) in enumerate(zip(ks,rs)):
        local=rays @ (rs[0].T @ r)
        z=local[:,:,2]
        u=k[0,0]*local[:,:,0]/np.maximum(z,0.001)+k[0,2]
        v=k[1,1]*local[:,:,1]/np.maximum(z,0.001)+k[1,2]
        # Choose the most frontal covering view, then replicate only vertical borders.
        mask=(z>best)&(z>0)&(u>=0)&(u<=width-1)
        mx[mask], my[mask], best[mask], owner[mask]=u[mask],v[mask],z[mask],i
    if not np.isfinite(best).all():
        raise ValueError('Camera rig has gaps in the requested horizontal view')
    return mx,my,owner

def panorama(images,calib):
    h,w=images[0].shape[:2]
    params=tuple(tuple(np.concatenate((v['cam_intrinsic'].ravel(),v['sensor2lidar_rotation'].ravel()))) for v in calib)
    mx,my,owner=panorama_map(h,w,params)
    out=np.empty_like(images[0])
    for i,img in enumerate(images):
        mask=owner==i
        idx=np.flatnonzero(mask.any(axis=0))
        if len(idx):
            columns=slice(idx[0],idx[-1]+1)
            warped=cv2.remap(img,mx[:,columns],my[:,columns],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            np.copyto(out[:,columns],warped,where=mask[:,columns,None])
    return out
