"""Map a fixed F-theta target rig to available Brown-model source cameras."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt

RIG=json.loads((Path(__file__).parent/'native-profile.json').read_text())['cameras']

@lru_cache(maxsize=8)
def native_maps(height,width,params,name):
    c=RIG[name];cw,ch=c['resolution']
    y,x=np.indices((height,width),dtype=np.float32)
    cx,cy=c['principal_point']
    dx=(x+.5)*(cw/width)-.5-cx;dy=(y+.5)*(ch/height)-.5-cy
    scale,d,e=c['linear_cde']
    # [u-cx,v-cy] = [[c,d],[e,1]] @ radial_image_coordinates.
    px=(dx-d*dy)/(scale-d*e);py=dy-e*px
    radius=np.hypot(px,py)
    if c['reference_poly']=='ANGLE_TO_PIXELDIST':
        angles=np.linspace(0,c['max_angle'],32768,dtype=np.float64)
        radii=np.polynomial.polynomial.polyval(angles,c['angle_to_pixeldist_poly'])
        if np.any(np.diff(radii)<=0):raise ValueError('Non-monotonic reference lens polynomial')
        angle=np.interp(radius,radii,angles).astype(np.float32)
        aperture=radius<=radii[-1]
    elif c['reference_poly']=='PIXELDIST_TO_ANGLE':
        angle=np.polynomial.polynomial.polyval(radius,np.array(c['pixeldist_to_angle_poly'],np.float32))
        aperture=angle<=c['max_angle']
    else:raise ValueError(c['reference_poly'])
    sin_over_r=np.divide(np.sin(angle),radius,out=np.zeros_like(radius),where=radius>0)
    rays=np.stack((px*sin_over_r,py*sin_over_r,np.cos(angle)),axis=-1)
    rt=np.array(c['transform'],np.float32)[:3,:3]
    best=np.full_like(x,-np.inf);mx=np.zeros_like(x);my=np.zeros_like(x);owner=np.zeros((height,width),np.uint8)
    for i,p in enumerate(params):
        k=np.array(p[:9],np.float32).reshape(3,3);rs=np.array(p[9:18],np.float32).reshape(3,3)
        k1,k2,p1,p2,k3=p[18:]
        q=rays@(rt.T@rs);z=q[:,:,2];den=np.where(z>.2,z,1)
        a,b=q[:,:,0]/den,q[:,:,1]/den;rr=a*a+b*b
        radial=1+rr*(k1+rr*(k2+rr*k3))
        u=k[0,0]*(a*radial+2*p1*a*b+p2*(rr+2*a*a))+k[0,2]
        v=k[1,1]*(b*radial+p1*(rr+2*b*b)+2*p2*a*b)+k[1,2]
        ok=aperture&(z>.2)&(1+rr*(3*k1+rr*(5*k2+7*k3*rr))>0)&(u>=0)&(u<=width-1)&(v>=0)&(v<=height-1)&(z>best)
        mx[ok],my[ok],best[ok],owner[ok]=u[ok],v[ok],z[ok],i
    missing=~np.isfinite(best)
    if missing.all():raise ValueError('No source coverage')
    if missing.any():
        # Replicate the nearest measured boundary pixel only for unobservable rays.
        yy,xx=distance_transform_edt(missing,return_distances=False,return_indices=True)
        near=(yy[missing],xx[missing])
        for field in (mx,my,owner):field[missing]=field[near]
    return mx,my,owner
