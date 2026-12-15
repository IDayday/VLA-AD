"""Six-view NAVSIM observations for NVIDIA's Edge SFT and generation processors."""
import json
from functools import lru_cache
from pathlib import Path
import pickle
import cv2
import numpy as np
from PIL import Image
import torch
from hydra.utils import instantiate
from native_lens import native_maps

cv2.setNumThreads(1)
VIEW_NAMES = ('camera_cross_left_120fov','camera_front_wide_120fov','camera_cross_right_120fov')
WIDE = (('CAM_L0','CAM_F0','CAM_L1'),('CAM_F0','CAM_L0','CAM_R0'),('CAM_R0','CAM_F0','CAM_R1'))
RAW = {0:'CAM_L0',1:'CAM_F0',2:'CAM_R0',3:'CAM_L2',5:'CAM_R2',6:'CAM_F0'}
COMMANDS = ('Turn left','Continue straight','Turn right','Continue straight')

@lru_cache(maxsize=12)
def load(path):
    with path.open('rb') as stream: return pickle.load(stream)

def resample(t, poses, targets):
    """Piecewise linear xy, sign-aligned normalized quaternion lerp, clamped ends."""
    ix=np.searchsorted(t,targets,side='right').clip(1,len(t)-1)
    alpha=((targets-t[ix-1])/(t[ix]-t[ix-1])).clip(0,1)[:,None]
    xy=(1-alpha)*poses[ix-1,:2]+alpha*poses[ix,:2]
    angles=poses[:,2].astype(np.float64)/2
    qs=np.stack([np.cos(angles),np.sin(angles)],axis=1)
    a,b=qs[ix-1],qs[ix]
    b=b*np.where((a*b).sum(axis=1,keepdims=True)<0,-1,1)
    q=(1-alpha)*a+alpha*b
    q/=np.linalg.norm(q,axis=1,keepdims=True)
    c=q[:,0]**2-q[:,1]**2; s=2*q[:,0]*q[:,1]
    xyz=np.zeros((len(targets),3),np.float32); xyz[:,:2]=xy
    rot=np.zeros((len(targets),3,3),np.float32)
    rot[:,0,0]=rot[:,1,1]=c; rot[:,1,0]=s; rot[:,0,1]=-s; rot[:,2,2]=1
    return torch.from_numpy(xyz)[None], torch.from_numpy(rot)[None]

def image_at(root, views, camera, wide, cache):
    def rgb(name):
        path=views[name][0]
        if path not in cache:
            with Image.open(Path(root)/path) as im: cache[path]=np.array(im.convert('RGB'))
        return cache[path]
    image=rgb(RAW[camera])
    if camera==6:
        height,width=image.shape[:2]
        k=np.asarray(views['CAM_F0'][1][:9]).reshape(3,3)
        w=round(2*k[0,0]*np.tan(np.deg2rad(15))); h=round(w*height/width)
        if not (0<w<=width and 0<h<=height): raise ValueError('Invalid tele crop')
        x=max(0,min(width-w,round(k[0,2]-w/2))); y=max(0,min(height-h,round(k[1,2]-h/2)))
        return np.array(Image.fromarray(image[y:y+h,x:x+w]).resize((width,height),Image.Resampling.BILINEAR))
    if not wide or camera not in (0,1,2): return image
    names=WIDE[camera]
    mx,my,owner=native_maps(*image.shape[:2],tuple(views[n][1] for n in names),VIEW_NAMES[camera])
    dst=np.empty_like(image)
    for j,n in enumerate(names):
        mask=owner==j
        columns=np.flatnonzero(mask.any(axis=0))
        if len(columns):
            span=slice(columns[0],columns[-1]+1)
            warped=cv2.remap(rgb(n),mx[:,span],my[:,span],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            np.copyto(dst[:,span],warped,where=mask[:,span,None])
    return dst

def observation(root, views, history, command, wide, bounds):
    images=[]; cameras=[]; stamps=[]; cache={}; prepared={}
    for camera in RAW:
        indices=(0,1,2,2,3) if camera in (1,6) else (1,2,3)
        for j in indices:
            key=camera,j
            if key not in prepared: prepared[key]=image_at(root,views[j],camera,wide,cache)
            images.append(prepared[key]); cameras.append(camera); stamps.append((j-3)*500000)
    xyz,rot=resample(np.arange(-3,1)*500000,history,np.arange(-19,1)*100000)
    return dict(image_frames=torch.from_numpy(np.stack(images)).permute(0,3,1,2)[:,None],camera_indices=torch.tensor(cameras),
                absolute_timestamps=torch.tensor(stamps),nav_text=[COMMANDS[command]],camera_pixel_bounds=bounds,
                ego_history_xyz=xyz,ego_history_rot=rot)

class NavsimDataset(torch.utils.data.Dataset):
    def __init__(self,index_dir,split,wide,model_config,preprocess,camera_pixel_bounds,limit=None):
        self.directory=Path(index_dir)
        self.rows=json.loads((self.directory/f'{split}.json').read_bytes())
        if limit: self.rows=self.rows[:limit]
        if not self.rows: raise ValueError(f'Empty {split} manifest')
        self.wide=wide
        self.bounds={int(k):tuple(v) for k,v in camera_pixel_bounds.items()}
        self.preprocess=instantiate(preprocess,_partial_=True)(model_config=model_config)
    def __len__(self): return len(self.rows)
    def __getitem__(self,position):
        token,log,i=self.rows[position]
        root,frames,inputs=load(self.directory/f'{log}.inputs.pkl')
        history,command=inputs[i]
        sample=observation(root,[frames[k] for k in range(i-3,i+1)],history,command,self.wide,self.bounds)
        times,labels=load(self.directory/f'{log}.targets.pkl')[i]
        sample['ego_future_xyz'],sample['ego_future_rot']=resample(times,labels,np.arange(1,65)*100000)
        data=self.preprocess(data=sample)
        return {'clip_id':token,'t0_us':0,'requested_t0_us':0,'tokenized_data':data,**{k:v for k,v in sample.items() if k.startswith('ego_')}}
