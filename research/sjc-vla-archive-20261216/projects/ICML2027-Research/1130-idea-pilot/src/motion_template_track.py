"""Single-video, sub-box scale registration of the lead vehicle for a strong motion measurement."""

import argparse
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np

from feedback_data import TASK,save_json

OUT=TASK/"results/motion-template"
cv2.setNumThreads(1)


def image_pair(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255.
    sm=cv2.GaussianBlur(gray,(3,3),0)
    dx=cv2.Sobel(sm,cv2.CV_32F,1,0,ksize=3)
    dy=cv2.Sobel(sm,cv2.CV_32F,0,1,ksize=3)
    edge=np.clip(cv2.magnitude(dx,dy),0,1)
    return np.dstack((gray,edge*.7))


def registration(current,old,box,predicted):
    """Match present appearance at candidate scales; the second image is a past single-world exposure."""
    height,width=current.shape[:2]
    lo=np.asarray(box[:2],float);hi=np.asarray(box[2:4],float)
    size=np.maximum(hi-lo,1.)
    lo=np.maximum(np.rint(lo+size*[.12,.15]).astype(int),0)
    hi=np.minimum(np.rint(hi-size*[.12,.12]).astype(int),[width,height])
    template=current[lo[1]:hi[1],lo[0]:hi[0]]
    h,w=template.shape[:2]
    if h<6 or w<6:return 1.,0.,False
    b=np.asarray(predicted if predicted is not None else box,dtype=float)
    center=.5*(b[:2]+b[2:]);ds=np.maximum(b[2:]-b[:2],1.)
    # Box predictions constrain the correspondence search but do not determine the returned scale.
    nominal=np.clip(np.sqrt(np.prod(ds/size)),.36,2.9) if predicted is not None else 1.
    radius=np.maximum(22,ds*([.80,.75] if predicted is not None else [1.55,1.45]))
    rlo=np.maximum(np.floor(center-radius).astype(int),[0,0]);rhi=np.minimum(np.ceil(center+radius).astype(int),[width,height])
    region=old[rlo[1]:rhi[1],rlo[0]:rhi[0]]
    candidates=np.geomspace(max(.28,nominal*(.57 if predicted is not None else .35)),
                            min(3.5,nominal*(1.7 if predicted is not None else 2.6)),17)
    best=(-np.inf,1.,0.)
    def search(scales,best):
        for scale in scales:
            tw,th=np.rint([w*scale,h*scale]).astype(int)
            if tw<5 or th<5 or tw>region.shape[1] or th>region.shape[0]:continue
            patch=cv2.resize(template,(tw,th),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
            if np.std(patch[:,:,0])<.015:continue
            score=cv2.matchTemplate(region,patch,cv2.TM_CCOEFF_NORMED)
            _,highest,_,(px,py)=cv2.minMaxLoc(score)
            offset=(rlo+[px+tw/2,py+th/2]-center)/np.maximum(ds,10.)
            quality=highest-.035*min(np.linalg.norm(offset),2.)
            if quality>best[0]:best=(quality,.5*(tw/w+th/h),highest)
        return best
    best=search(candidates,best)
    if not np.isfinite(best[0]):return float(nominal),0.,False
    best=search(best[1]*np.exp(np.linspace(-.07,.07,7)),best)
    return float(best[1]),float(best[2]),bool(best[2]>.30)


def measure(rgb,track,intrinsics,displacement,times):
    default={"present":False,"scale":[1.,1.,1.,1.],"correlation":[0.,0.,0.],
             "valid":[False]*3,"width_depth":35.,"height_depth":35.,"plane_depth":35.,
             "longitudinal_ego_m":displacement.tolist(),"time_s":times.tolist()}
    if not track["found"]:return default
    current_box=np.array(track["focal_box"])
    scale=[];correlation=[];valid=[]
    frames=[image_pair(a) for a in rgb]
    for t in range(3):
        s,c,ok=registration(frames[-1],frames[t],current_box,track["track_boxes"][t])
        if not ok and track["track_boxes"][t] is not None:
            past=track["track_boxes"][t]
            s=np.clip((past[2]-past[0])/max(2.,current_box[2]-current_box[0]),.3,3.3)
        scale.append(s);correlation.append(c);valid.append(ok)
    fx=intrinsics["W"]/(2*np.tan(intrinsics["fovx"]/2));fy=intrinsics["H"]/(2*np.tan(intrinsics["fovy"]/2))
    width, height=current_box[2:]-current_box[:2]
    return {**default,"present":True,"scale":[*scale,1.],"correlation":correlation,"valid":valid,
            "width_depth":float(np.clip(1.8*fx/max(width,1),1,80)),
            "height_depth":float(np.clip(1.5*fy/max(height,1),1,80)),
            "plane_depth":float(np.clip(1.5*fy/max(2.,current_box[3]-intrinsics["cy"]),1,80))}


def case_record(c,root,detector):
    k=c["id"];target=OUT/detector/(k+".json")
    if target.is_file():return True
    tag="world-ssdlite" if detector=="ssdlite" else "world-rgb-tracker"
    p=TASK/"results"/tag/"motion"/(k+".json")
    folder=root/"rendered"/k
    if not p.is_file() or not (folder/"RENDER.json").is_file():return False
    rec=json.loads((folder/"RENDER.json").read_text())
    det=json.loads(p.read_text())["worlds"]
    exposures=rec["exposures"]
    timestamps=np.array([x["time_us"] for x in exposures]);times=(timestamps-timestamps[-1])/1e6
    if not np.array_equal(times,[-1.5,-1.,-.5,0.]):raise ValueError("Unexpected camera clock")
    # Read only actual camera intrinsics and measurements that the ego vehicle observes.
    intrinsics=exposures[-1]["cameras"]["CAM_FRONT"]["intrinsic"]
    xy=np.array([c["ego_states_prefix"][i]["ego_box"][:2] for i in c["exposure_steps"]])
    yaw=c["ego_states_prefix"][-1]["ego_box"][6]
    dx=(xy-xy[-1])@np.array([np.cos(yaw),np.sin(yaw)])
    rows={}
    with zipfile.ZipFile(folder/"frames.zip") as archive:
        for side in ("slow","fast"):
            rgb=[]
            for ts in timestamps:
                raw=archive.read(f"{side}/CAM_FRONT/{ts}.png")
                rgb.append(cv2.cvtColor(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB))
            rows[side]=measure(rgb,det[side]["track"],intrinsics,dx,times)
    save_json(target,{"id":k,"detector":detector,"worlds":rows})
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,action="append",required=True)
    p.add_argument("--detector",choices=("ssdlite","rcnn"),default="ssdlite")
    p.add_argument("--follow",action="store_true")
    a=p.parse_args()
    while True:
        if all(path.is_file() for path in a.manifest):
            rows=[(c,path.parent) for path in a.manifest for c in json.loads(path.read_text())["cases"]]
            done=sum(case_record(c,folder,a.detector) for c,folder in rows)
            print(a.detector,done,"/",len(rows),flush=True)
            if done==len(rows):break
        if not a.follow:break
        time.sleep(20)
