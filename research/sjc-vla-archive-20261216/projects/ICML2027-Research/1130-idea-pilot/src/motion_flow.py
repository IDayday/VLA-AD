"""Estimate range-rate from actual single-video Farneback flow within an RGB detector track."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from feedback_data import TASK,save_json

ROOT=TASK/"results/world-vision/motion"


def affine_scale(field,box):
    h,w=field.shape[:2]
    b=np.asarray(box,dtype=float)*np.array([w/800,h/450,w/800,h/450])
    inset=(b[2:]-b[:2])*0.12
    lo=np.maximum(np.ceil(b[:2]+inset),0).astype(int)
    hi=np.minimum(np.floor(b[2:]-inset),[w-1,h-1]).astype(int)
    if min(hi-lo)<5:
        return 1.0,False
    u=np.linspace(lo[0],hi[0],min(17,hi[0]-lo[0]+1)).astype(int)
    v=np.linspace(lo[1],hi[1],min(17,hi[1]-lo[1]+1)).astype(int)
    xx,yy=np.meshgrid(u,v)
    points=np.stack((xx.ravel(),yy.ravel()),axis=1)
    flow=field[yy,xx].reshape(-1,2).astype(float)
    a=np.column_stack((points-points.mean(axis=0),np.ones(len(points))))
    weights=np.ones(len(points))
    for _ in range(3):
        ww=np.sqrt(weights)[:,None]
        coeff=np.linalg.lstsq(ww*a,ww*flow,rcond=None)[0]
        error=np.linalg.norm(flow-a@coeff,axis=1)
        threshold=max(0.15,2*np.median(error))
        weights=np.minimum(1.,threshold/np.maximum(error,1e-7))
    jac=np.eye(2)+coeff[:2].T
    det=float(np.linalg.det(jac))
    return (float(np.sqrt(det)),True) if 0.36<det<3.24 else (1.0,False)


def one(case,detector):
    name=case["id"]
    target=TASK/f"results/motion-flow-{detector}"/(name+".json")
    if target.exists():return True
    det_dir="world-rgb-tracker" if detector=="rcnn" else "world-ssdlite"
    det=TASK/f"results/{det_dir}/motion"/(name+".json")
    files=[ROOT/"single-world-flow"/(name+"-"+side+".npz") for side in ("slow","fast")]
    # The per-case audit is the producer's completion receipt for both flow files.
    receipt=ROOT/"offline-audit"/(name+".json")
    if not receipt.is_file() or not det.is_file() or not all(p.is_file() for p in files):return False
    tracks=json.loads(det.read_text())["worlds"]
    ego=case["ego_states_prefix"][-1]["ego_velo"]
    result={}
    for side,p in zip(("slow","fast"),files,strict=True):
        t=tracks[side]["track"]
        estimates=[]
        scales=[]
        reliability=[]
        with np.load(p) as f: fields=f["flow_px"]
        for k,field in enumerate(fields):
            boxes=t["track_boxes"]
            if t["found"] and boxes[k] is not None and t["depth_m"][k+1] is not None:
                scale,ok=affine_scale(field,boxes[k])
                est=ego+2*t["depth_m"][k+1]*(1-scale)
            else:
                scale,ok,est=1.,False,ego
            estimates.append(float(np.clip(est,-12,24)))
            scales.append(scale)
            reliability.append(ok)
        # Most recent interval midpoint extrapolated to the decision time.
        local=1.5*estimates[-1]-.5*estimates[-2] if all(reliability[-2:]) else estimates[-1]
        result[side]={"scale":scales,"valid":reliability,"speed_estimates_mps":estimates,
                      "terminal_speed_mps":float(np.clip(local,-12,24))}
    save_json(target,{"id":name,"detector":detector,"worlds":result})
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--detector",choices=("rcnn","ssdlite"),required=True)
    p.add_argument("--follow",action="store_true")
    args=p.parse_args()
    cases=[]
    for f in ("manifest.json","equal-endpoints.json"):
        cases+=json.loads((TASK/"inputs/world-motion"/f).read_text())["cases"]
    while True:
        done=sum(one(c,args.detector) for c in cases)
        print(args.detector,done,"/",len(cases),flush=True)
        if done==len(cases) or not args.follow:break
        time.sleep(30)
