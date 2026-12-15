"""Strong RGB-only vehicle tracking baseline; the held-out simulator boxes never enter this code."""

import argparse
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,ssdlite320_mobilenet_v3_large
from torchvision.transforms.functional import pil_to_tensor
import yaml

from feedback_data import TASK, save_json

OUT = TASK/"results/world-rgb-tracker"
WEIGHT = TASK.parent/"assets/coco-detector/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
WORLDS = ("slow","fast")


def load_model(threads,architecture="fasterrcnn"):
    torch.set_num_threads(threads)
    if architecture=="ssdlite":
        model=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None,score_thresh=0.12)
        weight=WEIGHT.parent/"ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
    else:
        model=fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,box_score_thresh=0.12)
        weight=WEIGHT
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return model.eval()


def detect(model,data,output=OUT):
    im=Image.open(BytesIO(data)).convert("RGB")
    digest=sha256(im.tobytes()+str(im.size).encode()).hexdigest()
    path=output/"detections"/(digest+".json")
    if path.exists():
        return json.loads(path.read_text())
    x=pil_to_tensor(im).float().div_(255.0)
    start=time.monotonic()
    with torch.inference_mode():
        pred=model([x])[0]
    keep=np.isin(pred["labels"].numpy(),[3,6,8])
    result={"rgb_id":digest,"image_size":im.size,"boxes":pred["boxes"].numpy()[keep].tolist(),
            "scores":pred["scores"].numpy()[keep].tolist(),"labels":pred["labels"].numpy()[keep].tolist(),
            "seconds_uncached_cpu":time.monotonic()-start}
    save_json(path,result)
    return result


def focal_vehicle(row,intrinsic):
    box=np.asarray(row["boxes"],dtype=float).reshape(-1,4)
    if len(box)==0:
        return None
    widths=np.maximum(box[:,2]-box[:,0],1)
    centers=(box[:,2]+box[:,0])/2
    # A front-view physical corridor prior; an adjacent lead can still be selected.
    offset=(centers-intrinsic["cx"])/widths
    view_angle=np.abs(centers-intrinsic["cx"])/intrinsic["W"]
    valid=(np.abs(offset)<=1.25) & (view_angle<=0.16) & (np.asarray(row["scores"])>=0.2)
    if not valid.any():
        return None
    utility=np.log(widths)-2*np.abs(offset)-4*view_angle+0.35*np.log(np.maximum(row["scores"],1e-6))
    return box[np.where(valid,utility,-np.inf).argmax()]


def link(row,reference):
    box=np.asarray(row["boxes"],dtype=float).reshape(-1,4)
    if not len(box):
        return None
    centers=(box[:,:2]+box[:,2:])/2
    size=np.maximum(box[:,2:]-box[:,:2],1)
    ref_size=np.maximum(reference[2:]-reference[:2],1)
    ref_center=(reference[2:]+reference[:2])/2
    distance=np.linalg.norm((centers-ref_center)/ref_size,axis=1)+0.8*np.abs(np.log(size[:,0]/ref_size[0]))
    distance-=0.15*np.log(np.maximum(row["scores"],1e-6))
    idx=int(distance.argmin())
    return box[idx] if distance[idx]<2.0 else None


def track(detections,intrinsics,ego_speed):
    current=focal_vehicle(detections[-1],intrinsics)
    if current is None:
        return {"found":False,"focal_box":None,"track_boxes":[None]*4}
    boxes=[None,None,None,current]
    reference=current
    for t in (2,1,0):
        box=link(detections[t],reference)
        if box is not None:
            boxes[t]=box
            reference=box
    fx=intrinsics["W"]/(2*np.tan(np.deg2rad(intrinsics["fovx"])/2))
    z=np.array([np.nan if q is None else 1.8*fx/max(1.,q[2]-q[0]) for q in boxes])
    # Camera-to-ego longitudinal offset is unknown here; the benchmark driver remains causal.
    valid=np.isfinite(z)
    t=np.array([-1.5,-1.,-.5,0.])
    degree=min(2,int(valid.sum())-1)
    linear=0. if degree<1 else float(np.polyfit(t[valid],z[valid],1)[0])
    poly=np.polyfit(t[valid],z[valid],degree)
    recent=float(2*(z[-1]-z[-2])) if np.isfinite(z[-2]) else linear
    quad=0. if degree<1 else float(poly[-2])
    return {"found":True,"focal_box":current.tolist(),
            "track_boxes":[b.tolist() if b is not None else None for b in boxes],
            "depth_m":[None if not np.isfinite(zj) else float(zj) for zj in z],
            "speed_last2_mps":float(ego_speed+recent),"speed_linear_mps":float(ego_speed+linear),
            "speed_quadratic_mps":float(ego_speed+quad),"intrinsic_focal_px":float(fx)}


@lru_cache
def camera(path):
    return yaml.safe_load(Path(path).read_text())["cams"]["CAM_FRONT"]["intrinsics"]


def process(model,scopes,lookup,cases,output,motion_root=None):
    root=TASK/"inputs/world-motion" if motion_root is None else Path(motion_root)
    done=0
    for case in cases:
        archive=root/"rendered"/case["id"]/"frames.zip"
        if not archive.exists() or not (archive.parent/"RENDER.json").exists():
            continue
        destination=output/"motion"/(case["id"]+".json")
        if destination.exists():
            done+=1
            continue
        item=scopes[lookup[case["pair_id"]]["world_indices"][0]]
        intrinsics=camera(item["camera_cfg"])
        speed=case["ego_states_prefix"][-1]["ego_velo"]
        rows={}
        with zipfile.ZipFile(archive) as f:
            for w in WORLDS:
                paths=[p for p in f.namelist() if p.startswith(w+"/CAM_FRONT/") and p.endswith(".png")]
                paths.sort(key=lambda p:int(Path(p).stem))
                if len(paths)!=4:
                    raise ValueError(f"Expected four front exposures for {case['id']} {w}")
                images=[detect(model,f.read(p),output) for p in paths]
                rows[w]={"rgb_ids":[d["rgb_id"] for d in images],"track":track(images,intrinsics,speed)}
        if rows["slow"]["rgb_ids"][-1]!=rows["fast"]["rgb_ids"][-1]:
            raise ValueError("Current front pixels differ between worlds")
        save_json(destination,{"id":case["id"],"worlds":rows})
        done+=1
        if done%10==0: print("completed",done,"/",len(cases),flush=True)
    print("available",done,"/",len(cases),flush=True)
    return done


def run(args):
    scopes=json.loads((TASK/"inputs/world-pairs/worlds.json").read_text())
    lookup={p["pair_id"]:p for p in json.loads((TASK/"inputs/world-pairs/pairs.json").read_text())}
    cases=json.loads(args.manifest.read_text())["cases"]
    if args.both:
        cases+=json.loads((args.manifest.parent/"equal-endpoints.json").read_text())["cases"]
    output=OUT if args.arch=="fasterrcnn" else TASK/"results/world-ssdlite"
    model=load_model(args.threads,args.arch)
    while True:
        done=process(model,scopes,lookup,cases,output)
        if not args.follow or done==len(cases):
            break
        time.sleep(30)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=TASK/"inputs/world-motion/manifest.json")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--arch",choices=("ssdlite","fasterrcnn"),default="fasterrcnn")
    p.add_argument("--both",action="store_true")
    p.add_argument("--follow",action="store_true")
    run(p.parse_args())
