"""Three-camera optical-flow features computed within one observable video at a time."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter
import zipfile

import cv2
import numpy as np

TASK=Path(__file__).resolve().parents[1]
ROOT=TASK/"inputs/world-motion"
OUT=TASK/"results/motion-factor"
CAMERAS=("CAM_FRONT","CAM_FRONT_LEFT","CAM_FRONT_RIGHT")
FILES={"constant":"manifest.json","endpoints":"equal-endpoints.json","late":"late-ramp.json"}


def frames(archive,side,camera):
    matches=sorted((p for p in archive.namelist() if p.startswith(f"{side}/{camera}/") and p.endswith(".png")),
                   key=lambda p:int(Path(p).stem))
    if len(matches)!=4:raise ValueError((side,camera,len(matches)))
    output=[]
    for p in matches:
        gray=cv2.imdecode(np.frombuffer(archive.read(p),np.uint8),cv2.IMREAD_GRAYSCALE)
        output.append(cv2.resize(gray,(192,108),interpolation=cv2.INTER_AREA))
    return output


def one_camera(images):
    features=[]
    for old,new in zip(images[:-1],images[1:]):
        flow=cv2.calcOpticalFlowFarneback(old,new,None,.5,3,15,3,5,1.2,0)
        div=np.gradient(flow[:,:,0],axis=1)+np.gradient(flow[:,:,1],axis=0)
        for rr in range(3):
            for cc in range(4):
                rows=slice(rr*36,(rr+1)*36);cols=slice(cc*48,(cc+1)*48)
                local=flow[rows,cols]
                features.extend([*np.median(local,axis=(0,1)),np.quantile(np.linalg.norm(local,axis=2),.8),
                                 np.quantile(div[rows,cols],.8)])
    return features


def compute(case):
    base=TASK/"inputs/world-late-ramp" if case["id"].endswith("-late-ramp") else ROOT
    path=base/"rendered"/case["id"]
    target=OUT/"single-world-flow"/(case["id"]+".npz")
    if target.is_file():return True
    if not (path/"RENDER.json").is_file():return False
    render=json.loads((path/"RENDER.json").read_text())
    if not render["current_rgb_exact"]:raise ValueError("Current view inequality")
    timing=[];features=[]
    with zipfile.ZipFile(path/"frames.zip") as archive:
        cameras={p.split("/")[1] for p in archive.namelist() if p.endswith(".png")}
        # Native HUGSIM reports CAM_FRONT_LEFT/CAM_FRONT_RIGHT or different vendor camera names.
        ordered=sorted(cameras,key=lambda k:(k!="CAM_FRONT",k))
        if len(ordered)!=3 or ordered[0]!="CAM_FRONT":raise ValueError(ordered)
        for world in ("slow","fast"):
            start=perf_counter()
            features.append([one_camera(frames(archive,world,cam)) for cam in ordered])
            timing.append(perf_counter()-start)
    target.parent.mkdir(exist_ok=True,parents=True)
    temp=target.with_suffix(".part")
    with temp.open("wb") as f:np.savez_compressed(f,features=np.asarray(features,dtype=np.float32),seconds=timing,
            source_frames=render["frames_sha256"],cameras=np.asarray(ordered),world=np.asarray(["slow","fast"]))
    temp.replace(target)
    return True


def run(args):
    if args.profile=="late" and not (OUT/"frozen.json").is_file():raise RuntimeError("New domain remains sealed")
    base=TASK/"inputs/world-late-ramp" if args.profile=="late" else ROOT
    manifest=json.loads((base/FILES[args.profile]).read_text())
    cases=manifest["cases"]
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        ready=sum(pool.map(compute,cases))
    print(args.profile,ready,len(cases),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile",choices=FILES)
    p.add_argument("--workers",type=int,default=3)
    run(p.parse_args())
