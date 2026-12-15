"""Executable, single-world policy for a native closed-loop test of history acquisition."""

import argparse
import atexit
from collections import deque
from hashlib import sha256
from io import BytesIO
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import perf_counter
import traceback

import joblib
import numpy as np

from feedback_data import TASK, save_arrays, save_json

ROOT=TASK/"results/motion-runtime"
PROTOCOLS={"static","history","threshold","random"}
_SERVER=None


def train_bundle(path,expert_name):
    from motion_head import fit_head
    from motion_observed import collect
    from motion_price import model, source_crossfit, subset
    d=collect("constant","lean_vla")
    train=subset(d,d["fold"]<3)
    calibration=subset(d,d["fold"]==3)
    adv=train["r"][:,:,1]-train["r"][:,:,0]
    static=model(train["static"],adv.mean(1))
    xx=train["temporal"]
    if expert_name=="learned":
        temporal=model(xx.reshape(-1,xx.shape[-1]),adv.ravel())
    else:
        temporal=fit_head(xx,adv,expert_name)
    _,hh=source_crossfit(train,expert_name)
    capability=model(train["static"],((2*hh-1)*adv).mean(1))
    prices=(capability.predict(calibration["static"])-np.abs(static.predict(calibration["static"])))/2
    threshold=float(np.quantile(prices,0.5))
    bundle={"static":static,"history":temporal,"capability":capability,"threshold":threshold,
            "expert":expert_name,"channels":"lean_vla","quota":4,"decisions":8,
            "static_width":train["static"].shape[-1],"history_width":xx.shape[-1]}
    path=path.resolve()
    if not path.is_relative_to(TASK):raise ValueError("Bundle outside the research task")
    path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(bundle,path)
    save_json(path.with_suffix(".json"),{**{k:v for k,v in bundle.items() if k not in ("static","history","capability")},
        "training_folds":[0,1,2],"threshold_fold":3,"deployment_fold":4,
        "training_groups":sorted(set(train["group"])),"calibration_groups":sorted(set(calibration["group"])),
        "training_cases":len(train["id"]),"calibration_cases":len(calibration["id"]),
        "sha256":sha256(path.read_bytes()).hexdigest()})


def public_static(rgb,ego,detector,intrinsics):
    from PIL import Image
    from world_rgb_tracker import detect,focal_vehicle
    frame=Image.fromarray(np.asarray(rgb["CAM_FRONT"],dtype=np.uint8))
    stream=BytesIO()
    frame.save(stream,format="PNG",compress_level=1)
    row=detect(detector,stream.getvalue(),TASK/"results/world-ssdlite")
    box=focal_vehicle(row,intrinsics)
    if box is None:
        visual=np.array([0,35,0,0,0,0],dtype=float)
    else:
        angle=float(intrinsics["fovx"])
        angle=angle if angle<np.pi else np.deg2rad(angle)
        fx=intrinsics["W"]/(2*np.tan(angle/2))
        distance=float(np.clip(1.8*fx/max(1.,box[2]-box[0]),0,80))
        visual=np.r_[1,distance,(box[0]+box[2])/1600,(box[1]+box[3])/900,
                     (box[2]-box[0])/800,(box[3]-box[1])/450]
    past=ego["history_4hz"]
    if len(past)<7 or abs(past[-1]["timestamp"]-ego["timestamp"])>1e-7:
        raise ValueError("Online policy needs seven real elapsed 4 Hz ego states including the current state")
    motion=np.r_[ego["ego_velo"],ego["ego_steer"],ego["accelerate"],[past[-1-i]["ego_velo"] for i in (2,4,6)]]
    return np.r_[motion,visual],row["rgb_id"]


class PolicyWorker:
    def __init__(self,bundle_path):
        from world_rgb_tracker import load_model
        self.bundle=joblib.load(bundle_path)
        self.detector=load_model(1,"ssdlite")
        self.qwen=None

    def reset(self,protocol,case,world,history):
        if protocol not in PROTOCOLS:raise ValueError(protocol)
        self.protocol=protocol
        self.case_id=str(case["id"])
        # The rig intrinsics and vehicle states are deployment inputs. World has no semantic use.
        self.intrinsics=case["front_intrinsics"]
        self.history=deque(maxlen=4)
        for row in history:
            self.history.append((float(row["timestamp_s"]),row["rgb"]))
        if len(self.history)!=4:raise ValueError("Native Qwen requires four exposure slots")
        times=np.array([row[0] for row in self.history])
        if not np.allclose(np.diff(times),.5,atol=1e-7):raise ValueError("Wrong initial camera clock")
        self.n_calls=0
        self.last_step=-1
        ordering=sorted(range(8),key=lambda j:sha256(f"motion-random-421:{self.case_id}:{j}".encode()).digest())
        self.schedule=set(ordering[:4])

    def video_features(self,ego):
        from qwen_runtime import PreparedScene,QwenPilot,WEIGHTS,input_signature
        from hugsim_actor import History
        from motion_observed import plan_summary,project_vla
        import torch
        if self.qwen is None:self.qwen=QwenPilot("rl")
        hist=History()
        for obs in ego["history_4hz"][-8:-1]:
            box=obs["ego_box"]
            hist.motion.append((round(obs["timestamp"]*1e6),box[0],box[1],box[6],obs["ego_velo"],obs["accelerate"]))
        for ts,rgbs in list(self.history)[:-1]:
            for cam,im in rgbs.items():
                if cam in hist.images:hist.images[cam].append((round(ts*1e6),im))
        scene=hist.scene(self.history[-1][1],ego)
        cpu=self.qwen.policy.prepare(scene)
        digest=input_signature(cpu)
        seed=20261121+round(ego["timestamp"]/.25)
        binding=sha256((WEIGHTS/"manifest.json").read_bytes()+Path(__file__).read_bytes()+
                       b"RL:greedy:last-h-post:BF16:published10:single").hexdigest()[:20]
        path=ROOT/"qwen-cache"/binding/f"{digest}-{seed}.npz"
        if path.exists():
            with np.load(path) as f:return f["vla"],True,digest
        inputs={k:v.to(self.qwen.model.device) if torch.is_tensor(v) else v for k,v in cpu.items()}
        prepared=PreparedScene(inputs,{},digest)
        turn=self.qwen.generate(prepared,locations=((-1,"last"),))
        (_,payload),=turn.vectors.items()
        hidden=payload["h_post_block"].float().detach().cpu().numpy()
        action,=self.qwen.plan_batch(prepared,turn,[seed],head="rl")
        feature=np.r_[plan_summary(action),project_vla(hidden)]
        save_arrays(path,vla=feature,seed=np.asarray(seed),input_hash=np.asarray(digest))
        return feature,False,digest

    def decision(self,step,rgb,ego):
        if step!=self.last_step+1 or not 0<=step<8:raise ValueError("Unexpected decision index")
        self.last_step=step
        now=float(ego["timestamp"])
        if step==0:
            if abs(now-self.history[-1][0])>1e-7 or any(
                not np.array_equal(rgb[cam],self.history[-1][1][cam]) for cam in self.history[-1][1]):
                raise ValueError("Initial decision differs from the rendered history")
        else:
            if abs(now-self.history[-1][0]-.5)>1e-7:raise ValueError("Wrong replan frequency")
            self.history.append((now,rgb))
        started=perf_counter()
        x,frame_id=public_static(rgb,ego,self.detector,self.intrinsics)
        B=self.bundle
        if x.shape!=(B["static_width"],):raise ValueError("Static feature width mismatch")
        static=float(B["static"].predict(x[None])[0])
        cap=float(B["capability"].predict(x[None])[0])
        price=(cap-abs(static))/2
        remaining=B["quota"]-self.n_calls
        query=self.protocol=="history" or (self.protocol=="random" and step in self.schedule)
        if self.protocol=="threshold":
            query=remaining>0 and (price>B["threshold"] or B["decisions"]-step<=remaining)
        gate_seconds=perf_counter()-started
        key=None
        cached=False
        advantage=static
        if query:
            feat,cached,key=self.video_features(ego)
            value=np.r_[x,feat]
            if value.shape!=(B["history_width"],):raise ValueError("History feature width mismatch")
            advantage=float(B["history"].predict(value[None])[0])
            self.n_calls+=1
        return {"action":"yield" if advantage>0 else "proceed","history_called":bool(query),
                "cache_hit":cached,"current_rgb_id":frame_id,"qwen_input_hash":key,
                "default_advantage":static,"history_price":price,"final_advantage":advantage,
                "quota_calls_used":self.n_calls,"gate_seconds_actual":gate_seconds,
                "total_seconds_actual":perf_counter()-started}


class MotionRuntimePolicy:
    """A resident Qwen-venv worker, shared between sequential experiment arms in this process."""
    def __init__(self,protocol,bundle_path):
        global _SERVER
        self.protocol=protocol
        key=str(Path(bundle_path).resolve())
        if _SERVER is not None and _SERVER["bundle"]!=key:
            raise ValueError("A different bundle is active in this worker")
        if _SERVER is None:
            parent,child=socket.socketpair()
            pipe=Connection(parent.detach())
            log=ROOT/"worker-logs"
            log.mkdir(parents=True,exist_ok=True)
            path=log/f"worker-{os.getpid()}.log"
            env=dict(os.environ)
            env["PYTHONDONTWRITEBYTECODE"]="1"
            with child,path.open("a") as stream:
                process=subprocess.Popen(["bash",TASK/"src/qwen_run.sh",Path(__file__).resolve(),
                    "worker","--fd",str(child.fileno()),"--bundle",key],
                    pass_fds=(child.fileno(),),env=env,stdout=stream,stderr=subprocess.STDOUT)
            _SERVER={"bundle":key,"pipe":pipe,"process":process}
            if not pipe.poll(240):raise TimeoutError(f"Policy startup timed out, see {path}")
            msg=pipe.recv()
            if not msg.get("ok"):raise RuntimeError(msg)
            atexit.register(close_server)

    def rpc(self,*args):
        pipe=_SERVER["pipe"]
        pipe.send(args)
        if not pipe.poll(360):raise TimeoutError("Vision policy request timed out")
        response=pipe.recv()
        if not response["ok"]:raise RuntimeError(response["error"])
        return response.get("value")

    def reset(self,case,world,initial_rgb_history):
        return self.rpc("reset",self.protocol,case,world,initial_rgb_history)

    def decision(self,step,rgb,ego):
        return self.rpc("decision",step,rgb,ego)


def close_server():
    global _SERVER
    if _SERVER is not None:
        try:_SERVER["pipe"].send(("quit",))
        except (BrokenPipeError,EOFError,OSError):pass
        _SERVER["pipe"].close()
        try:_SERVER["process"].wait(timeout=15)
        except subprocess.TimeoutExpired:_SERVER["process"].terminate()
        _SERVER=None


def serve(fd,bundle):
    with Connection(fd) as pipe:
        try:
            policy=PolicyWorker(bundle)
            pipe.send({"ok":True})
            while True:
                kind,*args=pipe.recv()
                if kind=="quit":return
                if kind not in ("decision","reset"):raise ValueError(kind)
                value=getattr(policy,kind)(*args)
                pipe.send({"ok":True,"value":value})
        except EOFError:return
        except Exception:
            pipe.send({"ok":False,"error":traceback.format_exc()})
            raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("train","worker"))
    p.add_argument("--bundle",type=Path,default=ROOT/"policy.joblib")
    p.add_argument("--expert",choices=("learned","point_logistic","paired_logistic"),default="learned")
    p.add_argument("--fd",type=int)
    args=p.parse_args()
    if args.stage=="train":train_bundle(args.bundle,args.expert)
    else:serve(args.fd,args.bundle)
