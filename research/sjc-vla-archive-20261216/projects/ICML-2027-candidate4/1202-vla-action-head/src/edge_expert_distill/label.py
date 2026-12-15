"""Generate and bind source-only native G2 trajectories on the reviewed 5,120-scene fit roster."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import numpy as np
T=Path(__file__).resolve().parents[2]
OUT=T/"runtime/edge-expert-distill"
TRAIN=T/"runtime/edge_backbone/sft-g2-formal-priority-plans/TRAIN"
ACTIONS=T/"runtime/edge-full-support/fit/sft-g2/winner-271011"
SRC=T/"runtime/edge-full-controls/source-v1"
REG=T/"research/edge-expert-conditioned-labels.md"
SEED=20261122
def sha(p):
    with p.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(f".{os.getpid()}.part")
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n");temp.replace(p)
def arrays(p,**kw):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as h:np.savez(h,**kw)
    tmp.replace(p)
def plan():
    src=read(SRC/"complete.json"); field=lambda k:np.load(SRC/(k+".npy"),mmap_mode="r")
    for k in ("token.npy","fit-rows.npy","teacher.npy"):
        if sha(SRC/k)!=src["files_sha256"][k]:raise ValueError("Source split or DrivoR teacher changed")
    all_a=field("token")[field("fit-rows")].astype(str);lookup={k:i for i,k in enumerate(all_a)}
    if len(all_a)!=72075:raise ValueError("Need full A row identity")
    af=ACTIONS/"actions.npz"
    if sha(af)!=read(ACTIONS/"complete.json")["actions_sha256"]:raise ValueError("Different primary source")
    with np.load(af) as d:roster=d["tokens"].astype(str)
    if len(roster)!=5120 or len(set(roster))!=5120 or not set(roster)<=set(all_a):raise ValueError("Expected original source-A fit only")
    want=set(roster);found={};dataset=read(TRAIN/"plan.json")
    for item in dataset["chunks"]:
        sub=TRAIN/(item["name"]+".json")
        if sha(sub)!=item["sha256"]:raise ValueError("Archived physical observation plan changed")
        for row in read(sub):
            if row["token"] in want:found[row["token"]]=dict(row,a_index=lookup[row["token"]])
    if set(found)!=want:raise ValueError("Missing actual source frames")
    rows=sorted(found.values(),key=lambda x:(x["raw_path"],x["frame_index"]));out=OUT/"source-roster.json";write(out,rows)
    write(OUT/"roster-verified.json",dict(rows=len(rows),source_fit=sha(ACTIONS/"complete.json"),upstream_input_plan=sha(TRAIN/"plan.json"),
          source_hash=sha(SRC/"complete.json"),registered=sha(REG),roster=sha(out),teacher_seed=SEED))

def worker(rank,count,small):
    import torch
    if torch.cuda.device_count()!=1:raise ValueError("Need one bound PPU per inference process")
    sys.path.insert(0,str(T/"src/edge_backbone"))
    from sft import SFTFeatures
    from sft_contract import sft_identity
    bound=read(OUT/"roster-verified.json")
    if bound["roster"]!=sha(OUT/"source-roster.json"):raise ValueError("Source roster changed")
    rows=read(OUT/"source-roster.json")
    if small:rows=[rows[0],rows[len(rows)//2]]
    torch.set_num_threads(1);agent=SFTFeatures()
    base=sft_identity();dest=OUT/("smoke" if small else "capture")
    if not small and (not os.environ.get("COMPUTE_POOL_TASK") or socket.gethostname() not in ("dlc1y655hnd6ohva-master-0","dlch36bkb1sl1c3u-master-0")):
        raise ValueError("Formal expert extraction must use an assigned DLC node")
    tokens=[];paths=[];coords=[];ids=[]
    with torch.inference_mode():
        for i in range(rank,len(rows),count):
            row=rows[i]
            packed,camera,offset=agent.prepare(row)
            if len(camera)!=22 or int(np.max(offset))!=0 or set(packed)!={"tokenized_data","ego_history_xyz","ego_history_rot"}:raise ValueError("Noncausal or incomplete source observation")
            def predict():
                inp={**packed,"tokenized_data":dict(packed["tokenized_data"])}
                data=agent.driver._helper.to_device(inp,agent.device)
                torch.manual_seed(SEED)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    xyz,rot,_=agent.model.sample_trajectories_from_data(data=data,num_traj_sets=1,num_traj_samples=1)
                if xyz.shape!=(1,1,1,64,3):raise ValueError("Unexpected native horizon")
                xy=xyz[0,0,0,4:40:5,:2].float().cpu().numpy();r=rot[0,0,0,4:40:5].float().cpu().numpy()
                return np.column_stack((xy,np.arctan2(r[:,1,0],r[:,0,0])))
            p=predict()
            if p.shape!=(8,3) or not np.isfinite(p).all():raise ValueError("Nonfinite native plan")
            if small and not np.array_equal(p,predict()):raise ValueError("Native source prediction is not reproducible with locked seed")
            tokens.append(row["token"]);coords.append(p);ids.append(row["a_index"]);paths.append(i)
    save=dest/f"rank-{rank:02}.npz";arrays(save,tokens=np.array(tokens),indices=np.array(paths),a_indices=np.array(ids),expert=np.stack(coords))
    write(save.with_suffix(".json"),dict(rows=len(tokens),output=sha(save),source=bound["roster"],checkpoint=base["checkpoint"],
          native_weight=next(v["sha256"] for k,v in base["files"].items() if k.endswith("/model.safetensors")),
          uuid=str(torch.cuda.get_device_properties(0).uuid),seed=SEED,source_only=True))

def launch(small):
    ids=os.getenv("CUDA_VISIBLE_DEVICES","0").split(",");n=1 if small else 16
    if len(set(ids))!=n:raise ValueError("Wrong visible device binding")
    root=OUT/("smoke" if small else "capture");root.mkdir(exist_ok=True,parents=True)
    def process(j):
        log=root/f"rank-{j:02}.log"
        with log.open("a") as f:subprocess.run([sys.executable,"-Bu",__file__,"worker","--rank",str(j),"--count",str(n)]+(["--small"] if small else []),
              env=dict(os.environ,CUDA_VISIBLE_DEVICES=ids[j]),stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(n) as pool:list(pool.map(process,range(n)))
    uu=[];merged=[];checks=[]
    for j in range(n):
        p=root/f"rank-{j:02}.npz";d=read(p.with_suffix(".json"));uu.append(d["uuid"])
        if sha(p)!=d["output"] or d["seed"]!=SEED:raise ValueError("Invalid native extraction receipt")
        checks.append(sha(p.with_suffix(".json")))
        with np.load(p) as a:merged.extend(zip(a["tokens"].astype(str),a["a_indices"],a["expert"],strict=True))
    if len(set(uu))!=n or len(merged)!=(2 if small else 5120) or len({t for t,_,_ in merged})!=len(merged):raise ValueError("Incomplete native source replay")
    merged.sort(key=lambda x:x[0]);tokens=np.array([x[0] for x in merged]);ind=np.array([x[1] for x in merged]);native=np.stack([x[2] for x in merged])
    teacher=np.load(SRC/"teacher.npy",mmap_mode="r")[ind];poses=np.stack((native,teacher),axis=1)
    cmd=root/"commands.npz";arrays(cmd,tokens=tokens,candidate_ids=np.broadcast_to(np.arange(2),(len(tokens),2)),poses=poses,a_indices=ind)
    write(root/"complete.json",dict(rows=len(tokens),devices=uu,source=sha(OUT/"roster-verified.json"),commands=sha(cmd),ranks=checks,
          arms=["G2-native-four-seconds","DrivoR-native-four-seconds"],mean_teacher_displacement_m=float(np.linalg.norm(native[:,:,:2]-teacher[:,:,:2],axis=-1).mean())))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("plan","launch","worker"));p.add_argument("--small",action="store_true");p.add_argument("--rank",type=int,default=0);p.add_argument("--count",type=int,default=1);a=p.parse_args()
    if a.action=="plan":plan()
    elif a.action=="launch":launch(a.small)
    else:worker(a.rank,a.count,a.small)
