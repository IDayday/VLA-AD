"""Replay the G2 expert and independently extract causal VLM features in paired source states."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
import sys
import numpy as np
import torch
from data import OUT,T,REG,TRAIN,QUOTA,SUB,identify,sha,read,write,arrays,rawfile

SEED=20261122
def smoke_roster():
    parent="0002317e1f755ca1";src=read(TRAIN/"plan.json")
    for chunk in src["chunks"]:
        f=TRAIN/(chunk["name"]+".json");p=next((x for x in read(f) if x["token"]==parent),None)
        if p is not None:
            case=identify(("fit","2021.07.16.21.17.55_veh-26",p,parent+"-000"))
            if case is None:raise ValueError("Previously verified SimScale source pair disappeared")
            return [case]
    raise ValueError("Original source parent missing")

def rows(role,small):
    if small:return smoke_roster()
    p=OUT/"rosters"/(role+".json");proof=read(OUT/"rosters"/(role+"-accepted.json"))
    if proof["roster"]!=sha(p) or proof["registered"]!=sha(REG):raise ValueError("Source recovery partition changed")
    return read(p)

def worker(role,rank,count,small):
    if torch.cuda.device_count()!=1:raise ValueError("Expected one device per source inference process")
    if not small and (not os.environ.get("COMPUTE_POOL_TASK") or socket.gethostname() not in ("dlch36bkb1sl1c3u-master-0","dlc1y655hnd6ohva-master-0")):raise ValueError("Only assigned DLC nodes for source capture")
    sys.path[:0]=[str(T/"src/edge_backbone"),str(T/"src")]
    from sft import SFTFeatures
    from features_online import relative_poses,prompt_and_aux
    from sft_contract import WEIGHTS_SHA256
    torch.set_num_threads(1);agent=SFTFeatures()
    records=rows(role,small);ids=np.arange(len(records))[rank::count]
    collected={k:[] for k in ("z","q","aux","gt","expert","parent","moved","offset")}
    for i in ids:
        case=records[i];local={k:[] for k in ("z","q","aux","gt","expert")}
        for mode in ("clean","moved"):
            row=case[mode];index=row["frame_index"];scene=rawfile(row["raw_path"])
            packed,camera,offs=agent.prepare(row)
            if len(camera)!=22 or max(offs)!=0 or set(packed)!={"tokenized_data","ego_history_xyz","ego_history_rot"}:raise ValueError("Recovery inference received information beyond the current observation")
            with torch.inference_mode():
                feat=agent.forward(({**packed,"tokenized_data":dict(packed["tokenized_data"])},camera,offs))
                data=agent.driver._helper.to_device({**packed,"tokenized_data":dict(packed["tokenized_data"])},agent.device)
                torch.manual_seed(SEED)
                with torch.autocast("cuda",dtype=torch.bfloat16):xyz,rotation,_=agent.model.sample_trajectories_from_data(data=data,num_traj_sets=1,num_traj_samples=1)
                xy=xyz[0,0,0,4:40:5,:2].float().cpu().numpy();r=rotation[0,0,0,4:40:5].float().cpu().numpy()
                expert=np.column_stack((xy,np.arctan2(r[:,1,0],r[:,0,0])))
            # Read the separate offline supervision only after both model calls finished.
            gt=relative_poses(scene[index:index+9],0)[1:];aux=prompt_and_aux({"raw_states":scene[index-3:index+1]})[1]
            if expert.shape!=(8,3) or gt.shape!=(8,3) or not np.isfinite(gt).all() or not np.isfinite(expert).all():raise ValueError("Incomplete offline supervision")
            for k,v in (("z",feat["z"]),("q",feat["query"]),("aux",aux),("gt",gt),("expert",expert)):local[k].append(v)
        for k,items in local.items():collected[k].append(np.stack(items))
        collected["parent"].append(case["parent"]);collected["moved"].append(case["child"]);collected["offset"].append(case["offset_m"])
    root=OUT/("engineering" if small else "captures")/role;root.mkdir(parents=True,exist_ok=True)
    p=root/f"rank-{rank:02}.npz";arrays(p,ids=ids,**{k:np.array(v) for k,v in collected.items()})
    write(p.with_suffix(".json"),dict(rows=len(ids),payload=sha(p),source=WEIGHTS_SHA256,seed=SEED,uuid=str(torch.cuda.get_device_properties(0).uuid),registered=sha(REG)))

def launch(role,small):
    gpu=os.getenv("CUDA_VISIBLE_DEVICES","0").split(",");n=1 if small else 16
    if len(set(gpu))!=n:raise ValueError("Wrong allocated device count")
    root=OUT/("engineering" if small else "captures")/role;root.mkdir(parents=True,exist_ok=True)
    def one(rank):
        with (root/f"rank-{rank:02}.log").open("a") as log:subprocess.run([sys.executable,"-Bu",__file__,"worker",role,"--rank",str(rank),"--count",str(n)]+(["--small"] if small else []),stdout=log,stderr=subprocess.STDOUT,check=True,
              env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu[rank]))
    with ThreadPoolExecutor(n) as pool:list(pool.map(one,range(n)))
    roster=rows(role,small);N=len(roster);parts={};uids=[];filled=np.zeros(N,bool);proof={}
    for rank in range(n):
        p=root/f"rank-{rank:02}.npz";sig=read(p.with_suffix(".json"));uids.append(sig["uuid"])
        if sha(p)!=sig["payload"] or sig["registered"]!=sha(REG):raise ValueError("Native capture changed")
        proof[p.name]=sig["payload"]
        with np.load(p) as f:
            ids=f["ids"]
            if filled[ids].any() or not np.array_equal(f["parent"].astype(str),[roster[j]["parent"] for j in ids]):raise ValueError("Source parent identity changed")
            filled[ids]=True
            for k in ("z","q","aux","gt","expert","offset"):
                v=f[k]
                if k not in parts:parts[k]=np.lib.format.open_memmap(root/(k+".pending.npy"),mode="w+",dtype=v.dtype,shape=(N,*v.shape[1:]))
                parts[k][ids]=v
    if len(set(uids))!=n or not filled.all():raise ValueError("Partial source recovery capture")
    files={}
    for k,m in parts.items():m.flush();p=root/(k+".npy");(root/(k+".pending.npy")).replace(p);files[k]=sha(p)
    a=parts["expert"];response=np.linalg.norm(a[:,1,:,:2]-a[:,0,:,:2],axis=-1).mean(-1)
    uu=parts["aux"][:,0,16]-parts["aux"][:,1,16]
    write(root/"complete.json",dict(rows=N,role=role,files=files,parts=proof,devices=uids,registered=sha(REG),roster=None if small else sha(OUT/"rosters"/(role+".json")),
         average_expert_plan_change_m=float(response.mean()),median_ego_speed_difference_abs=float(np.median(abs(uu)))))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("launch","worker"));p.add_argument("role",choices=QUOTA);p.add_argument("--rank",type=int);p.add_argument("--count",type=int);p.add_argument("--small",action="store_true");a=p.parse_args()
    if a.action=="launch":launch(a.role,a.small)
    else:worker(a.role,a.rank,a.count,a.small)
