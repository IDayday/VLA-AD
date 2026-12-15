"""Replay complete chronological branches through StreamingDrivingAgent.compute_trajectory."""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT, read, sha
from credit_inertia_agentinput_export import requests
from credit_inertia_formal_data import frame_window

OUT = ROOT/"evidence/resume-1204/stream-agent"
REGISTRATION = ROOT/"notes/streaming-agent-dec04.md"
SCOPES = ("dsw","gate","TEST","NAVHARD")


def population(scope):
    return "TUNE-dev" if scope in ("dsw","gate") else scope


def schedule(scope):
    from cotrain_history_policy import chain_edges

    panel = population(scope)
    rows = requests(panel)
    # The public manifest is token-sorted. Read each original recording once,
    # then put both ends of each validated edge back in manifest order.
    coalesced=np.asarray(sorted(range(len(rows)),key=lambda i:(rows[i]["raw_path"],rows[i].get("frame_index",0))))
    preceding, _ = chain_edges([rows[i] for i in coalesced])
    previous=np.full(len(rows),-1,dtype=np.int32)
    linked=preceding>=0
    previous[coalesced[linked]]=coalesced[preceding[linked]]
    following = {int(p):i for i,p in enumerate(previous) if p>=0}
    if len(following) != (previous>=0).sum():
        raise ValueError("Forked control stream")
    cached = ROOT/"cache/agentinput-memory-edges-v1"/panel/"table.npz"
    if sha(cached)!=read(cached.parent/"PASS.json")["digest"]:
        raise ValueError("Original branch schedule digest differs")
    with np.load(cached,allow_pickle=False) as z:
        if set(following.items())!={tuple(v) for v in z["edges"].tolist()} or [r["token"] for r in rows]!=z["token"].tolist():
            raise ValueError("The observed clock or branch assignment differs from the frozen benchmark")
    chains = []
    for start in np.flatnonzero(previous<0):
        seq=[int(start)]
        while seq[-1] in following:
            seq.append(following[seq[-1]])
        chains.append(seq)
    if sorted(i for chain in chains for i in chain)!=list(range(len(rows))):
        raise ValueError("Requests are missing or multiply owned")
    if scope in ("dsw","gate"):
        length,count = (4,2) if scope=="dsw" else (8,16)
        chains=[s[:length] for s in chains if len(s)>=length][:count]
        if len(chains)!=count:
            raise ValueError("Insufficient complete development streams")
    manifest={"scope":scope,"population":panel,"requests":sum(map(len,chains)),
              "roots":len(chains),"schedule":chains,"tokens":[r["token"] for r in rows],
              "registration":sha(REGISTRATION),"weights":sha(ROOT/"deploy/spatial-policy.json")}
    path=OUT/scope/"schedule.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if read(path)!=manifest:
            raise ValueError("Existing schedule differs")
    else:
        atomic_json(path,manifest)
    return manifest


def assignment(manifest, world):
    chains = manifest["schedule"]
    scope = manifest["scope"]
    if scope=="gate":
        if world!=32:
            raise ValueError("The gate requires two processes on each of 16 cards")
        return [[chains[r]] for r in range(16)] + [[chains[(r+7)%16]] for r in range(16)]
    blocks=[[] for _ in range(world)]
    sizes=[0]*world
    for sequence in sorted(chains,key=lambda s:(-len(s),s[0])):
        worker=min(range(world),key=lambda i:(sizes[i],i))
        blocks[worker].append(sequence)
        sizes[worker]+=len(sequence)
    return blocks


def load_current(row, config):
    from navsim.common.dataclasses import AgentInput, Cameras

    _, frames = frame_window(row)
    supplied = [{**frame, "cams":{**{k.upper():{} for k in Cameras.__dataclass_fields__},**frame["cams"]}} for frame in frames]
    result=AgentInput.from_scene_dict_list(supplied,Path(row["sensor_root"]),4,config)
    for cameras in result.cameras:
        for key in Cameras.__dataclass_fields__:
            getattr(cameras,key).camera_path=None
    if result.cameras[-1].cam_f0.image is None or any(c.cam_f0.image is not None for c in result.cameras[:-1]):
        raise ValueError("The streaming adapter should decode only the current image")
    return result


def dense_choice(agent,request,prior):
    from credit_inertia_agentinput import ModelInput,OVERLAP_STEPS,camera_fields,prefix_states,states,tracker_state

    local=states(request)
    rgb,cal=camera_fields(request.cameras[-1].cam_f0)
    best,ids,q=agent.emit(ModelInput(rgb,cal,tuple(prefix_states(local))))
    if prior is None:
        return best
    old=agent.tracker.run(tracker_state(local[-2],prior=True),agent.tracker.vocabulary[prior:prior+1])
    new=agent.tracker.run(tracker_state(local[-1]),agent.tracker.vocabulary[ids])
    compat=agent.tracker.comfort_matrix(old,new,OVERLAP_STEPS)[0]
    return int(ids[(q.astype(float)+agent.beta*np.log(.01+.99*compat)).argmax()])


def worker(scope,rank,world):
    sys.path.insert(0,str(ROOT/"cache/vlm-deps"))
    import torch
    from streaming_driving_agent import StreamingDrivingAgent

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    directory=OUT/scope
    manifest=read(directory/"schedule.json")
    rows=requests(manifest["population"])
    if [r["token"] for r in rows]!=manifest["tokens"]:
        raise ValueError("Token roster changed")
    target=directory/f"rank-{rank:02d}.npz"
    proof=target.with_suffix(".json")
    source={k:sha(ROOT/"src"/k) for k in ("streaming_driving_agent.py","standard_driving_agent.py","streaming_agent_eval.py","lazy_inertia.py")}
    seal={"world":world,"rank":rank,"schedule":sha(directory/"schedule.json"),"sources":source}
    if proof.exists():
        prior=read(proof)
        if prior["seal"]!=seal or prior["npz"]!=sha(target):
            raise ValueError("Worker resume identity differs")
        return
    agent=StreamingDrivingAgent(runtime=directory/f"runtime-{rank:02d}")
    agent.initialize()
    config=agent.get_sensor_config()
    index=[];actions=[];poses=[];parent=[];elapsed=[];roots=0
    for chain in assignment(manifest,world)[rank]:
        agent.reset()
        roots+=1
        for i in chain:
            inp=load_current(rows[i],config)
            previous=agent.previous_action
            torch.cuda.synchronize()
            start=time.perf_counter()
            trajectory=agent.compute_trajectory(inp)
            torch.cuda.synchronize()
            elapsed.append(time.perf_counter()-start)
            chosen=agent.previous_action
            if scope=="dsw" and dense_choice(agent,inp,previous)!=chosen:
                raise ValueError("Exhaustive and score-ordered commands differ")
            np.testing.assert_array_equal(trajectory.poses,agent.tracker.vocabulary[chosen].astype(np.float32))
            index.append(i);parent.append(-1 if previous is None else previous);actions.append(chosen);poses.append(trajectory.poses)
    temp=target.with_suffix(".pending.npz")
    np.savez_compressed(temp,index=index,previous=parent,action_id=actions,poses=poses,seconds=elapsed)
    temp.replace(target)
    atomic_json(proof,{"status":"PASS","rows":len(index),"roots":roots,"seal":seal,"npz":sha(target),
                       "device":torch.cuda.get_device_name(0),"peak_bytes":torch.cuda.max_memory_allocated(0)})


def launch(scope):
    directory=OUT/scope
    schedule_path=directory/"schedule.json"
    manifest=read(schedule_path)
    if manifest["scope"]!=scope or manifest["registration"]!=sha(REGISTRATION):
        raise ValueError("A verified schedule is required")
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")
    if scope=="dsw":
        devices=devices[:1]
    elif len(devices)!=16 or len(set(devices))!=16:
        raise ValueError("Formal inference requires 16 distinct devices")
    width=1 if scope=="dsw" else len(devices)*2
    start=time.monotonic()
    workers=[]
    for rank in range(width):
        log=(directory/f"worker-{rank:02d}.log").open("a")
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank%len(devices)])
        proc=subprocess.Popen([sys.executable,"-B","-u",__file__,"worker",scope,"--rank",str(rank),"--world",str(width)],
                              env=env,stdout=log,stderr=subprocess.STDOUT)
        workers.append((proc,log))
    codes=[]
    for proc,log in workers:
        codes.append(proc.wait())
        log.close()
    if any(codes):
        raise RuntimeError(f"Worker exit codes {codes}")
    outputs={};copies=Counter();resources=[]
    for rank in range(width):
        archive=directory/f"rank-{rank:02d}.npz"
        proof=read(archive.with_suffix(".json"))
        if proof["npz"]!=sha(archive) or proof["seal"]["schedule"]!=sha(schedule_path):
            raise ValueError("One worker or roster failed verification")
        resources.append(proof["peak_bytes"])
        with np.load(archive,allow_pickle=False) as z:
            for ix,parent,action,poses in zip(z["index"],z["previous"],z["action_id"],z["poses"],strict=True):
                i=int(ix);rec=(int(parent),int(action),poses.copy())
                if i in outputs:
                    prior=outputs[i]
                    if prior[:2]!=rec[:2] or not np.array_equal(prior[2],rec[2]):
                        raise ValueError("Separate cards returned different commands")
                outputs[i]=rec
                copies[i]+=1
    expected={i for seq in manifest["schedule"] for i in seq}
    if set(outputs)!=expected or set(copies.values())!={2 if scope=="gate" else 1}:
        raise ValueError("Incomplete or repeated request coverage")
    for chain in manifest["schedule"]:
        if outputs[chain[0]][0]!=-1 or any(outputs[b][0]!=outputs[a][1] for a,b in zip(chain,chain[1:])):
            raise ValueError("A previous action crossed the wrong boundary")
    ids=sorted(outputs)
    token=np.array([manifest["tokens"][i] for i in ids])
    poses=np.stack([outputs[i][2] for i in ids])
    archive=directory/"streaming.npz"
    np.savez_compressed(archive,token=token,action_id=[outputs[i][1] for i in ids],poses=poses)
    atomic_json(directory/"policies.json",{"policies":[{"name":"streaming","path":str(archive),"interval":.1}]})
    original=ROOT/"runs/metric-first-history-v1"/population(scope)/"online-metric-first.npz"
    parity=None
    if original.exists():
        with np.load(original,allow_pickle=False) as z:
            lookup={t:i for i,t in enumerate(z["token"])}
            same=(poses==z["poses"][[lookup[t] for t in token]]).all(axis=(1,2))
            parity={"exact":int(same.sum()),"different":int((~same).sum()),"source":sha(original)}
    atomic_json(directory/"PASS.json",{"status":"PASS","scope":scope,"rows":len(ids),"roots":manifest["roots"],
                "real_predecessors":len(ids)-manifest["roots"],"calls":sum(copies.values()),"beta":.04,
                "schedule":sha(schedule_path),"predictions":sha(archive),"policy_manifest":sha(directory/"policies.json"),
                "cross_device_copies":min(copies.values()),"max_worker_peak_bytes":max(resources),
                "compared_to_batched":parity,"wall_seconds":time.monotonic()-start,"num_devices":len(devices)})
    print(scope,len(ids),parity,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("schedule","launch","worker"))
    parser.add_argument("scope",choices=SCOPES)
    parser.add_argument("--rank",type=int)
    parser.add_argument("--world",type=int)
    args=parser.parse_args()
    if args.phase=="schedule":
        manifest=schedule(args.scope)
        print(args.scope,manifest["requests"],manifest["roots"])
    elif args.phase=="launch":
        launch(args.scope)
    else:
        worker(args.scope,args.rank,args.world)
