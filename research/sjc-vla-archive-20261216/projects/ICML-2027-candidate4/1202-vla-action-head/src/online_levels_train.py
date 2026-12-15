"""Full TRAIN online ReCogDrive LoRA with matched rank/single controls."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from time import monotonic
from uuid import uuid4

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from direct_actor import trajectory_loss
from features_data import TASK, read_json
from features_online import STATE_KEYS
from level_loss import level_objective
from lora_vlm import RawLoRA, public_binding
from lora_vlm_data import json_write, ref, signed
from lora_vlm_train import environment, replica_signature


CONTRACT=TASK/"research/online-levels-scaling.md"
CONTRACT_SHA="fd724e1703e89fdfac3a6c57920280323b9d5783de657fb363e2c6868c3883d1"
RUNTIME=TASK/"runtime"
CATALOG=RUNTIME/"lora_vlm_catalog_train"
ARMS=("joint-rank","head-rank","joint-single","head-single")
MODES={"rank":"rank_levels","single":"single_level"}
PREF={"rank":.111915,"single":.078379}
ACTORS={
    1:"1dc09467bfa5f2a22dc07098dd0d6452bd318fc56fe7f399bb7cd515187779b5",
    2:"6807aaab31e4646a3275e823fba26801c75f0fde6c424d2ecc7f690b4f380fca",
    3:"f86f9a3f5326c6b52d2dc41c735eb4c8fd029a484d06e57d04767e1ae479c99a",
}
TRAIN_ROWS=85813
PRODUCTION_STEPS=2682
BATCH_LOCAL=2
RECOVERY_EVERY=256
ADAPTER={"rank":32,"alpha":32.,"blocks":2,"include_o":True}
METRICS=("loss","bc","teacher","preference","nearest_probe_regret","gradient_norm")
GATE_ROWS=[0,28604,57209,85812]


def layout(stage,arm,seed):
    name=f"lora_vlm_online_{arm}_s{seed}"
    data=RUNTIME/("lora_vlm_online_levels_inputs_gate" if stage=="gate" else "lora_vlm_online_levels_inputs")
    root=(RUNTIME/"lora_vlm_online_levels_gate"/name) if stage=="gate" else (RUNTIME/name)
    return root,data,1 if stage=="gate" else 16


def sources():
    names=("online_levels_train.py","online_levels_run.sh","lora_vlm.py","lora_vlm_data.py","lora_vlm_train.py",
           "lora_vlm_eval_model.py","features_data.py","features_online.py","raw_vlm.py","continuous.py",
           "direct_actor.py","action_head.py","level_loss.py")
    return [ref(TASK/"src"/name) for name in names]


def verify_ref(item):
    return signed(Path(item["path"]),item["sha256"])


def recipe(arm):
    mode=arm.rsplit("-",1)[1]
    return {"epochs":1,"images_per_rank":BATCH_LOCAL,"load_group":4,"model_seed":270425,"exposure_seed":271021,
            "adapter":ADAPTER,"lora_lr":8.e-5 if arm.startswith("joint-") else 0.,"actor_lr":5.e-5,
            "weight_decay":.015,"clip":5.,"warmup_steps":100,"final_multiplier":.12,
            "schedule_total_steps":PRODUCTION_STEPS,"recovery_every":RECOVERY_EVERY,
            "objective":{"mode":MODES[mode],"teacher_weight":.45,"v1_weight":.5,
                         "teacher_regularization":.045,"margin":.25,"top_band":.10,"pref_weight":PREF[mode]}}


def expansion_receipt(seed, artifact):
    if seed==1:
        if artifact is not None:
            raise ValueError("Seed 1 uses the original registered evidence")
        return None
    if artifact is None:
        raise PermissionError("Additional independent starts require the full TUNE expansion receipt")
    path=Path(artifact).resolve()
    if path!=RUNTIME/"lora_vlm_online_eval/gate-s1/complete.json":
        raise ValueError("Use the registered seed-1 TUNE gate receipt")
    rr=read_json(path)
    gate=rr["gate"]
    if (rr["status"],rr["contract_sha256"],rr["scenes"],rr["recordings"],rr["stage"])!=(
            "ONLINE_LEVELS_TUNE_GATE",CONTRACT_SHA,17475,32,1) or rr["go"] is not True or gate["passed"] is not True:
        raise PermissionError("The seed-1 expansion receipt is incomplete")
    a,b=gate["joint_rank_minus_head_rank"],gate["joint_rank_minus_joint_single"]
    if (not all(math.isfinite(x) for x in [a["gain_points"],b["gain_points"],*a["recording_ci95"]])
            or len(a["recording_ci95"])!=2 or a["gain_points"]<.20 or a["recording_ci95"][0]<=0.
            or b["gain_points"]<=0.):
        raise PermissionError("The pre-registered seed expansion thresholds did not pass")
    expected={f"{arm}-s1":layout("full",arm,1)[0]/"profile.json" for arm in ARMS}
    if set(rr["training_profiles"])!=set(expected):
        raise ValueError("Expansion needs all four actual seed-1 training bindings")
    for name,item in rr["training_profiles"].items():
        if Path(verify_ref(item)["path"])!=expected[name]:
            raise ValueError("Wrong matched seed-1 training profile")
    return ref(path)


class OnlineData:
    def __init__(self,root,stage,verify=False):
        receipt=read_json(root/"complete.json")
        n=4 if stage=="gate" else TRAIN_ROWS
        if (receipt["status"],receipt["rows"],receipt["engineering"],receipt["contract_sha256"],
                receipt["opened_score_splits"])!=("COMPLETE_TRAIN_ONLY_ONLINE_MENUS",n,stage=="gate",CONTRACT_SHA,["TRAIN"]):
            raise ValueError("Expected the original signed TRAIN-only online menu")
        catalog=Path(receipt["catalog"]["root"])
        if catalog!=CATALOG or catalog.resolve()!=CATALOG:
            raise ValueError("TRAIN menus must reference the complete existing causal catalog")
        signed(CATALOG/"complete.json",receipt["catalog"]["receipt_sha256"])
        c=read_json(CATALOG/"complete.json")
        if (c["catalog_scenes"],c["engineering"],c["full_train_sessions"])!=(TRAIN_ROWS,False,130):
            raise ValueError("Changed full causal training catalog")
        schema={"rows":((n,),np.dtype("int64")),"tokens":((n,),None),"ids":((n,128),np.dtype("int32")),
                "q":((n,128),np.dtype("float32")),"teacher_slot":((n,),None),
                "bank":((8192,8,3),np.dtype("float32")),"gt":((n,8,3),np.dtype("float32"))}
        if set(receipt["files"])!={f"{k}.npy" for k in schema}:
            raise ValueError("Changed registered menu file roster")
        self.arrays={}
        for k,(shape,dtype) in schema.items():
            name=f"{k}.npy"
            path=root/name
            if path.resolve()!=path:
                raise ValueError("Sealed menu cannot redirect to another file")
            if verify:
                signed(path,receipt["files"][name])
            a=np.load(path,mmap_mode="r",allow_pickle=False)
            if a.shape!=shape or dtype is not None and a.dtype!=dtype:
                raise ValueError(f"Malformed online menu {name}: {a.shape}, {a.dtype}")
            self.arrays[k]=a
        self.rows=self.arrays["rows"]
        self.tokens=self.arrays["tokens"]
        self.count=n
        self.binding=ref(root/"complete.json")
        if self.tokens.dtype.kind!="U" or self.arrays["teacher_slot"].dtype.kind not in "iu":
            raise ValueError("Expected complete Unicode keys and integer teacher slots")
        with np.load(CATALOG/"index.npz",allow_pickle=False) as f:
            self.offsets=f["offsets"]
            self.indices=f["indices"]
            registered=f["tokens"]
        self.observations=CATALOG/"observations.jsonl"
        if (any(len(x)!=TRAIN_ROWS for x in (registered,self.offsets,self.indices)) or self.offsets.dtype!=np.int64
                or np.any(self.rows<0) or np.any(self.rows>=TRAIN_ROWS) or len(np.unique(self.rows))!=n
                or len(np.unique(self.tokens))!=n or not np.array_equal(self.tokens,registered[self.rows])
                or (stage=="gate" and self.rows.tolist()!=GATE_ROWS)
                or np.any(np.diff(self.offsets)<=0) or self.offsets[0]!=0 or self.offsets[-1]>=self.observations.stat().st_size):
            raise ValueError("Online menus do not join the complete ordered TRAIN identities")
        if verify:
            for name in ("index.npz","observations.jsonl"):
                signed(CATALOG/name,c["catalog_hashes"][name])
            ids,q,slot,bank,gt=(self.arrays[k] for k in ("ids","q","teacher_slot","bank","gt"))
            if (ids.min()<0 or ids.max()>=len(bank) or slot.min()<0 or slot.max()>=128 or q.min()<0 or q.max()>1
                    or not all(np.isfinite(x).all() for x in (q,bank,gt)) or (np.diff(np.sort(ids,axis=1),axis=1)==0).any()):
                raise ValueError("Invalid teacher ID, finite return, or duplicate scene-menu exposure")
            for i in (0,n-1):
                with self.observations.open("rb") as stream:
                    self.case(i,stream)

    def case(self,position,stream):
        catalog_row=int(self.rows[position])
        stream.seek(int(self.offsets[catalog_row]))
        case=json.loads(stream.readline())
        if (case["token"]!=self.tokens[position] or case["index"]!=int(self.indices[catalog_row])
                or len(case["images"])!=1 or len(case["raw_states"])!=4
                or any(set(x)!=set(STATE_KEYS) for x in case["raw_states"])
                or not Path(case["images"][0]).is_absolute()):
            raise ValueError("The exact causal original camera and four-frame state changed")
        return case

    def targets(self,indices,device,bank):
        a=self.arrays
        ids=torch.from_numpy(a["ids"][indices].astype(np.int64)).to(device)
        q=torch.from_numpy(a["q"][indices].copy()).to(device)
        gt=torch.from_numpy(a["gt"][indices].copy()).to(device)
        slot=torch.from_numpy(a["teacher_slot"][indices].astype(np.int64)).to(device)
        return ids,q,gt,slot,bank

    def exposure(self,cfg):
        order=np.random.default_rng(cfg["exposure_seed"]).permutation(self.count)
        h=hashlib.sha256()
        for start in range(0,self.count,2048):
            rows=order[start:start+2048]
            h.update(np.asarray(self.rows[rows],dtype="<i8").tobytes())
            h.update(bytes("\n".join(map(str,self.tokens[rows]))+"\n","ascii"))
            for key,dtype in (("ids","<i4"),("q","<f4"),("teacher_slot","<i4"),("gt","<f4")):
                h.update(np.asarray(self.arrays[key][rows],dtype=dtype).tobytes())
        return order,h.hexdigest()


def local_batch(batch,rank):
    chosen=batch[rank*BATCH_LOCAL:(rank+1)*BATCH_LOCAL]
    return (chosen if len(chosen) else batch[:1]),len(chosen)


def ddp_weight(world,local_valid,total_valid):
    if not 0<total_valid<=BATCH_LOCAL*world or not 0<=local_valid<=BATCH_LOCAL:
        raise ValueError("Unexpected full or partial distributed minibatch")
    return world*local_valid/total_valid


def multiplier(step,cfg):
    warm=cfg["warmup_steps"]
    if not 1<=step<=cfg["schedule_total_steps"]:
        raise ValueError("Unexpected absolute update index")
    if step<=warm:
        return step/warm
    fraction=(step-warm)/(cfg["schedule_total_steps"]-warm)
    return cfg["final_multiplier"]+(1.-cfg["final_multiplier"])*.5*(1.+math.cos(math.pi*fraction))


def losses(plan,target,objective):
    ids,q,gt,slot,bank=target
    with torch.autocast(device_type=plan.device.type,enabled=False):
        plan=plan.float()
        acts=bank[ids]
        teacher=acts[torch.arange(len(plan),device=plan.device),slot]
        bc=trajectory_loss(plan,gt)
        teach=trajectory_loss(plan,teacher)
        pref,regret=level_objective(plan,acts,q,objective["mode"],objective["margin"],objective["top_band"])
        total=(1.-objective["teacher_weight"])*bc+objective["teacher_weight"]*teach+objective["pref_weight"]*pref
    return total,(bc,teach,pref,regret)


class OnlineLevels(RawLoRA):
    def forward(self,cases,target=None,objective=None):
        plan=super().forward(cases)
        return plan if target is None else losses(plan,target,objective)


def freeze(args):
    root,data_path,gpus=layout(args.stage,args.arm,args.seed)
    contract=ref(CONTRACT)
    if contract["sha256"]!=CONTRACT_SHA:
        raise ValueError("Online levels contract changed")
    gate=expansion_receipt(args.seed,args.expansion_receipt)
    data=OnlineData(data_path,args.stage,verify=True)
    initial=signed(TASK/f"runs/raw-mechanism-v1/reversal-s{args.seed}/weights.pt",ACTORS[args.seed])
    state=torch.load(initial["path"],map_location="cpu",weights_only=True)
    if state["architecture"]!="continuous_actor" or state["spec"]!={"width":192,"depth":2,"input_width":1536,"ego_only":False}:
        raise ValueError("Expected the locked true visual raw1536 warm actor")
    cfg=recipe(args.arm)
    steps=(data.count+BATCH_LOCAL*gpus-1)//(BATCH_LOCAL*gpus)
    tail=data.count%(BATCH_LOCAL*gpus)
    if args.stage=="full" and (steps,tail)!=(PRODUCTION_STEPS,21):
        raise ValueError("The formal update count or 21-scene tail changed")
    root.mkdir(parents=True,exist_ok=True)
    profile={"format":"candidate4-online-levels-v1","stage":args.stage,"arm":args.arm,"seed":args.seed,"gpus":gpus,
             "mode":cfg["objective"]["mode"],"initial_actor":initial,"initial_actor_step":int(state.get("step",0)),
             "public_vlm":public_binding(),"data":data.binding,"source":sources(),"contract":contract,"seed_expansion":gate,
             "recipe":cfg,"environment":environment(),"updates_per_epoch":steps,"train_images_per_epoch":data.count,
             "tail_images":tail,"supervision":"TRAIN one pass; signed teacher; matched 128-action menu and seed"}
    if (root/"profile.json").exists():
        if read_json(root/"profile.json")!=profile:
            raise ValueError("An existing training profile is bound to different inputs")
    else:
        json_write(root/"profile.json",profile)
    print(json.dumps({"profile":ref(root/"profile.json"),"steps":steps,"real_train_images":data.count,
                      "tail_real_images":tail}),flush=True)


def adapter_state(model):
    groups={}
    for part in ("a","b"):
        h=hashlib.sha256()
        nonzero=0
        for name,param in sorted(model.trainable_adapters().items()):
            if name.endswith("."+part):
                a=param.detach().cpu().contiguous().numpy()
                h.update(name.encode("ascii")+b"\0")
                h.update(memoryview(a).cast("B"))
                nonzero+=int(np.count_nonzero(a))
        groups[part]={"sha256":h.hexdigest(),"nonzero":nonzero}
    return groups


def check_post_weights(current,initial,profile):
    if initial["b"]["nonzero"]!=0 or initial["a"]["nonzero"]==0:
        raise ValueError("The adapter must use random A and zero B at initialization")
    if profile["recipe"]["lora_lr"]==0:
        if current!=initial:
            raise ValueError("A no-update arm changed A or B")
    elif current["b"]["nonzero"]==0:
        raise ValueError("A joint arm completed with zero effective adapters")


def rng_state(device,world):
    state={"cpu":torch.get_rng_state().clone(),"device":torch.cuda.get_rng_state(device).clone()}
    if world==1:
        return [state]
    result=[None]*world
    dist.all_gather_object(result,state)
    return result


def scalar_sum(a,world,op=dist.ReduceOp.SUM):
    if world>1:
        dist.all_reduce(a,op=op)
    return a


def saved_receipt(path,profile_ref,expo,initial,profile,verify_files):
    rr=read_json(path/"receipt.json")
    if (rr["profile_sha256"],rr["exposure_sha256"],rr["initial_adapters"],rr["ddp_world"])!=(
            profile_ref["sha256"],expo,initial,profile["gpus"]) or not rr["replica_parameters_equal"]:
        raise ValueError("Saved step belongs to a different training profile or exposure")
    table={entry["name"]:entry["sha256"] for entry in rr["files"]}
    if table.keys()!={"weights.pt","optimizer.pt","rng.pt"} or len(rr["files"])!=3:
        raise ValueError("A saved step is missing optimizer or raw generator state")
    if verify_files:
        for name,digest in table.items():
            signed(path/name,digest)
    return rr


def load_recovery(root,profile_ref,expo,initial,profile,model,optimizer,rank,device):
    parent=root/"recovery"
    directories=sorted(parent.glob("step-[0-9][0-9][0-9][0-9][0-9][0-9]"))
    if not directories:
        return 0,np.zeros(len(METRICS),dtype=np.float32),0.,0.
    name=directories[-1]
    r=saved_receipt(name,profile_ref,expo,initial,profile,verify_files=True)
    n=r["updates"]
    if (name.name!=f"step-{n:06d}" or not 0<n<profile["updates_per_epoch"]
            or n%RECOVERY_EVERY or r["training_images"]!=n*BATCH_LOCAL*profile["gpus"]):
        raise ValueError("A saved step is outside the frozen resume cursor")
    package=torch.load(name/"weights.pt",map_location="cpu",weights_only=True)
    prov=package["provenance"]
    if (prov["profile_sha256"],prov["epoch"],prov["updates"],prov["exposure_sha256"])!=(
            profile_ref["sha256"],1,n,expo):
        raise ValueError("Intermediate weights are bound to a different step")
    model.restore(package)
    optimizer.load_state_dict(torch.load(name/"optimizer.pt",map_location="cpu",weights_only=True))
    rng=torch.load(name/"rng.pt",map_location="cpu",weights_only=True)
    if not isinstance(rng,list) or len(rng)!=profile["gpus"]:
        raise ValueError("Expected exact per-rank random generator states")
    torch.set_rng_state(rng[rank]["cpu"])
    torch.cuda.set_rng_state(rng[rank]["device"],device)
    state=np.asarray(r["cumulative_metrics"],dtype=np.float32)
    if state.shape!=(len(METRICS),) or not np.isfinite(state).all():
        raise ValueError("Invalid accumulated training accounting")
    return n,state,float(r["seconds"]),float(r["peak_reserved_gib"])


def save_checkpoint(path,model,optimizer,rng,profile,record):
    tmp=path.with_name(f".{path.name}-{uuid4().hex}")
    if path.exists():
        raise FileExistsError(path)
    tmp.mkdir(parents=True)
    try:
        provenance={"public_vlm":profile["public_vlm"],"initial_actor":profile["initial_actor"],
                    "profile_sha256":record["profile_sha256"],"epoch":1,"updates":record["updates"],
                    "exposure_sha256":record["exposure_sha256"],"stage":profile["stage"],"seed":profile["seed"],
                    "arm":profile["arm"],"training_data":profile["data"]}
        for name,content in (("weights.pt",model.package(provenance)),("optimizer.pt",optimizer.state_dict()),
                             ("rng.pt",rng)):
            torch.save(content,tmp/name)
        record["files"]=[{"name":p.name,"sha256":ref(p)["sha256"]} for p in sorted(tmp.iterdir())]
        json_write(tmp/"receipt.json",record)
        tmp.rename(path)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def release_run(root,profile_ref,episode,profile):
    if episode["updates"]!=profile["updates_per_epoch"] or episode["training_images"]!=profile["train_images_per_epoch"]:
        raise ValueError("Deployment weights require the whole registered epoch")
    check_post_weights(episode["final_adapters"],episode["initial_adapters"],profile)
    target=root/"complete.json"
    epoch=root/"epoch-0001"
    record={"status":"complete","profile":profile_ref,"last_epoch":ref(epoch/"receipt.json"),
            "deployment_weights":ref(epoch/"weights.pt"),"exposure_sha256":episode["exposure_sha256"],
            "initial_adapters":episode["initial_adapters"],"final_adapters":episode["final_adapters"]}
    if target.exists():
        if read_json(target)!=record:
            raise ValueError("An existing terminal online checkpoint changed")
    else:
        json_write(target,record)


def validated_profile(root,datadir,args):
    p=root/"profile.json"
    profile=read_json(p)
    if (profile["format"],profile["stage"],profile["arm"],profile["seed"],profile["recipe"],
            profile["environment"],profile["source"])!=("candidate4-online-levels-v1",args.stage,args.arm,
                                                      args.seed,recipe(args.arm),environment(),sources()):
        raise ValueError("Frozen online training configuration or runtime was changed")
    if (Path(profile["data"]["path"])!=datadir/"complete.json" or
            profile["contract"]!=ref(CONTRACT) or profile["contract"]["sha256"]!=CONTRACT_SHA):
        raise ValueError("Frozen TRAIN source or contract changed")
    verify_ref(profile["data"])
    initial=verify_ref(profile["initial_actor"])
    if (initial["path"],initial["sha256"])!=(str(TASK/f"runs/raw-mechanism-v1/reversal-s{args.seed}/weights.pt"),ACTORS[args.seed]):
        raise ValueError("Warm actor changed since registration")
    exp=profile["seed_expansion"]
    if expansion_receipt(args.seed,exp["path"] if exp else None)!=exp:
        raise PermissionError("Previously bound TUNE eligibility no longer matches the frozen expansion gate")
    if profile["public_vlm"]!=public_binding():
        raise ValueError("Published raw ReCogDrive weights have changed")
    return profile,ref(p)


def train_body(args,root,datadir,rank,world,local,device):
    if rank==0:
        profile,profile_ref=validated_profile(root,datadir,args)
    if world>1:
        dist.barrier()
    if rank!=0:
        profile=read_json(root/"profile.json")
        profile_ref=ref(root/"profile.json")
    data=OnlineData(datadir,args.stage,verify=rank==0)
    if (data.binding,profile["train_images_per_epoch"],profile["gpus"])!=(profile["data"],data.count,world):
        raise ValueError("Training launch differs from the frozen data or DDP world")
    cfg=profile["recipe"]
    order,expo=data.exposure(cfg)
    steps=profile["updates_per_epoch"]
    global_batch=world*BATCH_LOCAL
    if (data.count+global_batch-1)//global_batch!=steps:
        raise ValueError("Step schedule does not match the immutable one-pass exposure")
    last=root/"epoch-0001"
    if last.is_dir():
        r=read_json(last/"receipt.json")
        rr=saved_receipt(last,profile_ref,expo,r["initial_adapters"],profile,verify_files=rank==0)
        if rank==0:
            release_run(root,profile_ref,rr,profile)
        if world>1:
            dist.barrier()
        return
    if (root/"complete.json").is_file():
        raise ValueError("An existing completion requires its bound final epoch")
    torch.manual_seed(cfg["model_seed"])
    torch.cuda.manual_seed_all(cfg["model_seed"])
    for wave in range(0,world,cfg["load_group"]):
        if wave<=rank<wave+cfg["load_group"]:
            model=OnlineLevels.from_actor(Path(profile["initial_actor"]["path"]),device,
                                          root/f"cache-rank-{rank:02d}",cfg["adapter"])
        if world>1:
            dist.barrier()
    initial=adapter_state(model)
    replica_signature(model,device,world)
    if initial["b"]["nonzero"]!=0 or initial["a"]["nonzero"]==0:
        raise ValueError("The frozen adapter initialization is not the registered random A and zero B")
    adapter_params=list(model.trainable_adapters().values())
    actor_params=list(model.actor.parameters())
    trainable=[*adapter_params,*actor_params]
    if sum(p.requires_grad for p in model.parameters())!=len(trainable):
        raise ValueError("Trainable gradients must be limited to LoRA and the action head")
    optimizer=torch.optim.AdamW([{"params":adapter_params,"lr":cfg["lora_lr"]},
                                 {"params":actor_params,"lr":cfg["actor_lr"]}],weight_decay=cfg["weight_decay"])
    completed,sums,previous_seconds,previous_memory=load_recovery(root,profile_ref,expo,initial,profile,
                                                                  model,optimizer,rank,device)
    if completed:
        replica_signature(model,device,world)
    wrapped=(DistributedDataParallel(model,device_ids=[local],output_device=local,broadcast_buffers=False,
                                     find_unused_parameters=False) if world>1 else model)
    bank=torch.from_numpy(np.array(data.arrays["bank"],copy=True)).to(device)
    if rank==0:
        (root/"recovery").mkdir(exist_ok=True)
    started=monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    partial=torch.zeros(len(METRICS),device=device,dtype=torch.float32)
    dummy_count=0
    model.train()
    with data.observations.open("rb") as stream:
        for n in range(completed+1,steps+1):
            scale=multiplier(n,cfg)
            for group,peak in zip(optimizer.param_groups,(cfg["lora_lr"],cfg["actor_lr"]),strict=True):
                group["lr"]=peak*scale
            batch=order[(n-1)*global_batch:n*global_batch]
            own,valid=local_batch(batch,rank)
            dummy_count+=int(valid==0)
            cases=[data.case(p,stream) for p in own]
            optimizer.zero_grad(set_to_none=True)
            total,extras=wrapped(cases,data.targets(own,device,bank),cfg["objective"])
            (total*ddp_weight(world,valid,len(batch))).backward()
            grad=torch.nn.utils.clip_grad_norm_(trainable,cfg["clip"],error_if_nonfinite=True)
            optimizer.step()
            partial[:5]+=torch.stack((total.detach(),*(x.detach() for x in extras))) * valid
            partial[5]+=grad.detach()/world
            if n%cfg["recovery_every"]==0 or n==steps:
                final=n==steps
                global_stats=scalar_sum(partial,world).detach().cpu().numpy()
                sums+=global_stats
                partial.zero_()
                torch.cuda.synchronize(device)
                elapsed=scalar_sum(torch.tensor(monotonic()-started,device=device),world,dist.ReduceOp.MAX).item()+previous_seconds
                memory=max(previous_memory,scalar_sum(torch.tensor(torch.cuda.max_memory_reserved(device)/2**30,
                                                                    device=device),world,dist.ReduceOp.MAX).item())
                count=int(scalar_sum(torch.tensor(dummy_count,device=device,dtype=torch.int32),world).item())
                state=rng_state(device,world)
                signature=replica_signature(model,device,world)
                active=min(n*global_batch,data.count)
                if rank==0:
                    expected=max(0,world-(len(batch)+BATCH_LOCAL-1)//BATCH_LOCAL) if final else 0
                    if count!=expected:
                        raise ValueError("Dummy photo count disagrees with the registered tail partition")
                    current=adapter_state(model)
                    if final:
                        check_post_weights(current,initial,profile)
                    rr={"status":"complete" if final else "recovery","epoch":1,"profile_sha256":profile_ref["sha256"],
                        "exposure_sha256":expo,"replica_parameters_equal":True,"trainable_weights_sha256":signature,
                        "training_images":active,"updates":n,"ddp_world":world,"seconds":elapsed,"peak_reserved_gib":memory,
                        "per_card_images_per_second":active/elapsed/world,
                        "last_minibatch_images":len(batch),"tail_images":profile["tail_images"],
                        "dummy_photo_forwards":count,"cumulative_metrics":sums.tolist(),
                        "means":dict(zip(METRICS,(sums/np.asarray([active]*5+[n],dtype=np.float32)).tolist(),strict=True)),
                        "initial_adapters":initial,"final_adapters":current,
                        "last_actor_lr":optimizer.param_groups[1]["lr"],"last_lora_lr":optimizer.param_groups[0]["lr"]}
                    save_checkpoint(last if final else root/"recovery"/f"step-{n:06d}",model,optimizer,state,profile,rr)
                    if final:
                        release_run(root,profile_ref,rr,profile)
                    print(json.dumps({k:rr[k] for k in ("updates","training_images","seconds","peak_reserved_gib",
                                                         "dummy_photo_forwards","per_card_images_per_second")}),flush=True)
                if world>1:
                    dist.barrier()


def train(args):
    root,datadir,expected=layout(args.stage,args.arm,args.seed)
    rank,world,local=(int(os.environ.get(k,d)) for k,d in (("RANK",0),("WORLD_SIZE",1),("LOCAL_RANK",0)))
    if world!=expected or not 0<=local<torch.cuda.device_count():
        raise ValueError("Use exactly the registered local accelerator count")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_device(local)
    device=torch.device("cuda",local)
    lock=None
    try:
        if rank==0:
            lock=(root/"train.lock").open("a")
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if world>1:
            dist.init_process_group("nccl")
        train_body(args,root,datadir,rank,world,local,device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        if lock is not None:
            lock.close()


def check_pairs(args):
    reports={}
    shared=None
    for arm in ARMS:
        root,_,_=layout(args.stage,arm,args.seed)
        finish=read_json(root/"complete.json")
        profile=read_json(root/"profile.json")
        if finish["status"]!="complete" or verify_ref(finish["profile"])!=ref(root/"profile.json"):
            raise ValueError("Missing complete four-arm profile")
        saved=read_json(Path(verify_ref(finish["last_epoch"])["path"]))
        final=verify_ref(finish["deployment_weights"])
        pkg=torch.load(final["path"],map_location="cpu",weights_only=True)
        actor_start=torch.load(profile["initial_actor"]["path"],map_location="cpu",weights_only=True)
        if not any(not torch.equal(v,actor_start["state_dict"][k]) for k,v in pkg["head"].items()):
            raise ValueError("A completed train arm did not actually change the action head")
        state={}
        for part in ("a","b"):
            h=hashlib.sha256()
            count=0
            for key,tensor in sorted(pkg["lora"].items()):
                if key.endswith("."+part):
                    a=tensor.cpu().contiguous().numpy()
                    h.update(key.encode("ascii")+b"\0")
                    h.update(memoryview(a).cast("B"))
                    count+=int(np.count_nonzero(a))
            state[part]={"sha256":h.hexdigest(),"nonzero":count}
        if state!=saved["final_adapters"]:
            raise ValueError("Final adapter tensor bytes disagree with their receipt")
        check_post_weights(state,saved["initial_adapters"],profile)
        identity=(profile["initial_actor"],profile["data"],saved["initial_adapters"],saved["exposure_sha256"])
        if shared is not None and shared!=identity:
            raise ValueError("Four arms no longer share initialization, input source, A/B or exposure")
        shared=identity
        reports[arm]=dict(profile=finish["profile"],weights=final,epoch=finish["last_epoch"],
                          updated_adapter=state["b"]["nonzero"]>0,dummy_photo_forwards=saved["dummy_photo_forwards"])
    name=RUNTIME/("lora_vlm_online_levels_gate" if args.stage=="gate" else "lora_vlm_online_levels_pairing")
    name.mkdir(parents=True,exist_ok=True)
    path=name/f"paired-s{args.seed}.json"
    rr=dict(status="COMPLETE_MATCHED_ONLINE_FOUR_ARMS",stage=args.stage,seed=args.seed,arms=reports,
            initial_adapter_A_sha256=shared[2]["a"]["sha256"],initial_B_zero=True,exposure_sha256=shared[3],
            contract_sha256=CONTRACT_SHA,head_control_A_identical=True)
    if path.exists() and read_json(path)!=rr:
        raise ValueError("The existing four-arm terminal proof differs")
    if not path.exists():
        json_write(path,rr)
    print(path,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("freeze","train","check-pairs"):
        a=sub.add_parser(name)
        a.add_argument("--stage",required=True,choices=("gate","full"))
        a.add_argument("--seed",type=int,default=1,choices=(1,2,3))
        if name!="check-pairs":
            a.add_argument("--arm",required=True,choices=ARMS)
        if name=="freeze":
            a.add_argument("--expansion-receipt",type=Path)
    args=p.parse_args()
    if args.stage=="gate" and args.seed!=1:
        p.error("The four-frame engineering gate is only for the registered seed-1 actor")
    {"freeze":freeze,"train":train,"check-pairs":check_pairs}[args.command](args)


if __name__=="__main__":
    main()
