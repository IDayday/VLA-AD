"""Engineering-only 16-PPU full/partial update test from the real complete TRAIN menu."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import torch

import online_levels_train as trainer
from features_data import read_json
from lora_vlm_eval_model import bind_run, verify_pair
from lora_vlm_data import json_write, ref, signed
from node import identity as node_identity


ROOT=trainer.RUNTIME/"lora_vlm_online_levels_16gate"
STAGE="dlc-gate"
ARMS=("joint-rank","head-rank")
SELECT=np.linspace(0,trainer.TRAIN_ROWS-1,53,dtype=np.int64)
DATA=trainer.RUNTIME/"lora_vlm_online_levels_inputs"
SOURCE=Path(__file__).resolve()
LAUNCHER=SOURCE.with_suffix(".sh")
BASE_DATA=trainer.OnlineData
BASE_LAYOUT=trainer.layout
BASE_SOURCES=trainer.sources
TRACE_ARM=None


def names(arm):
    return ROOT/f"lora_vlm_online_{arm}_s1"


def seal(path, value):
    if path.exists():
        if read_json(path)!=value:
            raise ValueError(f"An existing engineering witness differs: {path}")
    else:
        json_write(path,value)


def select_from(full):
    by_id=np.empty(trainer.TRAIN_ROWS,dtype=np.int64)
    by_id[full.rows]=np.arange(trainer.TRAIN_ROWS)
    positions=by_id[SELECT]
    if not np.array_equal(full.rows[positions],SELECT):
        raise ValueError("The original 53 selected catalog rows no longer join the full TRAIN menu")
    return positions


def selected_receipt(full,positions):
    tokens=full.tokens[positions]
    return dict(status="FROZEN_REAL_53_TRAIN_DLC_GATE",engineering=True,contract_sha256=trainer.CONTRACT_SHA,
                data=full.binding,catalog_rows=SELECT.tolist(),tokens=tokens.tolist(),
                selector="floor(linspace(0,85812,53)); no labels used for selection",
                world=16,step_real_images=[32,21],dummy_images=[0,5],
                base_trainer=ref(SOURCE.with_name("online_levels_train.py")),gate_source=ref(SOURCE),launch_source=ref(LAUNCHER))


def prepare():
    data=BASE_DATA(DATA,"full",verify=True)
    positions=select_from(data)
    ROOT.mkdir(parents=True,exist_ok=True)
    seal(ROOT/"selection.json",selected_receipt(data,positions))
    print(json.dumps({"selection":ref(ROOT/"selection.json"),"rows":len(positions),"scope":"engineering"}),flush=True)


def layout(stage,arm,seed):
    if stage==STAGE and seed==1 and arm in ARMS:
        return names(arm),DATA,16
    return BASE_LAYOUT(stage,arm,seed)


def sources():
    return BASE_SOURCES()+[ref(SOURCE),ref(LAUNCHER),ref(ROOT/"selection.json")]


class Subset(BASE_DATA):
    def __init__(self,root,stage,verify=False):
        self._seen=None
        if stage!=STAGE:
            raise ValueError("The 53-scene data class is reserved for the engineering gate")
        super().__init__(root,"full",verify)
        positions=select_from(self)
        if read_json(ROOT/"selection.json")!=selected_receipt(self,positions):
            raise ValueError("The sealed 53 real identities or source bytes changed")
        for k in ("rows","tokens","ids","q","teacher_slot","gt"):
            self.arrays[k]=self.arrays[k][positions]
        self.rows=self.arrays["rows"]
        self.tokens=self.arrays["tokens"]
        self.count=len(positions)
        if TRACE_ARM is not None:
            self._seen=[]
            work=names(TRACE_ARM)
            prior=sorted((work/"recovery").glob("step-??????"))
            self._step=int(prior[-1].name.rsplit("-",1)[1]) if prior else 0
            self._order,self._exposure=self.exposure(trainer.recipe(TRACE_ARM))
            self._rank=int(os.environ["RANK"])
            self._node=node_identity()
            self._hardware=read_json(work/"hardware.json")
            self._trace=work/"physical-rank-traces"
            self._trace.mkdir(exist_ok=True)

    def case(self,position,stream):
        value=super().case(position,stream)
        if self._seen is not None:
            self._seen.append((int(position),value["token"],int(value["index"]),value["images"][0]))
        return value

    def targets(self,positions,device,bank):
        self._step+=1
        step=self._step
        batch=self._order[(step-1)*32:step*32]
        chosen,valid=trainer.local_batch(batch,self._rank)
        seen=self._seen
        if (not np.array_equal(chosen,positions) or [r[0] for r in seen]!=list(positions)
                or [r[1] for r in seen]!=self.tokens[positions].tolist()):
            raise ValueError("Actual causal camera exposure differs from the frozen engineering course")
        self._seen=[]
        visibility=self._hardware["cards"][self._rank]
        proof=dict(step=step,rank=self._rank,local_rank=int(os.environ["LOCAL_RANK"]),node=self._node,
                   physical=visibility,exposure_sha256=self._exposure,
                   real_count=valid,image_forwards=len(seen),ddp_scalar_weight=trainer.ddp_weight(16,valid,len(batch)),
                   menu_ids_sha256=hashlib.sha256(self.arrays["ids"][positions].astype("<i4").tobytes()).hexdigest(),
                   observed=[dict(catalog_row=int(self.rows[p]),token=t,global_index=i,image=img,dummy=valid==0) for p,t,i,img in seen])
        seal(self._trace/f"step-{step:02d}-rank-{self._rank:02d}.json",proof)
        return super().targets(positions,device,bank)


def patch(arm=None):
    global TRACE_ARM
    TRACE_ARM=arm
    trainer.layout=layout
    trainer.OnlineData=Subset
    trainer.sources=sources
    trainer.RECOVERY_EVERY=1


def hardware():
    node=node_identity()
    roster=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if len(roster)!=16 or len(set(roster))!=16 or not all(roster) or torch.cuda.device_count()!=16:
        raise ValueError("Engineering stage requires an explicitly visible sixteen-device allocation")
    text=subprocess.run(["ppu-smi","--query-ppu=index,uuid,pci.bus_id,memory.used,memory.total",
                         "--format=csv,noheader,nounits"],capture_output=True,text=True,check=True).stdout
    bus={}
    for line in text.splitlines():
        index,uuid,pci,_,total=[v.strip() for v in line.split(",")]
        item=dict(index=index,uuid=uuid,pci_bus=pci,total_mib=int(total))
        bus[index]=item
        bus[uuid]=item
    cards=[]
    for i,visible in enumerate(roster):
        name=torch.cuda.get_device_name(i)
        if name!="PPU-ZW810E" or visible not in bus:
            raise ValueError("A logical rank did not resolve to the registered physical PPU class")
        cards.append({"visible":visible,"name":name,**bus[visible]})
    if len({a["uuid"] for a in cards})!=16 or len({a["pci_bus"] for a in cards})!=16:
        raise ValueError("The 16 ranks do not bind distinct physical cards")
    return dict(node=node,cards=cards,local_world=16,engineering=True)


def run_freeze(arm):
    prepare()
    patch()
    proof=hardware()
    out=names(arm)
    out.mkdir(parents=True,exist_ok=True)
    seal(out/"hardware.json",proof)
    trainer.freeze(SimpleNamespace(stage=STAGE,arm=arm,seed=1,expansion_receipt=None))


def run_train(arm):
    meta=read_json(names(arm)/"hardware.json")
    rank,world,local=(int(os.environ[k]) for k in ("RANK","WORLD_SIZE","LOCAL_RANK"))
    if ((world,int(os.environ["LOCAL_WORLD_SIZE"]))!=(16,16) or rank!=local or not 0<=rank<16 or
            node_identity()!=meta["node"] or os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")!=[r["visible"] for r in meta["cards"]]
            or torch.cuda.get_device_name(local)!=meta["cards"][rank]["name"]):
        raise ValueError("Unexpected local rank-to-physical PPU execution binding")
    patch(arm)
    trainer.train(SimpleNamespace(stage=STAGE,arm=arm,seed=1))


def adapter_bytes(value):
    result={}
    for part in ("a","b"):
        h=hashlib.sha256()
        nonzero=0
        for name,x in sorted(value["lora"].items()):
            if name.endswith("."+part):
                a=x.cpu().contiguous().numpy()
                h.update(name.encode("ascii")+b"\0")
                h.update(memoryview(a).cast("B"))
                nonzero+=int(np.count_nonzero(a))
        result[part]=dict(nonzero=nonzero,sha256=h.hexdigest())
    return result


def verify_trace(arm, data, layout_data, initial, final):
    directory=names(arm)
    order,expo=data.exposure(trainer.recipe(arm))
    if expo!=initial["exposure_sha256"] or expo!=final["exposure_sha256"]:
        raise ValueError("The two attended steps changed exposure")
    evidence=[]
    for step,goal in enumerate(((32,0),(21,5)),1):
        b=order[(step-1)*32:step*32]
        expected,seen=[],[]
        digests={}
        for rank,device in enumerate(layout_data["cards"]):
            path=directory/"physical-rank-traces"/f"step-{step:02d}-rank-{rank:02d}.json"
            r=read_json(path)
            chosen,valid=trainer.local_batch(b,rank)
            if ((r["step"],r["rank"],r["local_rank"],r["node"],r["physical"],r["exposure_sha256"],r["real_count"],
                  r["image_forwards"],r["ddp_scalar_weight"])!=(step,rank,rank,layout_data["node"],device,expo,valid,
                                                             len(chosen),trainer.ddp_weight(16,valid,len(b)))):
                raise ValueError("Physical rank, actual local batch size or DDP normalization changed")
            with data.observations.open("rb") as stream:
                cases=[data.case(i,stream) for i in chosen]
            want=[dict(catalog_row=int(data.rows[i]),token=case["token"],global_index=int(case["index"]),
                       image=case["images"][0],dummy=valid==0) for i,case in zip(chosen,cases,strict=True)]
            if r["observed"]!=want or r["menu_ids_sha256"]!=hashlib.sha256(data.arrays["ids"][chosen].astype("<i4").tobytes()).hexdigest():
                raise ValueError("The forwarded photo, raw scene index or label menu changed")
            expected.extend(x["token"] for x in want if not x["dummy"])
            seen.extend(x["token"] for x in want if x["dummy"])
            digests[path.name]=ref(path)["sha256"]
        if (len(expected),len(seen))!=goal or expected!=data.tokens[b].tolist() or len(set(expected))!=len(expected):
            raise ValueError("Registered real exposure was duplicated or a dummy was counted")
        evidence.append(dict(step=step,training_tokens=expected,dummy_forward_tokens=seen,
                             rank_trace_sha256=digests,real_images=goal[0],dummy_images=goal[1]))
    return evidence


def verify():
    patch()
    data=Subset(DATA,STAGE,verify=True)
    outputs={}
    profiles={}
    heads={}
    before=None
    layouts=None
    for arm in ARMS:
        path=names(arm)
        profile=read_json(path/"profile.json")
        if (profile["stage"],profile["seed"],profile["gpus"],profile["train_images_per_epoch"],profile["updates_per_epoch"],
                profile["tail_images"],profile["source"],profile["data"])!=(STAGE,1,16,53,2,21,sources(),data.binding):
            raise ValueError("A formal or mismatched training run cannot substitute for this 53-scene gate")
        profiles[arm]=bind_run(path,profile["public_vlm"])
        physical=read_json(path/"hardware.json")
        if layouts is not None and layouts!=physical:
            raise ValueError("The compared gate arms did not use the same node and physical PPU roster")
        layouts=physical
        first=path/"recovery/step-000001"
        last=path/"epoch-0001"
        receipts=[]
        for i,where in enumerate((first,last),1):
            receipt=read_json(where/"receipt.json")
            imgs=32 if i==1 else 53
            if ((receipt["ddp_world"],receipt["replica_parameters_equal"],receipt["updates"],receipt["training_images"],
                 receipt["last_minibatch_images"],receipt["dummy_photo_forwards"])!=(16,True,i,imgs,32 if i==1 else 21,0 if i==1 else 5)):
                raise ValueError("First or tail update did not visit the expected scenes")
            for item in receipt["files"]:
                signed(where/item["name"],item["sha256"])
            pkg=torch.load(where/"weights.pt",map_location="cpu",weights_only=True)
            state=adapter_bytes(pkg)
            if state!=receipt["final_adapters"]:
                raise ValueError("Saved adapter tensors disagree with the first or final update receipt")
            trainer.check_post_weights(state,receipt["initial_adapters"],profile)
            if before is not None and before!=receipt["initial_adapters"]:
                raise ValueError("The paired gate changed identical A or zero B initialization")
            before=receipt["initial_adapters"]
            if i==1:
                heads[arm]=pkg["head"]
            receipts.append(receipt)
        proof=verify_trace(arm,data,physical,*receipts)
        outputs[arm]=dict(steps=proof,profile=ref(path/"profile.json"),
                          hardware=ref(path/"hardware.json"),replica_sha_each_step=[r["trainable_weights_sha256"] for r in receipts],
                          first_checkpoint=ref(first/"receipt.json"),last_checkpoint=ref(last/"receipt.json"),
                          cumulative_measured_seconds=[r["seconds"] for r in receipts],
                          first_full_update_seconds=receipts[0]["seconds"],
                          final_peak_reserved_gib=receipts[-1]["peak_reserved_gib"])
    verify_pair(profiles)
    paired_steps=zip(*(outputs[arm]["steps"] for arm in ARMS),strict=True)
    if any(a[k]!=b[k] for a,b in paired_steps for k in ("training_tokens","dummy_forward_tokens")):
        raise ValueError("Head and joint arms had different recorded inputs")
    a,b=(heads[key] for key in ARMS)
    if set(a)!=set(b) or any(a[k].shape!=b[k].shape or a[k].dtype!=b[k].dtype for k in a):
        raise ValueError("Same-loss head state shape or dtype changed")
    same_head=all(torch.equal(a[k],b[k]) for k in a)
    head_delta=max(float((a[k].double()-b[k].double()).abs().max()) for k in a)
    record=dict(status="PASS_REAL_16_PPU_ONLINE_LEVELS_TAIL_GATE",engineering=True,contract_sha256=trainer.CONTRACT_SHA,
                selection=ref(ROOT/"selection.json"),hardware=layouts,arms=outputs,
                first_step_same_loss_head_bitwise_equal=same_head,first_step_head_max_abs_delta=head_delta,
                same_initial_A_sha256=before["a"]["sha256"],source=sources(),raw_training_exposures=53,
                dummy_photo_forwards=5,formal_training_result=False)
    seal(ROOT/"complete.json",record)
    print(ROOT/"complete.json",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","freeze","train","verify"))
    p.add_argument("--arm",choices=ARMS)
    a=p.parse_args()
    if (a.mode in ("freeze","train")) != (a.arm is not None):
        p.error("Specify a training arm only for freeze or train")
    if a.mode=="prepare":
        prepare()
    elif a.mode=="freeze":
        run_freeze(a.arm)
    elif a.mode=="train":
        run_train(a.arm)
    else:
        verify()


if __name__=="__main__":
    main()
