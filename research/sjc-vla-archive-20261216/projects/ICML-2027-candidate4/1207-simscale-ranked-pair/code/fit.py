"""Co-train the existing reference heads and W4S winner heads on real plus SimScale."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np

from source import COHORT, HOME, ORIGINAL, read, write
from capture import ROOT as CAPTURE, digest

DATA = HOME/"results/simscale-training"
FEATURES = ORIGINAL/"runtime/edge-full-controls/source-v1"
OLD_TEACHER = ORIGINAL/"runtime/edge-proposal-transfer/full/labels"
WINNERS = (271071,271072,271073,271074)
REFS = (270991,270992,270993)
CALIBRATORS = (271011,271012)
ASSETS = ORIGINAL/"runtime/edge-target-explore/human-same-anchor-ab/numeric-assets.json"
SHAPES = {"z":((132,2048),np.uint16), "q":((2048,),np.uint16), "aux":((24,),np.float32), "gt":((8,3),np.float32),
          "proposals":((64,8,3),np.float32), "logits":((64,6),np.float32),
          "selected":((2,),np.int64)}


def pack(scope):
    count = read(COHORT/"manifest.json")["shards"] if scope=="full" else 1
    batches, total = [], 0
    for shard in range(count):
        key = f"shard-{shard:02}" if scope=="full" else scope
        parts = [CAPTURE/k/key for k in ("features","teacher")]
        receipts = [read(p/"complete.json") for p in parts]
        if any(not value["usable"] for value in receipts):
            raise ValueError(f"Empty certified physical source subset: {key}")
        for path in sorted(parts[0].glob("rank-*-*.npz")):
            other = parts[1]/path.name
            for one in (path,other):
                rec=read(one.with_suffix(".json"))
                if digest(one)!=rec["array_sha256"]:
                    raise ValueError(f"Changed physical capture: {one}")
            with np.load(path,allow_pickle=False) as a,np.load(other,allow_pickle=False) as b:
                common,i,j=np.intersect1d(a["keys"],b["keys"],return_indices=True)
                if len(common):
                    if not np.array_equal(a["ids"][i],b["ids"][j]):
                        raise ValueError("Scientific supervision crossed scene IDs")
                    batches.append((path,other,i,j))
                    total+=len(common)
    out = DATA/scope
    out.mkdir(exist_ok=True,parents=True)
    g2 = ("z","q","aux","gt")
    world = ("proposals","logits","selected")
    files = {k:np.lib.format.open_memmap(out/(k+".npy"),mode="w+",dtype=dtype,shape=(total,*shape))
             for k,(shape,dtype) in SHAPES.items()}
    ids = set()
    start = 0
    for path,other,i,j in batches:
        n=len(i)
        with np.load(path,allow_pickle=False) as a,np.load(other,allow_pickle=False) as b:
            keys = set(a["keys"][i])
            if len(keys)!=n or ids&keys:
                raise ValueError("Duplicate derived clip family/variant")
            ids |= keys
            for k in g2:
                files[k][start:start+n] = a[k][i]
            for k in world:
                files[k][start:start+n] = b[k][j]
        start+=n
    for v in files.values():
        v.flush()
    for k in ("gt","aux","proposals","logits"):
        if not np.isfinite(files[k]).all():
            raise ValueError(f"Nonfinite {k}")
    if np.any((files["selected"] < 0) | (files["selected"] >= 64)):
        raise ValueError("Invalid original World4Scorer v1/v2 choice")
    write(out/"complete.json",{"scope":scope,"rows":total,"unique_derived_cases":len(ids),
                               "source_manifest_sha256":digest(COHORT/"manifest.json"),
                               "file_shapes":{k:list(arr.shape) for k,arr in files.items()}})
    print("matched SimScale features/supervision",scope,total,flush=True)


def train_save(path, obj):
    import torch

    with NamedTemporaryFile(dir=path.parent,delete=False) as temp:
        draft=Path(temp.name)
        try:
            torch.save(obj,temp)
            temp.flush()
            os.fsync(temp.fileno())
            draft.replace(path)
        finally:
            draft.unlink(missing_ok=True)


def train(seed,scope):
    import torch

    sys.path.insert(0,str(ORIGINAL/"src"))
    from direct_actor import trajectory_loss
    from edge_proposals.model import ProposalHead, encode, features, loss
    from edge_proposals.data import teacher_values
    from edge_student.model import TrajectoryHead

    sys.path.insert(0,str(ORIGINAL/"src/edge_full_controls"))
    original_source = sys.modules.pop("source")
    try:
        from features import bound_train
    finally:
        sys.modules["source"] = original_source

    torch.set_num_threads(1)
    if torch.cuda.device_count()!=1:
        raise ValueError("Each fit lane has one explicitly granted accelerator")
    device=torch.device("cuda:0")
    root=DATA/scope
    proof=read(root/"complete.json")
    n=int(proof["rows"])
    real,_,_,real_hash=bound_train("sft-g2","fit")
    real_sizes=len(real.tokens)
    if real_sizes!=72075:
        raise ValueError("Original source A expected in the real data branch")
    refs = seed in REFS
    bsize=32 if refs else 64
    epochs=12 if scope=="full" else 1
    real_size=real_sizes if scope=="full" else 32
    synth={key:np.load(root/(key+".npy"),mmap_mode="r") for key in SHAPES}
    real_aux=np.load(FEATURES/"fit-aux.npy",mmap_mode="r")
    original_gt=np.load(FEATURES/"gt.npy",mmap_mode="r")
    total=real_size+n
    orig={}
    if not refs:
        orig={k:np.load(OLD_TEACHER/(k+".npy"),mmap_mode="r") for k in ("poses","values","selected")}
        tokens=np.load(OLD_TEACHER/"tokens.npy")
        if not np.array_equal(tokens,real.tokens):
            raise ValueError("Real teacher and feature order differ")
    torch.manual_seed(seed)
    if refs:
        model=TrajectoryHead(192).to(device)
    else:
        # As in the original W4S recipe, fit the 23-D conditional template ridge
        # to the mixture; trajectory and two score columns keep their original losses.
        lhs=torch.zeros((23,23),dtype=torch.float64,device=device)
        rhs=torch.zeros((23,64*8*4),dtype=torch.float64,device=device)
        for au,pose in ((real_aux[:real_size],orig["poses"][:real_size]),(synth["aux"],synth["proposals"])):
            for i in range(0,len(au),256):
                x=features(torch.as_tensor(np.array(au[i:i+256]),device=device)).double()
                y=encode(torch.as_tensor(np.array(pose[i:i+256]),device=device)).flatten(1).double()
                lhs+=x.T@x
                rhs+=x.T@y
        ridge=lhs.diagonal().clamp_min(total*1e-5)*.01
        ridge[0]=1e-7
        basis=torch.linalg.solve(lhs+torch.diag(ridge),rhs).float().reshape(23,64,8,4)
        model=ProposalHead(basis).to(device)
    folder=HOME/"weights"/scope/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    latest=folder/"train-state.pt"
    weights=folder/"weights.pt"
    identity={"seed":seed,"real_rows":real_size,"synthetic_rows":n,"real_features":real_hash,
              "synth_complete":digest(root/"complete.json"),"batch":bsize,"epochs":epochs,
              "method":"bc" if refs else "winner","program_sha256":digest(Path(__file__))}
    if (folder/"complete.json").is_file():
        receipt=read(folder/"complete.json")
        if receipt["identity"]!=identity or receipt["sha256"]!=digest(weights):
            raise ValueError("Different finished checkpoint")
        return
    optimiser=torch.optim.AdamW(model.parameters(),lr=.00032,weight_decay=.015)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, math.ceil(total/bsize)*epochs,eta_min=.000032)
    first, history=0,[]
    if latest.exists():
        chk=torch.load(latest,map_location=device,weights_only=True)
        if chk["identity"]!=identity:
            raise ValueError("Cannot resume changed training")
        model.load_state_dict(chk["model"])
        optimiser.load_state_dict(chk["optimizer"])
        schedule.load_state_dict(chk["schedule"])
        history=chk["history"]
        first=chk["epoch"]
    # Pin the same real feature view as training, while using indexed reads for the larger joint corpus.
    for epoch in range(first,epochs):
        indices=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(total)
        total_loss=torch.zeros((),device=device)
        for start in range(0,total,bsize):
            group=indices[start:start+bsize]
            real_rows=group[group<real_size]
            synth_rows=group[group>=real_size]-real_size
            parts=[]
            if len(real_rows):
                batch=real.gather(real_rows)
                item={"z":batch["z"],"q":batch["query"],"aux":torch.from_numpy(real_aux[real_rows])}
                if item["z"].dtype==torch.uint16:
                    item["z"]=item["z"].view(torch.bfloat16)
                    item["q"]=item["q"].view(torch.bfloat16)
                if refs:
                    item["gt"]=torch.from_numpy(original_gt[real_rows])
                else:
                    item.update({key:torch.from_numpy(orig[key][real_rows]) for key in orig})
                parts.append(item)
            if len(synth_rows):
                item={k:torch.from_numpy(synth[k][synth_rows]) for k in ("z","q","aux")}
                for k in ("z","q"):
                    item[k]=item[k].view(torch.bfloat16)
                if refs:
                    item["gt"]=torch.from_numpy(synth["gt"][synth_rows])
                else:
                    authored=teacher_values(synth["logits"][synth_rows])
                    item.update(poses=torch.from_numpy(synth["proposals"][synth_rows]),
                                values=torch.from_numpy(authored),selected=torch.from_numpy(synth["selected"][synth_rows]))
                parts.append(item)
            if len(parts)==1:
                batch={k:v.to(device) for k,v in parts[0].items()}
            else:
                positions=np.concatenate((np.flatnonzero(group<real_size),np.flatnonzero(group>=real_size)))
                order=torch.from_numpy(positions.argsort())
                batch={k:torch.cat([p[k] for p in parts]).index_select(0,order).to(device) for k in parts[0]}
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                y=model(batch["z"],batch["q"],batch["aux"])
                value=(trajectory_loss(y,batch["gt"]) if refs else
                       loss("winner",*y,batch["poses"],batch["selected"],batch["values"],None))
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1. if refs else 5.,error_if_nonfinite=True)
            optimiser.step()
            schedule.step()
            total_loss+=value.detach()*len(group)
        history.append(float(total_loss)/total)
        train_save(latest,{"identity":identity,"model":model.state_dict(),"optimizer":optimiser.state_dict(),
                           "schedule":schedule.state_dict(),"epoch":epoch+1,"history":history})
        print(seed,epoch+1,history[-1],flush=True)
    train_save(weights,{k:v.cpu() for k,v in model.state_dict().items()})
    write(folder/"complete.json",{"identity":identity,"sha256":digest(weights),"history":history})


def grid(scope):
    import torch

    devices = os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")
    expected = 1 if scope=="smoke" else 16
    if len(set(devices))!=expected or torch.cuda.device_count()!=expected:
        raise ValueError("Use the DSW smoke or the assigned sixteen-PPU node")
    roster = (*WINNERS,*REFS) if scope!="smoke" else (REFS[0],WINNERS[0])

    def lane(item):
        rank,seed=item
        path=HOME/"logs"/f"fit-{scope}-{seed}.log"
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank % len(devices)],OMP_NUM_THREADS="1",
                 OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
        with path.open("ab") as log:
            subprocess.run([sys.executable,"-Bu",__file__,"train",scope,"--seed",str(seed)],check=True,env=env,
                           stdout=log,stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(expected) as pool:
        list(pool.map(lane,enumerate(roster)))


def assets(scope):
    source=read(ASSETS)

    def ref(seed):
        p=HOME/"weights"/scope/str(seed)/"weights.pt"
        receipt=read(p.with_name("complete.json"))
        if digest(p)!=receipt["sha256"]:
            raise ValueError(f"Missing verified SimScale head {seed}")
        return {"path":str(p),"sha256":receipt["sha256"]}

    source["human_reference_weights"]=[ref(seed) for seed in REFS]
    source["human_reference_weights_only"]=False
    source["reference_training_supervision"]="recorded human trajectories and SimScale pseudo-expert trajectories"
    for seed in WINNERS:
        source["six_geometry_and_score_weights"][str(seed)] = ref(seed)
    write(HOME/"inputs/synthetic-expanded-assets.json",source)
    write(HOME/"records/synthetic-weight-scope.json",{"updated_reference_heads":list(REFS),
        "updated_w4s_winner_heads":list(WINNERS),"retained_native_calibrated_heads":list(CALIBRATORS),
        "scope":"synthetic co-training of original supervised generators/references; calibrated first two held fixed pending matching native targets"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("pack","train","grid","assets"))
    parser.add_argument("scope",choices=("smoke","gate","full"))
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    if args.action=="train":
        train(args.seed,args.scope)
    else:
        {"pack":pack,"grid":grid,"assets":assets}[args.action](args.scope)
