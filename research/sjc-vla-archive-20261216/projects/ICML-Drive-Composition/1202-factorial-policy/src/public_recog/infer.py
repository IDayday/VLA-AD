"""Fresh public ReCogDrive-2B checkpoint predictions on identical verified camera features."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import pickle
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[2]
WS=ROOT.parents[1]
RECOG=WS/"ReCogDrive"
OLD=RECOG/"1010-il_baseline"
BASE=RECOG/"1016-rl_representation_analysis"
ALPA=WS/"Alpamayo/1121-first-baselines/work"
PUBLIC=Path("/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive")
RUNTIME=ROOT/"results/public_recog/runtime"
MANIFEST=OLD/"manifests/input_features.csv"
CONFIG=BASE/"configs/baseline.json"
SOURCE=OLD/"vendor/upstream_manifest.json"
FILES={"il":("ReCogDrive-2B-IL/ReCogDrive_Diffusion_Planner_2B_IL.ckpt","4569221da6962d4e26d21a463cd70c06a7ad4d76654943fb3870086f43bdb443"),
       "rl":("ReCogDrive-2B-RL/ReCogDrive_Diffusion_Planner_2B_RL.ckpt","23fb949b10387efeff87e093703d5faf41b61b9e5ead16d4076661e3c7c08a20")}
SEED=20261202
FEATURES=("last_hidden_state","history_trajectory","status_feature","high_command_one_hot")


def setup():
    for k in ("HF_HOME","HF_MODULES_CACHE","TRANSFORMERS_CACHE","TORCH_HOME","XDG_CACHE_HOME","MPLCONFIGDIR",
              "NUMBA_CACHE_DIR","TORCHINDUCTOR_CACHE_DIR","TRITON_CACHE_DIR","TORCH_EXTENSIONS_DIR","TMPDIR"):
        path=RUNTIME/k.lower()
        path.mkdir(exist_ok=True,parents=True)
        os.environ[k]=str(path)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
                      OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sys.path[:0]=[str(p) for p in (RUNTIME/"deps",OLD/"vendor",BASE/"code/upstream",ALPA/"navsim/deps",
                                   ALPA/"hugsim/runtime/deps",RECOG/"1015-query_fp32_baseline/runtime/nuplan-devkit")]
    sys.path.append(str(Path("/mnt/yehr_workspace/codex_envs/planr11/lib/python3.12/site-packages")))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def seed_for(token):
    return int(hashlib.sha256(f"{token}|{SEED}|0".encode()).hexdigest()[:8],16)


def atomic(path,data):
    tmp=path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def write(path,obj):
    atomic(path,(json.dumps(obj,allow_nan=False,sort_keys=True)+"\n").encode())


def manifest(split,count=None):
    cohort={"TEST":"navtest","TRAIN":"navtrain"}[split]
    with MANIFEST.open() as f:
        rows=sorted((r for r in csv.DictReader(f) if r["cohort"]==cohort),key=lambda r:r["token"])
    if len({r["token"] for r in rows})!=len(rows) or (split=="TEST" and len(rows)!=12146):
        raise ValueError("Cohort or token identity changed")
    if split=="TEST" and count==2:
        # Chronologically first adjacent benchmark frames, selected using only log name and frame number.
        by_token={r["token"]:r for r in rows}
        return [by_token[t] for t in ("431ae29947e95c26","4606b66d9fe75354")]
    return rows[:count]


def verify_sources():
    meta=json.loads(SOURCE.read_bytes())
    if meta["commit"]!="175c71818e15d963a2a19a36e6dfe16d5bb6d3a4":
        raise ValueError("Unexpected public ReCogDrive code revision")
    for key,entry in meta["files"].items():
        if key.startswith("model/") and filehash(OLD/"vendor"/key)!=entry["sha256"]:
            raise ValueError(f"Public model implementation changed: {key}")
    for path,hash_value in FILES.values():
        if filehash(PUBLIC/path)!=hash_value:
            raise ValueError(f"Public checkpoint differs: {path}")
    return dict(repository=meta["repository"],commit=meta["commit"],manifest_sha256=filehash(MANIFEST),
                source_manifest_sha256=filehash(SOURCE),checkpoints=FILES,root_seed=SEED,
                seed_formula="uint32(first 8 hex SHA256(token|20261202|0))")


def load(which):
    import torch
    from model.recogdrive_agent import ReCogDriveAgent
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    agent=ReCogDriveAgent(TrajectorySampling(time_horizon=4, interval_length=.5),checkpoint_path=None,
                         vlm_path=None,cache_hidden_state=True,cache_mode=False,dit_type="small",vlm_size="small",
                         sampling_method="ddim",grpo=False,train_backbone=False)
    raw=torch.load(PUBLIC/FILES[which][0],map_location="cpu",weights_only=False)["state_dict"]
    tensors={k.removeprefix("agent."):v for k,v in raw.items() if not k.removeprefix("agent.").startswith("action_head.old_policy.")}
    agent.load_state_dict(tensors,strict=True)
    agent.float().eval().requires_grad_(False)
    if agent.action_head.ddim_t.tolist()!=[80,60,40,20,0] or agent.action_head.ddim_steps!=5:
        raise ValueError("Public DDIM inference schedule changed")
    return agent


def read_features(row,vlm_identity):
    import torch
    path=Path(row["feature_dir"])
    meta=json.loads((path/"complete.json").read_bytes())
    if not(meta["token"]==row["token"] and meta["vlm_sha256"]==vlm_identity):
        raise ValueError(f"Frozen vision encoder mismatch {row['token']}")
    data=(path/"internvl_feature.gz").read_bytes()
    if sha(data)!=row["feature_sha256"]:
        raise ValueError(f"Input features changed {row['token']}")
    features=pickle.loads(gzip.decompress(data))
    filtered={key:features[key] for key in FEATURES}
    hs=filtered["last_hidden_state"]
    if not (hs.ndim==2 and hs.shape[-1]==1536 and tuple(filtered["history_trajectory"].shape)==(4,3)
            and tuple(filtered["status_feature"].shape)==(8,) and tuple(filtered["high_command_one_hot"].shape)==(4,)):
        raise ValueError("Unexpected feature dimensions")
    if any(v.dtype!=torch.float32 or not torch.isfinite(v).all() for v in filtered.values()):
        raise ValueError("Invalid frozen feature tensor")
    return filtered


def predict(model,features,value):
    import numpy as np
    import torch
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    rng=sha(torch.cuda.get_rng_state().cpu().numpy().tobytes())
    with torch.inference_mode(),torch.autocast("cuda",enabled=False):
        out=model.forward(dict(features))["pred_traj"][0].detach().cpu().float().numpy()
    if out.shape!=(8,3) or not np.isfinite(out).all():
        raise ValueError("Invalid public checkpoint trajectory")
    return out,rng


def rank_work(args):
    import torch
    import numpy as np
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    m={k:load(k) for k in FILES}
    config=json.loads(CONFIG.read_bytes())
    rows=manifest(args.split,args.limit)[args.rank::args.ranks]
    dest=ROOT/"results/public_recog"/args.name/f"rank-{args.rank:02d}"
    dest.mkdir(exist_ok=True,parents=True)
    print(f"{args.rank=} scenes={len(rows)} {torch.__version__=} device={torch.cuda.get_device_name()}",flush=True)
    time0=monotonic()
    if args.reference:
        check=ROOT/"results/public_recog"/args.reference/"rank-00/00000.json"
        gates=json.loads(check.read_bytes())
        smoke=manifest("TEST",2)
        for r,ref in zip(smoke,gates,strict=True):
            f=read_features(r,config["vlm_sha256"])
            f={k:v[None].cuda() for k,v in f.items()}
            for key,mod in m.items():
                tr,_=predict(mod,f,seed_for(r["token"]))
                if not np.allclose(tr,ref[key],atol=3e-4,rtol=0):
                    raise ValueError(f"Target warm replay differs rank {args.rank}, {key}, {abs(tr-ref[key]).max()}")
    for start in range(0,len(rows),16):
        chunk=rows[start:start+16]
        output=dest/f"{start:05d}.json"
        mark=output.with_suffix(".sha256")
        if output.exists() and mark.exists():
            if mark.read_text().strip()!=filehash(output):
                raise ValueError("Earlier inference checkpoint digest changed")
            saved=json.loads(output.read_bytes())
            if [(x["token"],x["feature_sha256"]) for x in saved]!=[(x["token"],x["feature_sha256"]) for x in chunk]:
                raise ValueError("Earlier inference checkpoint identity changed")
            continue
        predictions=[]
        with ThreadPoolExecutor(max_workers=2) as io:
            for case,f in zip(chunk,io.map(lambda row:read_features(row,config["vlm_sha256"]),chunk),strict=True):
                f={k:v[None].cuda() for k,v in f.items()}
                seed=seed_for(case["token"])
                group=dict(token=case["token"],log_name=case["log_name"],feature_sha256=case["feature_sha256"],seed=seed)
                for key,mod in m.items():
                    tr,rng=predict(mod,f,seed)
                    if "rng_sha256" in group and group["rng_sha256"]!=rng:
                        raise ValueError("Initial noise generator states differ")
                    group.update({key:tr.tolist(),"rng_sha256":rng})
                    if args.limit:
                        again,_=predict(mod,f,seed)
                        if not np.array_equal(tr,again):
                            raise ValueError("Same-seed repeat did not reproduce")
                predictions.append(group)
        write(output,predictions)
        atomic(mark,(filehash(output)+"\n").encode())
        print(f"rank {args.rank} {start+len(chunk)}/{len(rows)} in {monotonic()-time0:.1f}s",flush=True)
    write(dest/"acceptance.json",dict(status="accepted",scenes=len(rows),elapsed_s=monotonic()-time0,
                 torch=torch.__version__,device=torch.cuda.get_device_name(0),seed=SEED))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--split",choices=["TRAIN","TEST"],required=True)
    p.add_argument("--ranks",required=True,type=int)
    p.add_argument("--rank",type=int)
    p.add_argument("--reference")
    p.add_argument("--limit",type=int)
    args=p.parse_args()
    setup()
    if args.rank is not None:
        return rank_work(args)
    out=ROOT/"results/public_recog"/args.name
    out.mkdir(exist_ok=True,parents=True)
    protocol=dict(**verify_sources(),split=args.split,limit=args.limit,ranks=args.ranks,source=filehash(Path(__file__)))
    target=out/"protocol.json"
    if target.exists() and json.loads(target.read_bytes())!=json.loads(json.dumps(protocol)):
        raise ValueError("Requested output belongs to another public inference run")
    write(target,protocol)
    mask=os.environ.get("CUDA_VISIBLE_DEVICES","")
    if mask:
        ids=mask.split(",")
    else:
        import torch
        ids=list(map(str,range(torch.cuda.device_count())))
    if len(ids)<args.ranks:
        raise ValueError(f"Need {args.ranks} assigned devices, got {ids}")
    processes=[]
    for rank in range(args.ranks):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=ids[rank],LOCAL_RANK="0")
        processes.append(subprocess.Popen([sys.executable,"-B",__file__,*sys.argv[1:],"--rank",str(rank)],env=env))
    if any([p.wait()!=0 for p in processes]):
        raise RuntimeError("A public planner rank failed")
    total=sum(json.loads((out/f"rank-{i:02d}/acceptance.json").read_bytes())["scenes"] for i in range(args.ranks))
    if total!=len(manifest(args.split,args.limit)):
        raise ValueError("Incomplete public prediction coverage")
    write(out/"acceptance.json",dict(status="accepted",scenes=total,predictions=2*total,ranks=args.ranks,
                                    protocol_sha256=filehash(target)))
    print("Accepted",total,"paired public predictions",flush=True)


if __name__=="__main__":
    main()
