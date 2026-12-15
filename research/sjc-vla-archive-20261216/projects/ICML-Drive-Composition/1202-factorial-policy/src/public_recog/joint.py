"""Run one fixed raw encoder across independent TUNE and TEST with persistent public heads."""
import argparse
import collections
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import frontend as front
import infer


def assign(cohort,ranks,rank):
    # Balance work at whole-log boundaries to avoid 16 full reads of every sensor log.
    by=collections.defaultdict(list)
    for row in cohort:
        by[row["log_name"]].append(row)
    bins=[[] for _ in range(ranks)]
    counts=[0]*ranks
    for name,rows in sorted(by.items(),key=lambda item:(-len(item[1]),item[0])):
        idx=min(range(ranks),key=lambda i:(counts[i],i))
        counts[idx]+=len(rows)
        bins[idx].extend(rows)
    return sorted(bins[rank],key=lambda r:(r["log_name"],r["frame_index"]))


def partition(builder,rl,il,split,args,out):
    rows=front.cohort(split,False)
    if args.smoke:
        if split=="TUNE":
            rows=rows[:2]
        else:
            candidates={r["token"]:r for r in rows}
            rows=[candidates[r["token"]] for r in infer.manifest("TEST",2)]
    rows=assign(rows,args.ranks,args.rank)
    folder=out/split/f"rank-{args.rank:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    for idx in range(0,len(rows),16):
        chunk=rows[idx:idx+16]
        target=folder/f"{idx:05d}.json"
        marker=target.with_suffix(".sha256")
        if target.exists() and marker.exists():
            if marker.read_text().strip()!=infer.filehash(target) or [r["token"] for r in chunk]!=[r["token"] for r in json.loads(target.read_bytes())]:
                raise ValueError("Raw plan checkpoint no longer matches its inputs")
            continue
        results=[]
        for row in chunk:
            f,record=front.infer_one(builder,rl,row)
            if split=="TEST":
                pred,rng=infer.predict(il,{k:v[None].cuda() for k,v in f.items()},record["seed"])
                if rng!=record["rng_sha256"]:
                    raise ValueError("IL/RL noise mismatch")
                record["il"]=pred.tolist()
            results.append(record)
        infer.write(target,results)
        infer.atomic(marker,(infer.filehash(target)+"\n").encode())
        print(f"{split} rank={args.rank} scenes={idx+len(chunk)}/{len(rows)} seconds={time.monotonic()-start:.1f}",flush=True)
    infer.write(folder/"acceptance.json",dict(status="accepted",scenes=len(rows),elapsed_s=time.monotonic()-start))


def work(args,out):
    import torch
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    builder=front.load_builder()
    rl,il=infer.load("rl"),infer.load("il")
    checks=front.gate(builder,rl)
    refs=json.loads((front.OUT/args.reference/"rank-00"/"frontend-parity.json").read_bytes())
    errors=[]
    for current,ref in zip(checks,refs,strict=True):
        if (current["token"],current["raw_camera_sha256"])!=(ref["token"],ref["raw_camera_sha256"]):
            raise ValueError("Target raw camera preflight differs in identity")
        max_delta=float(np.max(np.abs(np.asarray(current["raw_plan"])-np.asarray(ref["raw_plan"]))))
        if max_delta>3e-4 or current["cached_head_previous_stack_error"]>3e-4:
            raise ValueError(f"Fresh DSW versus target raw/active-checkpoint parity: {current['token']}, {max_delta}")
        errors.append(dict(token=current["token"],raw_dsw_max_error=max_delta,
                           raw_feature_dsw_exact=current["raw_hidden_sha256"]==ref["raw_hidden_sha256"],
                           legacy_cache_relative_hidden_error=current["relative_hidden_error"],
                           legacy_cache_max_xy_m=current["max_xy_m"]))
    infer.write(out/f"gate-{args.rank:02d}.json",errors)
    for split in ("TUNE","TEST"):
        partition(builder,rl,il,split,args,out)


def finalize_partition(out,split,ranks,total):
    marks=[out/split/f"rank-{i:02d}"/"acceptance.json" for i in range(ranks)]
    if not all(path.exists() for path in marks):
        return False
    n=sum(json.loads(path.read_bytes())["scenes"] for path in marks)
    if n!=total:
        raise ValueError(f"Missing {split} trajectories: {n}/{total}")
    dest=out/split/"acceptance.json"
    if not dest.exists():
        infer.write(dest,dict(status="accepted",scenes=n,predictions=n*(1 if split=="TUNE" else 2),ranks=ranks,
                              protocol_sha256=infer.filehash(out/split/"protocol.json")))
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--reference",required=True)
    p.add_argument("--ranks",type=int,required=True)
    p.add_argument("--rank",type=int)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    infer.setup()
    compat=infer.RUNTIME/"vlm-deps"
    if not compat.is_dir():
        raise ValueError("Expected pinned Transformers 4.37.0 frontend dependencies")
    os.environ["_CHECK_PEFT"]="0"
    sys.path.insert(0,str(compat))
    out=front.OUT/args.name
    if args.rank is not None:
        return work(args,out)
    cfg=json.loads(infer.CONFIG.read_bytes())
    for fname,h in cfg["vlm_sha256"].items():
        if infer.filehash(front.VLM/fname)!=h:
            raise ValueError("Public VLM file changed")
    import importlib.metadata as metadata
    versions={k:metadata.version(k) for k in ("transformers","tokenizers","peft","diffusers","torch","torchvision","Pillow","timm")}
    if versions["transformers"]!="4.37.0":
        raise ValueError("Incorrect raw encoder software")
    payload=dict(status="frozen",root_seed=infer.SEED,source=infer.verify_sources(),roster_sha256=infer.filehash(front.ROSTER),
                 data_sha256=infer.filehash(front.DATA),versions=versions,vision_dtype="bfloat16",attention="eager",
                 scope="same frozen raw pipeline for training-overlaps and held-out test",ranks=args.ranks,smoke=args.smoke,
                 code={p.name:infer.filehash(p) for p in (Path(__file__),Path(front.__file__),Path(infer.__file__))})
    for split in ("TUNE","TEST"):
        folder=out/split
        folder.mkdir(exist_ok=True,parents=True)
        d=dict(payload,split=split,heads=["rl"] if split=="TUNE" else ["il","rl"])
        target=folder/"protocol.json"
        if target.exists() and json.loads(target.read_bytes())!=json.loads(json.dumps(d)):
            raise ValueError("Fresh raw run identity changed")
        infer.write(target,d)
    devices=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices)!=args.ranks or not all(devices):
        raise ValueError("Expected one rank per assigned PPU")
    ps=[subprocess.Popen([sys.executable,"-B",__file__,*sys.argv[1:],"--rank",str(i)],
             env=dict(os.environ,LOCAL_RANK="0",CUDA_VISIBLE_DEVICES=dev)) for i,dev in enumerate(devices)]
    n_tune,n_test=(2,2) if args.smoke else (4096,12146)
    while not all(proc.poll() is not None for proc in ps):
        finalize_partition(out,"TUNE",args.ranks,n_tune)
        time.sleep(3)
    if any(proc.returncode!=0 for proc in ps):
        raise RuntimeError("Fresh raw worker failed")
    if not finalize_partition(out,"TUNE",args.ranks,n_tune) or not finalize_partition(out,"TEST",args.ranks,n_test):
        raise ValueError("Unfinished joint raw inference")
    infer.write(out/"acceptance.json",dict(status="accepted",ranks=args.ranks,TUNE=n_tune,TEST=n_test))


if __name__=="__main__":
    main()
