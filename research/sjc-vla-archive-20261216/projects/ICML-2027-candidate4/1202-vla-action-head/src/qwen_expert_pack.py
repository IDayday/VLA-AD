"""Freeze exact heldout identities and resume the released direct expert inference."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from uuid import uuid4

import numpy as np
import torch

import score_navsim as native
from features_pack import sha
from qwen_backbone_pack import COUNTS, environment, input_rows
from qwen_expert_direct import (CONTRACT, MODEL_NAME, SOURCE_PLAN, TASK, Runner, local,
                                release_binding, source_binding)
from qwen_isolated_final import cohort_projection, read, staged, store

ROOT = TASK/"runtime/qwen_expert_native_v1"
SMOKE = TASK/"records/qwen-expert-dsw-train.json"
HELDOUT = ("TEST","NAVHARD")
BLOCK_SIZE = 64


@contextmanager
def claim(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def canonical_inputs():
    source, proj, cohorts, combined, seen = {},{},{},{},{}
    for split in HELDOUT:
        payload,cohort,authority = cohort_projection(split)
        path = SOURCE_PLAN/split/"plan.json"
        plan = read(path)
        if plan["split"]!=split or plan["count"]!=COUNTS[split] or plan["profile"]!="full" or plan["supervised"] is not False:
            raise ValueError("Expected the same frozen full native-observation plan as the students")
        source[split] = {"plan_sha256":sha(path),"representation":plan["format"]}
        proj[split] = payload
        cohorts[split] = {"metadata_sha256":hashlib.sha256(payload).hexdigest(),"official_source_binding_sha256":authority}
        seen[split] = set()
        folder = path.parent
        for block in plan["chunks"]:
            for case in input_rows(folder,block):
                token,query,idx = case["token"],case["query"],case["index"]
                if token in seen[split] or token not in cohort or case["log_name"]!=cohort[token]["log_name"]:
                    raise ValueError("Mismatch of official heldout log/scene identity")
                observed = {k:v for k,v in case.items() if k not in ("index","task_navhard_state")}
                if query not in combined:
                    combined[query] = {"case":observed,"membership":{}}
                item = combined[query]
                if item["case"]!=observed or split in item["membership"]:
                    raise ValueError("Repeated query does not have the same exact observed camera and history definition")
                item["membership"][split] = idx
                seen[split].add(token)
        if seen[split]!=set(cohort):
            raise ValueError("Native official heldout key set changed")
    if (len(combined),len(seen["TEST"]&seen["NAVHARD"]))!=(17691,367):
        raise ValueError("Unexpected cross-protocol exact query reuse")
    mapping = native.load_mapping(native.HARD_MAPPING.read_bytes(),dict.fromkeys(seen["NAVHARD"]),
                                  native.load_cohort(proj["NAVHARD"],"NAVHARD"))
    if len(mapping)!=225 or Counter(map(len,seen["NAVHARD"]))!={16:450,17:5462}:
        raise ValueError("Complete official 17-character NavHard identities required")
    rows = sorted(combined.values(),key=lambda x:(x["case"]["log_name"],x["case"]["raw_path"],
                 x["case"]["frame_index"] if x["case"]["frame_index"] is not None else -1,x["case"]["token"]))
    return rows,source,proj,cohorts


def prepare(args):
    root = local(args.root)
    smoke = read(SMOKE)
    release = release_binding(verify_weights=False)
    if (smoke["status"]!="ENGINEERING_REAL_TRAIN_ONLY" or smoke["release"]!=release or len(smoke["rows"])!=6
            or smoke["source_sha256"]!=sha(TASK/"src/qwen_expert_direct.py")
            or smoke["contract_sha256"]!=sha(CONTRACT) or not all(
            r["same_original_generate_trajectory_bitwise"] and r["same_native_student_processor_tensors_bitwise"]
            for r in smoke["rows"])):
        raise ValueError("First verify true TRAIN against the released public direct planner")
    rows,source,proj,cohorts = canonical_inputs()
    with staged(root) as stage:
        records = stage/"inputs"
        records.mkdir()
        for split,payload in proj.items():
            (stage/f"{split}-cohort.json").write_bytes(payload)
        chunks = []
        for ordinal,offset in enumerate(range(0,len(rows),BLOCK_SIZE)):
            batch = rows[offset:offset+BLOCK_SIZE]
            name = f"{ordinal:05d}"
            path = records/(name+".json")
            store(path,batch)
            chunks.append({"id":name,"count":len(batch),"sha256":sha(path)})
        store(stage/"binding.json",{"status":"EXACT_OFFICIAL_SFT_NATIVE_DIRECT_BOUND","release":release,
             "contract_sha256":sha(CONTRACT),"train_smoke_sha256":sha(SMOKE),"sources":source_binding(),
             "environment":environment(),"source_observations":source,"cohorts":cohorts,
             "navhard_groups_sha256":sha(native.HARD_MAPPING),"counts":{s:COUNTS[s] for s in HELDOUT},
             "direct_unique_queries":len(rows),"same_observation_shared_scoring_scenes":367,"chunks":chunks})
    print(f"Frozen {len(rows)} original direct expert queries",flush=True)


def binding(root):
    p = root/"binding.json"
    b = read(p)
    if (b["status"]!="EXACT_OFFICIAL_SFT_NATIVE_DIRECT_BOUND" or b["contract_sha256"]!=sha(CONTRACT)
            or b["sources"]!=source_binding() or b["train_smoke_sha256"]!=sha(SMOKE)
            or b["release"]!=release_binding(verify_weights=False)
            or b["navhard_groups_sha256"]!=sha(native.HARD_MAPPING)):
        raise ValueError("Locked baseline source, generation parameters or release changed")
    for split,identity in b["cohorts"].items():
        if sha(root/f"{split}-cohort.json")!=identity["metadata_sha256"] or (
                sha(SOURCE_PLAN/split/"plan.json")!=b["source_observations"][split]["plan_sha256"]):
            raise ValueError("Known native official observation identity changed")
    return b,sha(p)


def rows_for(root,item):
    path = root/"inputs"/(item["id"]+".json")
    if sha(path)!=item["sha256"]:
        raise ValueError("Heldout input block changed")
    rows=read(path)
    if len(rows)!=item["count"]:
        raise ValueError("Unexpected heldout input block size")
    return rows


def accepted(root,item,bind_sha,*,hash_bytes=False):
    dest=root/"blocks"/item["id"]
    if not dest.is_dir():
        return None
    proof=read(dest/"complete.json")
    if (proof["binding_sha256"],proof["input_sha256"],proof["count"])!=(bind_sha,item["sha256"],item["count"]):
        raise ValueError("Committed baseline output has wrong input binding")
    if hash_bytes:
        if proof["files_sha256"]!={k:sha(dest/k) for k in ("plans.npz","observations.json")}:
            raise ValueError("Committed baseline output has wrong hashes")
    return proof


def worker(args):
    root=local(args.root)
    b,bind_sha=binding(root)
    if b["environment"]!=environment() or torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!="PPU-ZW810E":
        raise ValueError("Expected tested PPU and exactly one process on one card")
    runner=None
    work=b["chunks"][args.rank:]+b["chunks"][:args.rank]
    for item in work:
        if accepted(root,item,bind_sha):
            continue
        with claim(root/"claims"/item["id"]) as held:
            if not held or accepted(root,item,bind_sha):
                continue
            if runner is None:
                runner=Runner(root/"cache"/f"rank-{args.rank:02d}","cuda:0")
            now=monotonic()
            rows=rows_for(root,item)
            plans,observations=[],[]
            for row in rows:
                prediction,receipt=runner.one(row["case"])
                plans.append(prediction)
                observations.append(receipt)
            dest=root/"blocks"/item["id"]
            with staged(dest) as stage:
                np.savez(stage/"plans.npz",token=np.asarray([r["case"]["token"] for r in rows],dtype=str),
                        query=np.asarray([r["case"]["query"] for r in rows],dtype=str),
                        plan=np.asarray(plans,dtype=np.float32))
                store(stage/"observations.json",observations)
                store(stage/"complete.json",{"binding_sha256":bind_sha,"input_sha256":item["sha256"],"count":len(rows),
                     "files_sha256":{k:sha(stage/k) for k in ("plans.npz","observations.json")},"gpu":torch.cuda.get_device_name(),
                     "rank":args.rank,"visible_device":os.getenv("CUDA_VISIBLE_DEVICES"),"elapsed_seconds":monotonic()-now,
                     "peak_allocated_bytes":torch.cuda.max_memory_allocated()})
            print(f"rank={args.rank:02d} {item['id']} {len(rows)}",flush=True)


def launch(args):
    root=local(args.root)
    b,bind_sha=binding(root)
    devices=os.getenv("CUDA_VISIBLE_DEVICES","").split(",")
    if devices==[""]:
        devices=list(map(str,range(torch.cuda.device_count())))
    if (torch.cuda.device_count()!=16 or len(set(devices))!=16 or len(devices)!=16
            or b["environment"]!=environment() or b["release"]!=release_binding(verify_weights=True)):
        raise ValueError("Bind exactly the tested 16-card execution environment and exact expert")
    (root/"claims").mkdir(exist_ok=True)
    (root/"blocks").mkdir(exist_ok=True)
    logs=root/f"launch-{uuid4().hex}"
    logs.mkdir()
    with claim(root/".launch.lock") as held:
        if not held:
            raise ValueError("Another launch already owns this direct expert output")
        start=monotonic()
        def lane(rank):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank],OMP_NUM_THREADS="1",
                     OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
            with (logs/f"rank-{rank:02d}.log").open("x") as log:
                subprocess.run([sys.executable,"-B",__file__,"worker","--root",str(root),"--rank",str(rank)],
                                check=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=TASK)
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(lane,range(16)))
        receipts=[accepted(root,item,bind_sha,hash_bytes=True) for item in b["chunks"]]
        if any(r is None for r in receipts):
            raise FileNotFoundError("Not all native direct blocks are complete")
        store(logs/"complete.json",{"binding_sha256":bind_sha,"covered":sum(r["count"] for r in receipts),
                                    "devices":devices,"seconds":monotonic()-start,"block_count":len(receipts)})
    print("Finished the exact 16-card original direct-planning extraction.",flush=True)


def merge(args):
    root=local(args.root)
    b,bind_sha=binding(root)
    expected={s:native.load_cohort((root/f"{s}-cohort.json").read_bytes(),s) for s in HELDOUT}
    predictions={s:{} for s in HELDOUT}
    query_set=set()
    for item in b["chunks"]:
        proof=accepted(root,item,bind_sha,hash_bytes=True)
        if proof is None:
            raise ValueError("No formal evaluation until every inference shard is accepted")
        rows=rows_for(root,item)
        dest=root/"blocks"/item["id"]
        observations=read(dest/"observations.json")
        with np.load(dest/"plans.npz",allow_pickle=False) as f:
            keys,queries,plans=f["token"].tolist(),f["query"].tolist(),f["plan"]
        if (keys!=[r["case"]["token"] for r in rows] or queries!=[r["case"]["query"] for r in rows]
                or keys!=[r["token"] for r in observations] or len(set(queries))!=len(queries) or query_set.intersection(queries)
                or plans.shape!=(len(rows),8,3) or plans.dtype!=np.float32 or not np.isfinite(plans).all()):
            raise ValueError("Identity, shape or finite trajectory values changed")
        query_set.update(queries)
        for token,row,plan in zip(keys,rows,plans,strict=True):
            for split in row["membership"]:
                if token in predictions[split] or token not in expected[split]:
                    raise ValueError("Duplicate or unexpected token during protocol routing")
                predictions[split][token]=plan.tolist()
    if len(query_set)!=b["direct_unique_queries"] or any(set(predictions[s])!=set(expected[s]) for s in HELDOUT):
        raise ValueError("Summed direct expert predictions do not cover the frozen exact keys")
    with staged(root/"inference") as stage:
        for split in HELDOUT:
            directory=stage/split
            directory.mkdir()
            path=directory/f"{split}-plans.json"
            store(path,predictions[split])
            store(directory/"complete.json",{"status":"EXACT_OFFICIAL_SFT_DIRECT_INFERRED","scenes":len(predictions[split]),
                   "split":split,"groups":{"native_expert":bind_sha},
                   "models":{MODEL_NAME:{"path":str(root/"inference"/split/path.name),"sha256":sha(path),
                                        "state_sha256":b["release"]["expert"]["weights_sha256"],
                                        "count":len(predictions[split])}}})
    print(f"Published exact 8×3 plans covering 12,146 TEST and 5,912 NavHard keys",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("prepare","launch","worker","merge"):
        q=sub.add_parser(name)
        q.add_argument("--root",type=Path,default=ROOT)
        if name=="worker":
            q.add_argument("--rank",type=int,choices=range(16),required=True)
    args=p.parse_args()
    globals()[args.command](args)


if __name__=="__main__":
    main()
