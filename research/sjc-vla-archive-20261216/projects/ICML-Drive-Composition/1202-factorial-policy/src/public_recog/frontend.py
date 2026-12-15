"""Public camera frontend and fresh RL inference for the recording-disjoint TUNE calibration."""
import argparse
import collections
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from time import monotonic

import infer

DATA=infer.RECOG/"1102-navsim_v2_epdms_evaluation/resources/DATA.json"
OUT=infer.ROOT/"results/public_recog/tune-calibration"
VLM=infer.PUBLIC/"ReCogDrive-VLM-2B"
ROSTER=OUT/"roster.json"


def select():
    if ROSTER.exists():
        raise FileExistsError(ROSTER)
    data=json.loads(DATA.read_bytes())
    full=[data["rows"][i] for i in data["indices"]["TUNE"]]
    tests={data["rows"][i]["session"] for i in data["indices"]["TEST"]}
    grouped=collections.defaultdict(lambda:collections.defaultdict(list))
    for row in full:
        grouped[row["session"]][row["log_name"]].append(row)
    if tests & grouped.keys():
        raise ValueError("TUNE and TEST sessions overlap")
    def order(value):
        return infer.sha(("recog-cal-20261202|"+value).encode())
    blocks={}
    for session,logs in grouped.items():
        runs=[]
        for rows in logs.values():
            rows.sort(key=lambda r:r["frame_index"])
            for _,group in itertools.groupby(enumerate(rows),key=lambda x:x[1]["frame_index"]-x[0]):
                run=[row for _,row in group]
                runs.extend(run[start:start+32] for start in range(0,len(run),32))
        blocks[session]=sorted(runs,key=lambda x:(len(x)<4,order(x[0]["token"])))
    sessions=sorted(blocks,key=order)
    used=collections.Counter()
    chosen=[]
    while len(chosen)<4096:
        for s in sessions:
            if len(chosen)==4096:
                break
            if used[s]<len(blocks[s]):
                run=blocks[s][used[s]]
                used[s]+=1
                chosen.extend(run[:4096-len(chosen)])
    fields=("token","session","log_name","raw_path","sensor_root","frame_index")
    rows=sorted(({k:r[k] for k in fields} for r in chosen),key=lambda r:(r["log_name"],r["frame_index"]))
    if len({r['token'] for r in rows})!=4096:
        raise ValueError("Incomplete calibration cohort")
    OUT.mkdir(parents=True,exist_ok=True)
    infer.write(ROSTER,dict(status="frozen",split="TUNE",original_sessions=len(sessions),
                            no_test_session_overlap=True,source_manifest_sha256=infer.filehash(DATA),rows=rows))


@lru_cache(maxsize=2)
def load_log(path):
    return pickle.loads(Path(path).read_bytes())


def features(builder,case):
    from navsim.common.dataclasses import AgentInput,SensorConfig
    import torch
    idx=case["frame_index"]
    # The public feature builder requires the current camera and only four observed ego states.
    frames=load_log(case["raw_path"])[idx-3:idx+1]
    if len(frames)!=4 or frames[-1]["token"]!=case["token"]:
        raise ValueError("Current observation identity mismatch")
    config=SensorConfig(cam_f0=[3],cam_l0=[],cam_l1=[],cam_l2=[],cam_r0=[],cam_r1=[],cam_r2=[],cam_b0=[],lidar_pc=[])
    sensor=Path(case["sensor_root"])
    local_input=AgentInput.from_scene_dict_list(frames,sensor,4,config)
    front=sensor/frames[-1]["cams"]["CAM_F0"]["data_path"]
    with torch.inference_mode():
        f=builder.compute_features(local_input)
    if set(f)!=set(infer.FEATURES) or not all(torch.isfinite(v).all() for v in f.values()):
        raise ValueError("Invalid raw camera feature")
    return f,dict(image=str(front),image_sha256=infer.filehash(front),
                  current_us=int(frames[-1]["timestamp"]),prior_us=int(frames[-2]["timestamp"]),
                  previous_token=frames[-2]["token"])


def load_builder():
    from transformers import AutoModel
    from model.recogdrive_features import ReCogDriveFeatureBuilder
    original=AutoModel.from_pretrained
    def eager(*args,**kwargs):
        kwargs["use_flash_attn"]=False
        return original(*args,**kwargs)
    AutoModel.from_pretrained=eager
    try:
        builder=ReCogDriveFeatureBuilder(True,"internvl",str(VLM),"cuda",True)
    finally:
        AutoModel.from_pretrained=original
    import torch
    if next(builder.backbone.model.parameters()).dtype!=torch.bfloat16:
        raise ValueError("Expected public bfloat16 frontend")
    # The distribution head is irrelevant to the final hidden state requested by the feature builder.
    builder.backbone.model.language_model.lm_head.forward=lambda hidden:hidden
    return builder


def infer_one(builder,model,case):
    f,identity=features(builder,case)
    group={k:v[None].cuda() for k,v in f.items()}
    seed=infer.seed_for(case["token"])
    plan,rng=infer.predict(model,group,seed)
    hidden_hash=infer.sha(f["last_hidden_state"].contiguous().numpy().tobytes())
    return f,{**case,"seed":seed,"rng_sha256":rng,"feature_sha256":hidden_hash,"rl":plan.tolist(),**identity}


def gate(builder,model):
    import numpy as np
    import torch
    cfg=json.loads(infer.CONFIG.read_bytes())
    ds=json.loads(DATA.read_bytes())
    lookup={ds["rows"][idx]["token"]:ds["rows"][idx] for idx in ds["indices"]["TEST"]}
    baseline_file=infer.ROOT/"results/public_recog/dsw-pair/rank-00/00000.json"
    locked={r["token"]:np.asarray(r["rl"]) for r in json.loads(baseline_file.read_bytes())}
    results=[]
    for row in infer.manifest("TEST",2):
        token=row["token"]
        raw,decision=infer_one(builder,model,lookup[token])
        cached=infer.read_features(row,cfg["vlm_sha256"])
        for key in ("history_trajectory","status_feature","high_command_one_hot"):
            if not torch.equal(raw[key],cached[key]):
                raise ValueError(f"{token} {key} differs under raw and cached inputs")
        h0=cached["last_hidden_state"]
        h1=raw["last_hidden_state"]
        he=float((h0-h1).norm()/h0.norm())
        v=decision["seed"]
        plan,_=infer.predict(model,{k:t[None].cuda() for k,t in cached.items()},v)
        actual=np.asarray(decision["rl"])
        xy=float(np.linalg.norm(actual[:,:2]-plan[:,:2],axis=1).max())
        yaw=float(np.max(np.abs(actual[:,2]-plan[:,2])))
        results.append(dict(token=token,relative_hidden_error=he,max_xy_m=xy,max_yaw_rad=yaw,
                            raw_plan=actual.tolist(),raw_hidden_sha256=decision["feature_sha256"],feature_exact=torch.equal(h0,h1),cached_head_previous_stack_error=float(np.max(np.abs(plan-locked[token]))),raw_camera_sha256=decision["image_sha256"]))
    return results


def cohort(split,smoke):
    if split=="TUNE":
        rows=json.loads(ROSTER.read_bytes())["rows"]
    else:
        data=json.loads(DATA.read_bytes())
        keys=("token","session","log_name","raw_path","sensor_root","frame_index")
        rows=[{k:data["rows"][idx][k] for k in keys} for idx in data["indices"]["TEST"]]
    return rows[:2] if smoke else rows


def rank_main(args):
    import torch
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    builder=load_builder()
    model=infer.load("rl")
    il=infer.load("il") if args.split=="TEST" else None
    folder=OUT/args.name/f"rank-{args.rank:02d}"
    folder.mkdir(exist_ok=True,parents=True)
    checks=gate(builder,model)
    infer.write(folder/"frontend-parity.json",checks)
    if any(x["cached_head_previous_stack_error"]>.0003 for x in checks):
        raise ValueError("Frozen action head drifted on identical cache")
    if args.consistent_raw:
        if args.reference:
            # When using a fresh sensor pipeline, compare the same raw input traversing both complete runtimes.
            import numpy as np
            expected=json.loads((OUT/args.reference/"rank-00"/"frontend-parity.json").read_bytes())
            for r,ref in zip(checks,expected,strict=True):
                if r["token"]!=ref["token"] or r["raw_camera_sha256"]!=ref["raw_camera_sha256"]:
                    raise ValueError("Mismatched cross-node raw gate")
                diff=np.abs(np.asarray(r["raw_plan"])-np.asarray(ref["raw_plan"]))
                if diff.max()>.0003:
                    raise ValueError(f"New raw DSW/DLC trajectory discrepancy: {diff.max()}")
        else:
            repeat=gate(builder,model)
            if any(a["raw_hidden_sha256"]!=b["raw_hidden_sha256"] or a["raw_plan"]!=b["raw_plan"] for a,b in zip(checks,repeat,strict=True)):
                raise ValueError("Fresh raw-model replay is not deterministic")
    elif any(x["relative_hidden_error"]>.015 or x["max_xy_m"]>.025 or x["max_yaw_rad"]>.01 for x in checks):
        raise ValueError(f"Investigate original-front feature/trajectory discrepancies: {checks}")
    rows=cohort(args.split,args.smoke)
    # Assign whole logs to ranks so 16 workers do not repeatedly deserialize the same raw log.
    logs=collections.defaultdict(list)
    for row in rows:
        logs[row["log_name"]].append(row)
    allocations=[[] for _ in range(args.ranks)]
    sizes=[0]*args.ranks
    for name,panel in sorted(logs.items(),key=lambda item:(-len(item[1]),item[0])):
        target=min(range(args.ranks),key=lambda idx:(sizes[idx],idx))
        allocations[target].extend(panel)
        sizes[target]+=len(panel)
    rows=sorted(allocations[args.rank],key=lambda row:(row["log_name"],row["frame_index"]))
    t=monotonic()
    for start in range(0,len(rows),16):
        target=folder/f"{start:05d}.json"
        mark=target.with_suffix(".sha256")
        chunk=rows[start:start+16]
        if target.exists() and mark.exists():
            if infer.filehash(target)!=mark.read_text().strip() or [r["token"] for r in json.loads(target.read_bytes())]!=[r["token"] for r in chunk]:
                raise ValueError("Changed raw TUNE checkpoint")
            continue
        outputs=[]
        for row in chunk:
            f,decision=infer_one(builder,model,row)
            if il is not None:
                a,rng=infer.predict(il,{k:v[None].cuda() for k,v in f.items()},decision["seed"])
                if rng!=decision["rng_sha256"]:
                    raise ValueError("Unpaired public IL/RL action noise")
                decision["il"]=a.tolist()
            outputs.append(decision)
        infer.write(target,outputs)
        infer.atomic(mark,(infer.filehash(target)+"\n").encode())
        print(f"rank={args.rank} count={start+len(outputs)}/{len(rows)} seconds={monotonic()-t:.2f}",flush=True)
    infer.write(folder/"acceptance.json",dict(status="accepted",scenes=len(rows),seconds=monotonic()-t))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--select",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--split",choices=["TUNE","TEST"],default="TUNE")
    p.add_argument("--consistent-raw",action="store_true")
    p.add_argument("--reference")
    p.add_argument("--name")
    p.add_argument("--ranks",type=int,default=1)
    p.add_argument("--rank",type=int)
    args=p.parse_args()
    if args.select:
        return select()
    if not args.name:
        p.error("Set output name")
    infer.setup()
    # A task-local optional pinned frontend package layer is used only for this raw-encoder executable.
    compat=infer.RUNTIME/"vlm-deps"
    if compat.is_dir():
        # The two frozen diffusion embedding modules do not call the optional PEFT backend.
        os.environ["_CHECK_PEFT"]="0"
        sys.path.insert(0,str(compat))
    if args.rank is not None:
        return rank_main(args)
    cfg=json.loads(infer.CONFIG.read_bytes())
    for fname,sha in cfg["vlm_sha256"].items():
        if infer.filehash(VLM/fname)!=sha:
            raise ValueError(f"Changed public VLM {fname}")
    out=OUT/args.name
    out.mkdir(exist_ok=True,parents=True)
    protocol=dict(status="frozen",split=args.split,source=infer.verify_sources(),root_seed=infer.SEED,roster_sha256=infer.filehash(ROSTER),
                  evaluation_source="fresh-original-front-camera",consistent_raw=args.consistent_raw,raw_reference=args.reference,
                  code_sha256=infer.filehash(Path(__file__)),ranks=args.ranks,smoke=args.smoke,
                  model="owl10/ReCogDrive-2B-RL",vision_model="owl10/ReCogDrive-VLM-2B",vision_dtype="bfloat16",attention="eager")
    target=out/"protocol.json"
    if target.exists() and json.loads(target.read_bytes())!=json.loads(json.dumps(protocol)):
        raise ValueError("Raw TUNE run identity changed")
    infer.write(target,protocol)
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if len(devices)!=args.ranks or not all(devices):
        raise ValueError("Raw TUNE needs a resolved nonempty card mask")
    jobs=[subprocess.Popen([sys.executable,"-B",__file__,*sys.argv[1:],"--rank",str(i)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev,LOCAL_RANK="0")) for i,dev in enumerate(devices)]
    if any([j.wait()!=0 for j in jobs]):
        raise RuntimeError("Failed raw frontend rank")
    n=sum(json.loads((out/f"rank-{i:02d}/acceptance.json").read_bytes())["scenes"] for i in range(args.ranks))
    if n!=(2 if args.smoke else {"TUNE":4096,"TEST":12146}[args.split]):
        raise ValueError("Missing raw TUNE plans")
    infer.write(out/"acceptance.json", dict(status="accepted",scenes=n,protocol_sha256=infer.filehash(target)))


if __name__=="__main__":
    main()
