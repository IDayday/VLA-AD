"""Inspect per-domain effects and cluster sensitivity under documented HUGSIM source provenance."""
import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path

import numpy as np
import yaml
from executed import ROOT, read, save


NU=Path("/mnt/data/nuscene/v1.0-trainval")
SCENES=Path("/mnt/data/hugsim/scenes")
PINNED=Path("/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/vendor/HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e")
KEYS=("hdscore","p95_abs_jerk_mps3","common_prefix_p95_abs_jerk_mps3","p95_abs_accel_mps2","mean_speed_mps","collision_free","route_complete","route_completion")

def source_map():
    path=ROOT/"source-groups.json"
    if path.exists():
        return read(path)
    raw=read(ROOT/"h81-a1/protocol.json")["cases"]
    nu={r["name"]:r["log_token"] for r in read(NU/"scene.json")}
    logs={r["token"]:r["logfile"] for r in read(NU/"log.json")}
    rows={}
    frame_sets={}
    for r in raw:
        name=r["reconstruction"]
        if name in rows:
            continue
        d,key=name.split("/")
        cfg=yaml.safe_load((SCENES/name/"cfg.yaml").read_bytes())
        source=cfg["source_path"].split("/")[-1]
        if d=="kitti360":
            seq,start,end=key.split("_")
            if source!=key:
                raise ValueError("KITTI original source and reconstruction naming differ")
            f=read(SCENES/name/"meta_data.json")["frames"]
            frames={int(Path(v["rgb_path"]).stem) for v in f if "/cam_0/" in v["rgb_path"]}
            if not frames or min(frames)<int(start) or max(frames)>int(end):
                raise ValueError(f"KITTI timestamps do not match reconstruction {name}")
            frame_sets[name]=frames
            group="2013_05_28_drive_"+seq+"_sync"
            basis="original drive id from source directory; actual camera-0 frame IDs checked"
        elif d=="nuscenes":
            group=logs[nu[key]]
            basis="official nuScenes scene.json log_token joined to log.json logfile"
        elif d=="pandaset":
            if source!=key:
                raise ValueError("PandaSet source differs")
            group=key
            basis="source sequence ID only; broader collection session not established"
        elif d=="waymo":
            if source!=key:
                raise ValueError("Waymo source differs")
            group=key.split("_")[0]
            basis="source segment prefix only; broader collection session not established"
        else:
            raise ValueError(d)
        rows[name]=dict(dataset=d,source_group=d+"/"+group,basis=basis)
    overlap=[]
    for a,b in itertools.combinations(frame_sets,2):
        common=frame_sets[a]&frame_sets[b]
        if common:
            overlap.append(dict(a=a,b=b,n=len(common),min_frame=min(common),max_frame=max(common)))
    groups=Counter(v["dataset"] for v in {r["source_group"]:r for r in rows.values()}.values())
    out=dict(reconstructions=len(rows),known_or_nominal_groups=sum(groups.values()),known_or_nominal_groups_per_domain=dict(groups),
             rows=rows,kitti_camera0_overlap=overlap,source_files=[str(PINNED/"data/kitti360/run.sh"),str(NU/"scene.json"),str(NU/"log.json")],
             limitation="Source-group intervals merge documented shared drives/logs; PandaSet and Waymo nominal groups cannot establish independence of broader collection sessions.")
    save(path,out)
    return out

def boot(values,ids):
    groups=defaultdict(list)
    for i,group in enumerate(ids):
        groups[group].append(i)
    if len(groups)<2:
        return None
    sums=np.stack([values[rows].sum(axis=0) for rows in groups.values()])
    counts=np.array([len(rows) for rows in groups.values()])
    draw=np.random.default_rng(20261202).integers(0,len(groups),(5000,len(groups)))
    mean=sums[draw].sum(axis=1)/counts[draw].sum(axis=1)[:,None]
    return np.quantile(mean,[.025,.975],axis=0).T

def summarize_subset(rows):
    y=np.asarray([r["y"] for r in rows],dtype=float)
    b=np.asarray([r["b"] for r in rows],dtype=float)
    groups=[r["source_group"] for r in rows]
    ids=[r["case"]["reconstruction"] for r in rows]
    metrics={}
    for i,k in enumerate(KEYS):
        valid=np.isfinite(y[:,i])&np.isfinite(b[:,i])
        if not valid.any():
            metrics[k]=dict(n=0,arm=None,bb=None,delta=None,reconstruction_ci=None,source_group_ci=None)
            continue
        delta=(y[valid,i]-b[valid,i])[:,None]
        ix=np.flatnonzero(valid)
        br=boot(delta,[ids[j] for j in ix])
        bs=boot(delta,[groups[j] for j in ix])
        metrics[k]=dict(n=len(ix),arm=float(y[valid,i].mean()),bb=float(b[valid,i].mean()),delta=float(delta.mean()),
                        reconstruction_ci=None if br is None else br[0].tolist(),source_group_ci=None if bs is None else bs[0].tolist())
    return dict(n=len(rows),reconstructions=len(set(ids)),source_groups=len(set(groups)),metrics=metrics)

def results(run):
    group_map=source_map()
    r=ROOT/run
    case_file=r/"executed-motion-cases.jsonl"
    cases=[json.loads(line) for line in case_file.read_text().splitlines()]
    dataset=read(r/"acceptance.json")["receipts"]
    from executed import native_reference
    baseline_run=native_reference(run)
    reference=read(ROOT/baseline_run/"acceptance.json")["receipts"]
    def hd(xs):
        return {(v["case"]["scenario_id"],v["case"]["seed"],v["case"]["arm"]):v["score"]["hdscore"] for v in xs}
    scores,baseline=hd(dataset),hd(reference)
    arms=defaultdict(list)
    for v in cases:
        c=v["case"]
        k=(c["scenario_id"],c["seed"])
        origin=group_map["rows"][c["reconstruction"]]["source_group"]
        ya={**v["whole"],"common_prefix_p95_abs_jerk_mps3":v["common_prefix"]["p95_abs_jerk_mps3"],"hdscore":scores[k+(c["arm"],)]}
        bb={**v["bb"],"common_prefix_p95_abs_jerk_mps3":v["bb_common_prefix"]["p95_abs_jerk_mps3"],"hdscore":baseline[k+("bb",)]}
        arms[c["arm"]].append(dict(case=c,source_group=origin,y=[ya[m] for m in KEYS],b=[bb[m] for m in KEYS]))
    outputs={}
    for a,rows in arms.items():
        ds=sorted({r["case"]["dataset"] for r in rows})
        outputs[a]=dict(overall=summarize_subset(rows),
            by_domain={d:summarize_subset([r for r in rows if r["case"]["dataset"]==d]) for d in ds},
            leave_one_domain_out={d:summarize_subset([r for r in rows if r["case"]["dataset"]!=d]) for d in ds} if len(ds)>1 else {})
    save(r/"source-domain-sensitivity.json",dict(groups_file=str(ROOT/"source-groups.json"),arms=outputs,
         estimator="Reconstruction-weighted means, paired deltas vs raw RL; 5,000 percentile bootstrap resamples of reconstruction IDs or best available source IDs. A single source group does not support a source CI."))
    print(run,[(a,v["overall"]["n"]) for a,v in outputs.items()])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",nargs="?")
    a=p.parse_args()
    if a.run:
        results(a.run)
    else:
        x=source_map()
        print(x["known_or_nominal_groups_per_domain"],len(x["kitti_camera0_overlap"]))
