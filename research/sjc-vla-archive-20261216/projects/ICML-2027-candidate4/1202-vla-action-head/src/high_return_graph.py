"""Run the blinded public TRAIN command-graph replication study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from time import monotonic
from uuid import uuid4

import numpy as np

from high_return_graph_core import (Geometry, NULL_KEYS, canonical_sites, digest_array, discovery_positions,
                                    evaluate_targets, nearest_neighbors, null_order, partition, predict_one,
                                    reveal_one, score_histogram)
from high_return_graph_data import (CONTRACT, CONTRACT_SHA256, SCRIPT_FILES, TASK, bundle_geometry, checked,
                                    prepare, read, read_input_seal, root_for, score_file, sha,
                                    verify_member, write)


HALVES = ("A","B")
BOOT_SEED = 271001
DRAWS = 5000
WORKER_GEOMETRY = None


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read_rows(path):
    with gzip.open(path,"rt") as stream:
        return [json.loads(line) for line in stream]


def save_rows(path,rows):
    with gzip.open(path,"wt",compresslevel=3) as stream:
        for row in rows:
            stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")


class PredictorAudit:
    """Whitelist only this prediction's data files and output staging. Fail on any forbidden open."""
    def __init__(self,root,half,staging):
        self.allowed={root/n for n in ("INPUTS.json","geometry.npz","roster.json",f"scores-{half}.npz")}
        self.allowed.update(TASK/"src"/name for name in SCRIPT_FILES)
        self.allowed.add(CONTRACT)
        self.staging=staging
        self.opened=set()
        self.denied=[]

    def install(self):
        def audit(event,args):
            if event!="open" or not isinstance(args[0],(str,bytes)):
                return
            path=Path(os.fsdecode(args[0])).absolute()
            if not path.is_relative_to(TASK.parent):
                return
            if path in self.allowed:
                if path.resolve()!=path:
                    raise PermissionError("A blinded file cannot redirect through a symlink")
                self.opened.add(str(path.relative_to(TASK)))
                return
            if path.parent==self.staging:
                return
            self.denied.append(str(path.relative_to(TASK.parent)))
            raise PermissionError(f"Blinded predictor cannot open {path}")
        sys.addaudithook(audit)


def other(half):
    return "B" if half=="A" else "A"


def q_average(scores):
    return (scores[...,0]+scores[...,1])*np.float32(.5)


def common(root,mode):
    checked(CONTRACT,CONTRACT_SHA256)
    binding=read_input_seal(root,mode)
    for item in ("geometry.npz","roster.json"):
        verify_member(root,binding,item)
    geo=bundle_geometry(root/"geometry.npz")
    roster=read(root/"roster.json")
    if len(roster)!=binding["rows"] or len({r["token"] for r in roster})!=len(roster):
        raise ValueError("Frozen roster row count or token uniqueness changed")
    return binding,geo,roster


def predict(mode,half):
    start=monotonic()
    root=root_for(mode)
    out=root/f"prediction-{half}"
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=root,prefix=f".prediction-{half}-") as folder:
        stage=Path(folder)
        audit=PredictorAudit(root,half,stage)
        audit.install()
        binding,geo,roster=common(root,mode)
        blocked=[root/f"scores-{other(half)}.npz",root/"duplicate-audit.json"]
        for path in blocked:
            try:
                with path.open("rb"):
                    raise AssertionError("Forbidden discovery content reached the blind predictor")
            except PermissionError:
                pass
        scores=score_file(root,binding,half,geo[half])
        predictions=[{**r,"prediction":predict_one(geo[half],geo[other(half)],q)}
                     for r,q in zip(roster,q_average(scores),strict=True)]
        data=stage/"predictions.jsonl.gz"
        save_rows(data,predictions)
        opened=sorted(audit.opened)
        considered=[(root/f"scores-{h}.npz").relative_to(TASK).as_posix() for h in HALVES]
        if [p for p in considered if p in opened]!=[(root/f"scores-{half}.npz").relative_to(TASK).as_posix()]:
            raise ArithmeticError("Predictor did not obey the declared one-label-file path")
        proof=dict(status="BLIND_PREDICTION_SEALED",contract_sha256=CONTRACT_SHA256,mode=mode,split="TRAIN",
                   evidence_half=half,discovery_half=other(half),rows=len(roster),
                   input_seal_sha256=sha(root/"INPUTS.json"),prediction_sha256=sha(data),
                   geometry_sha256=binding["files_sha256"]["geometry.npz"],
                   roster_sha256=binding["files_sha256"]["roster.json"],
                   allowed_label_sha256=binding["files_sha256"][f"scores-{half}.npz"],
                   opened_project_paths=opened,negative_access_probes=list(audit.denied),
                   discovery_truth_opened=False,process=dict(pid=os.getpid(),host=socket.gethostname(),nonce=uuid4().hex),
                   wall_s=monotonic()-start,utc=stamp())
        write(stage/"SEALED.json",proof)
        stage.rename(out)
    print(f"Sealed independent evidence half {half} over {len(roster)} TRAIN rows in {proof['wall_s']:.3f}s",flush=True)


def load_both_predictions(root,mode,binding,roster):
    stages={half:root/f"prediction-{half}" for half in HALVES}
    if not all((p/"SEALED.json").is_file() for p in stages.values()):
        raise PermissionError("Both independent prediction seals are required before reading discovery returns")
    loaded,proofs={},{}
    seal=sha(root/"INPUTS.json")
    rel=lambda p:str(p.relative_to(TASK))
    for half,stage in stages.items():
        marker=stage/"SEALED.json"
        data=stage/"predictions.jsonl.gz"
        proof=read(marker)
        allowed_label=rel(root/f"scores-{half}.npz")
        target_label=rel(root/f"scores-{other(half)}.npz")
        allowed_data={allowed_label,rel(root/"geometry.npz"),rel(root/"roster.json"),rel(root/"INPUTS.json"),
                      rel(CONTRACT),*(f"src/{x}" for x in SCRIPT_FILES)}
        if (proof["status"]!="BLIND_PREDICTION_SEALED" or proof["evidence_half"]!=half or proof["discovery_half"]!=other(half)
                or (proof["mode"],proof["split"],proof["rows"],proof["contract_sha256"])!=(mode,"TRAIN",len(roster),CONTRACT_SHA256)
                or proof["geometry_sha256"]!=binding["files_sha256"]["geometry.npz"]
                or proof["roster_sha256"]!=binding["files_sha256"]["roster.json"]
                or proof["input_seal_sha256"]!=seal or proof["prediction_sha256"]!=sha(data)
                or proof["allowed_label_sha256"]!=binding["files_sha256"][f"scores-{half}.npz"]
                or proof["discovery_truth_opened"] or allowed_label not in proof["opened_project_paths"]
                or target_label in proof["opened_project_paths"] or len(proof["negative_access_probes"])!=2
                or not set(proof["opened_project_paths"]).issubset(allowed_data)):
            raise PermissionError("A prediction seal, input binding or blinded read trace is invalid")
        rows=read_rows(data)
        if len(rows)!=len(roster) or any({k:r[k] for k in wanted}!=wanted for r,wanted in zip(rows,roster,strict=True)):
            raise ValueError("Missing or changed sealed prediction row identity")
        loaded[half]=[x["prediction"] for x in rows]
        proofs[half]=dict(seal_sha256=sha(marker),data_sha256=proof["prediction_sha256"],process=proof["process"])
    a,b=(proofs[h]["process"] for h in HALVES)
    if a["nonce"]==b["nonce"] or (a["host"],a["pid"])==(b["host"],b["pid"]):
        raise PermissionError("Evidence directions must come from separate processes")
    return loaded,proofs


def initialize_worker(geometry):
    global WORKER_GEOMETRY
    WORKER_GEOMETRY=geometry


def replay_row(item):
    scene, predictions, scores=item
    geoms=WORKER_GEOMETRY
    result={}
    for h in HALVES:
        pred=predictions[h]
        d=other(h)
        expected=predict_one(geoms[h],geoms[d],q_average(scores[h]))
        if pred!=expected:
            raise ArithmeticError("The frozen direction cannot be reproduced from evidence and geometry")
        result[h]=reveal_one(h,geoms[d],scene["token"],pred,scores[d])
    return {**scene,"directions":result}


def stat_bootstrap(values, inverse, sample):
    record_sums=np.bincount(inverse,weights=values,minlength=sample.shape[1])
    sizes=np.bincount(inverse,minlength=sample.shape[1])
    draws=record_sums[sample].sum(axis=1)/sizes[sample].sum(axis=1)
    return np.quantile(draws,[.025,.975]).tolist()


def stage_counts(rows):
    n=len(rows)
    names=("evidence_pair","both_high_support","separated","replicated")
    counts={}
    for name in names:
        flags=np.array([[r["directions"][h][name] if name=="evidence_pair" else r["directions"][h]["actual"][name]
                         for h in HALVES] for r in rows],dtype=bool)
        counts[name]=dict(direction_count=int(flags.sum()),direction_denominator=2*n,
                          scenes_either_direction=int(flags.any(axis=1).sum()),scene_denominator=n,
                          source_recordings=len({r["session"] for r,on in zip(rows,flags.any(axis=1),strict=True) if on}),
                          by_evidence_half={h:int(flags[:,i].sum()) for i,h in enumerate(HALVES)})
    return counts


def summarize(rows,predictions,mode):
    n=len(rows)
    real=np.array([[r["directions"][h]["actual"]["replicated"] for h in HALVES] for r in rows],bool)
    null=np.array([[[j["replicated"] for j in r["directions"][h]["null"]] for h in HALVES] for r in rows],bool)
    by_scene=real.mean(axis=1)
    null_scene=null.mean(axis=(1,2))
    sessions,inverse=np.unique([r["session"] for r in rows],return_inverse=True)
    sample=np.random.default_rng(BOOT_SEED).integers(len(sessions),size=(DRAWS,len(sessions)))
    diff=by_scene-null_scene
    ci=stat_bootstrap(diff,inverse,sample)
    coverage=stage_counts(rows)
    criteria=dict(rate_ge_010=float(by_scene.mean())>=.10,
                  recordings_ge_32=coverage["replicated"]["source_recordings"]>=32,
                  gain_ge_005=float(by_scene.mean()-null_scene.mean())>=.05,
                  gain_recording_ci95_lower_positive=ci[0]>0.)
    grouped=[x for h in HALVES for x in predictions[h] if x["has_evidence_pair"]]
    flip=[p["repeated_weights"] for p in grouped]
    shifts=[p["flips_physical"]["kernel_peak"]["xy_rms_m"] for p in flip]
    gaps=[p["separation"]["min_xy_rms_m"] for p in grouped]
    stats={key:sum(r["directions"][h][key]["replicated"] for h in HALVES for r in rows)
           for key in ("v1_frozen_targets","v2_proxy_frozen_targets")}
    return dict(decision="GO_NATIVE" if mode=="full" and all(criteria.values()) else ("STOP" if mode=="full" else "SMOKE_ENGINEERING_ONLY"),
                criteria=criteria,scenes=n,scene_directions=2*n,source_recordings=len(sessions),
                rate_actual=float(by_scene.mean()),rate_permuted_mean=float(null_scene.mean()),
                gain=float(by_scene.mean()-null_scene.mean()),gain_recording_ci95=ci,
                actual_recording_ci95=stat_bootstrap(by_scene,inverse,sample),
                per_replicate_null_rates=null.mean(axis=(0,1)).tolist(),counts=coverage,
                bootstrap_seed=BOOT_SEED,bootstrap_draws=DRAWS,
                descriptive_channels_on_frozen_targets=stats,
                duplicate_weight_control=dict(eligible_directions=len(flip),
                    ordinary_count_flips=len(flip),
                    unique_teacher_flips=0,
                    kde_group_flips=sum(x["kde_group_flipped"] for x in flip),
                    kde_site_flips=sum(x["kde_site_flipped"] for x in flip),
                    kde_xy_rms_shift_m_quantiles=np.quantile(shifts,[.25,.5,.75]).tolist() if shifts else None,
                    group_min_xy_rms_m_quantiles=np.quantile(gaps,[.25,.5,.75]).tolist() if gaps else None))


def reveal(mode,workers):
    start=monotonic()
    root=root_for(mode)
    out=root/"revealed"
    if out.exists():
        raise FileExistsError(out)
    binding,geometry,roster=common(root,mode)
    # Both hash-backed commits are checked in full before the first return table open.
    predictions,proofs=load_both_predictions(root,mode,binding,roster)
    committed_at=stamp()
    all_scores={h:score_file(root,binding,h,geometry[h]) for h in HALVES}
    verify_member(root,binding,"duplicate-audit.json")
    duplicate=read(root/"duplicate-audit.json")
    payload=((scene,{h:predictions[h][i] for h in HALVES},{h:all_scores[h][i] for h in HALVES})
             for i,scene in enumerate(roster))
    if workers==1:
        initialize_worker(geometry)
        details=list(map(replay_row,payload))
    else:
        with ProcessPoolExecutor(workers,initializer=initialize_worker,initargs=(geometry,)) as pool:
            details=list(pool.map(replay_row,payload,chunksize=2))
    with tempfile.TemporaryDirectory(dir=root,prefix=".revealed-") as folder:
        stage=Path(folder)
        path=stage/"replay.jsonl.gz"
        save_rows(path,details)
        terminal=summarize(details,predictions,mode)
        terminal.update(status="BLIND_TRAIN_GRAPH_REVEALED",contract_sha256=CONTRACT_SHA256,split="TRAIN",mode=mode,
                        input_seal_sha256=sha(root/"INPUTS.json"),prediction_seals_verified_at=committed_at,
                        prediction_proofs=proofs,truth_access_only_after_both_commits=True,
                        details_sha256=sha(path),duplicate_return_audit=duplicate,
                        null_seed_roots=list(NULL_KEYS),workers=workers,wall_s=monotonic()-start)
        write(stage/"complete.json",terminal)
        stage.rename(out)
    print(f"{terminal['decision']} {terminal['counts']['replicated']['direction_count']}/{terminal['scene_directions']} revealed directions in {terminal['wall_s']:.3f}s",flush=True)


def synthetic():
    def fixture(offset, ids, disconnected=False):
        points=np.zeros((9,32))
        points[:,0]=np.arange(9)+offset
        poses=np.zeros((9,8,3))
        poses[:,:,0]=(np.arange(9)+offset)[:,None]
        neighbors=nearest_neighbors(points,ids,2)
        if disconnected:
            neighbors=np.array([[j for j in range((i//3)*3,(i//3)*3+3) if j!=i] for i in range(9)])
        return Geometry(ids,points,poses,neighbors)

    a=fixture(0.,np.arange(9))
    b=fixture(.1,np.arange(9)+100)
    split=np.r_[np.ones(3),np.zeros(3),np.ones(3)]
    prediction=predict_one(a,b,split)
    targets=discovery_positions(prediction,b)
    assert prediction["has_evidence_pair"] and targets.tolist()==[[1,0,2],[7,6,8]]
    assert not predict_one(a,b,np.ones(9))["has_evidence_pair"]
    assert not predict_one(fixture(0.,a.ids,True),b,split)["has_evidence_pair"]
    assert evaluate_targets(b,split,targets)["replicated"]
    assert not evaluate_targets(b,np.ones(9),targets)["replicated"]
    disconnected=evaluate_targets(fixture(.1,b.ids,True),split,targets)
    assert disconnected["separated"] and not disconnected["replicated"]
    retained=prediction["repeated_weights"]
    assert retained["variants"]["weight_80_20"]["count_group"]!=retained["variants"]["weight_20_80"]["count_group"]
    assert retained["variants"]["weight_80_20"]["unique_id"]==retained["variants"]["weight_20_80"]["unique_id"]
    before=score_histogram(b,split)
    for key in NULL_KEYS:
        unique=null_order(b,"A->B","synthetic",key)
        assert score_histogram(b,split[unique])==before
    changed_scores=split.copy()
    changed_scores[0]=0.
    assert predict_one(a,b,split)==prediction
    forged=dict(prediction)
    forged["predictions"]=json.loads(json.dumps(prediction["predictions"]))
    forged["predictions"][1]["representatives"][0]["discovery_id"]=forged["predictions"][0]["representatives"][0]["discovery_id"]
    try:
        discovery_positions(forged,b)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate discovery target accepted")
    assert evaluate_targets(b,changed_scores,targets,True)["selected_scores"] != evaluate_targets(b,split,targets,True)["selected_scores"]
    points=np.array([[0.,0.],[0.,0.],[1.,0.],[-1.,0.],[0.,1.]])
    ids,represent,dupes=canonical_sites(points)
    assert (ids.tolist(),represent.tolist(),[j.tolist() for j in dupes])==([0,2,3,4],[0,0,2,3,4],[[0,1]])
    halves=partition(ids)
    assert not np.intersect1d(halves["A"],halves["B"]).size
    tied=nearest_neighbors(points[ids],ids,2)
    assert ids[tied[0]].tolist()==[2,3]
    path=TASK/"records/high-return-graph-synthetic.json"
    if path.exists():
        raise FileExistsError(path)
    write(path,dict(status="PASS",contract_sha256=CONTRACT_SHA256,valid_valley=True,all_tied_false_valley_rejected=True,
                    disconnected_full_graph_false_valley_rejected=True,geometry_duplicates_represent_min_id=True,
                    nearest_distance_ties_ordered_by_immutable_id=True,duplicate_heldout_target_rejected=True,
                    target_truth_changed_without_changing_prediction=True,all_cell_histograms_preserved=True,
                    n_permutations=len(NULL_KEYS),multiplicity_controls_exact=True))
    print("Synthetic valley, ties, duplicate leakage and within-cell controls passed",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ("prepare","predict","reveal","synthetic"):
        p=sub.add_parser(name)
        if name!="synthetic":
            p.add_argument("--mode",required=True,choices=("smoke","full"))
        if name=="predict":
            p.add_argument("--half",required=True,choices=HALVES)
        if name=="reveal":
            p.add_argument("--workers",type=int,default=4,choices=range(1,17))
    args=parser.parse_args()
    if args.command=="prepare":
        prepare(args.mode)
    elif args.command=="predict":
        predict(args.mode,args.half)
    elif args.command=="reveal":
        reveal(args.mode,args.workers)
    else:
        synthetic()
