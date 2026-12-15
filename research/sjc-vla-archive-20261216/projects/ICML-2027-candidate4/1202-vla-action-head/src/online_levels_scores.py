"""Native online-levels scoring and the two registered TUNE decision gates."""
import argparse
from collections import Counter
import csv
import gzip
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from features_data import read_json
from lora_vlm_data import json_write, ref, signed
from lora_vlm_eval_input import COUNTS
from online_levels_eval import (ARMS, CONTRACT_SHA, TASK, TOP, admission, contract, file_sha, gate_path,
                                gate_record, partition, positive_gate, verified_profile)


DRAWS = 5000
BOOT_SEED = 271023
FREEZE = TASK / "weights/frozen-primary-v1"
CONTROLS = {
    "joint_rank_minus_head_rank": ("joint-rank", "head-rank"),
    "joint_rank_minus_joint_single": ("joint-rank", "joint-single"),
    "joint_single_minus_head_single": ("joint-single", "head-single"),
    "head_rank_minus_head_single": ("head-rank", "head-single"),
}


def input_rows(root, profile):
    from lora_vlm_eval import source_rows

    rows = [row for c in profile["chunks"] for row in source_rows(root,c)]
    count = COUNTS[profile["split"]]
    if len(rows)!=count or len({z["token"] for z in rows})!=count:
        raise ValueError("Missing complete causal inference input roster")
    return rows


def verified_predictions(split, seed):
    root,p,i=verified_profile(split,seed)
    path=root/"comparison.json"
    match=read_json(path)
    if (match["profile"]!=i or match["split"]!=split or match["engineering"]
            or match["matched_observations"]!=COUNTS[split] or set(match["arms"])!=set(ARMS)):
        raise ValueError("A complete four-policy official score requires the frozen observation comparison")
    output={}
    common=None
    for arm in ARMS:
        q=match["arms"][arm]
        release=root/arm/"complete.json"
        r=read_json(release)
        if (r["profile"],r["arm"],r["weights"],r["split"],r["engineering"],r["observations"],
                r["predictions"],r["original_input_sha256"])!=(
                i,arm,p["arms"][arm]["weights"],split,False,COUNTS[split],q["predictions"],q["original_input_sha256"]):
            raise ValueError(f"Unbound final original-image prediction: {arm}")
        pred=file_sha(r["predictions"])
        if Path(pred["path"])!=root/arm/f"{split}-plans.json":
            raise ValueError("Unexpected prediction path")
        if common is not None and common!=r["original_input_sha256"]:
            raise ValueError("Models did not consume the same actual observation input hashes")
        common=r["original_input_sha256"]
        output[arm]={"path":pred["path"],"sha256":pred["sha256"],"release":ref(release),
                     "training_profile":p["arms"][arm]["train_profile"],"weights":p["arms"][arm]["weights"]}
    return root,p,i,output,ref(path),common


def score(split,seed,version,workers):
    # Admission precedes loading any TEST/NavHard observations, predictions or metric caches.
    authority=admission(split,seed)
    if (version=="navhard")!=(split=="NAVHARD"):
        raise ValueError("Use NavHard's two-stage native scorer only on its exact native split")
    if not 1<=workers<=len(os.sched_getaffinity(0)):
        raise ValueError("CPU worker count exceeds allocation")
    from qwen_final_score import check_output, evaluate_exact
    import score_policies

    root,p,i,pred,match,actual=verified_predictions(split,seed)
    tokens=[r["token"] for r in input_rows(root,p)]
    dest=root/f"score-{version}"
    if dest.exists():
        raise FileExistsError(dest)
    output=dest.with_name(f".{dest.name}-{uuid4().hex}")
    # Pin the existing official evaluator and its lossless U17 publication adapter.
    opts=SimpleNamespace(protocol=version,split=split,output=output,smoke=False,panel=None,
                         workers=workers,verify_scenes=4,predictions=[f"{arm}={pred[arm]['path']}" for arm in ARMS])
    score_policies.native.TASK=root
    try:
        evaluate_exact(opts)
        evidence=check_output(output,version,split,tokens,pred,smoke=False)
        if split=="NAVHARD" and evidence["key_lengths"]!={"16":450,"17":5462}:
            raise ValueError("Lossless NavHard coverage is required")
        core={"path":str(dest/"complete.json"),"sha256":ref(output/"complete.json")["sha256"]}
        json_write(output/"online-release.json",{"status":"SIGNED_OFFICIAL_SCORE_ONLINE_LEVELS","profile":i,"comparison":match,
                 "admission":authority,"original_input_sha256":actual,"predictions":pred,"core":core,
                 "evidence":evidence,"score_gate_source":ref(Path(__file__))})
        output.rename(dest)
    finally:
        if output.exists():
            import shutil
            shutil.rmtree(output)
    print(f"Official {version} binding accepted for all four arms, {len(tokens)} {split} scenes",flush=True)


def history_identity(seed):
    catalog=TASK/"runtime/corpus-raw/TUNE/complete.json"
    corpus=read_json(catalog)
    selection=read_json(FREEZE/"selection.json")
    family=read_json(FREEZE/"models.json")
    if (selection["status"]!="frozen_on_complete_TUNE" or selection["development_scenes"]!=17475
            or selection["primary_name"]!="primary-s2" or selection["models_sha256"]!=ref(FREEZE/"models.json")["sha256"]):
        raise ValueError("Original first-freeze representative binding changed")
    (first,)=tuple(m for m in family if m["name"]==selection["primary_name"])
    run=TASK/"runs/raw-mechanism-v1"/f"reversal-s{seed}"
    primary=Path(first["original"]).parent
    if first["group"]!="rank-levels" or primary!=TASK/"runs/level-confirm/rank-levels-s2":
        raise ValueError("Unregistered historical primary source")
    frozen=signed(Path(first["checkpoint"]),first["sha256"])
    from online_levels_train import ACTORS

    result={}
    for label,r,card,expect in (
            ("warm",run,TASK/"results/raw-mechanism-tune",ACTORS[seed]),
            ("first-freeze",primary,TASK/"results/level-confirm-tune",first["sha256"])):
        complete=r/"complete.json"
        rr=read_json(complete)
        h=signed(r/"weights.pt",expect)
        hist=r/"history.json"
        if (rr["status"],rr["spec"]["input_width"],rr["spec"]["ego_only"],rr["tune"])!=("complete",1536,False,corpus):
            raise ValueError("Historical baseline is missing its complete original front-camera TUNE provenance")
        trace=read_json(hist)
        sha_checkpoint=rr.get("weights_sha256",rr.get("checkpoint_sha256"))
        if (sha_checkpoint or trace[-1]["weights_sha256"])!=h["sha256"]:
            raise ValueError("An actual historical TUNE forecast must use the final bound weight")
        pred=ref(r/"TUNE-plans.json")
        refs=[ref(catalog),ref(complete),ref(hist),h,pred]
        if label=="first-freeze":
            refs.extend((ref(FREEZE/"selection.json"),ref(FREEZE/"models.json"),frozen))
            for protocol in ("v1","v2"):
                proof=card/protocol/"complete.json"
                if selection["inputs"][str(proof.relative_to(TASK))]!=ref(proof)["sha256"]:
                    raise ValueError("First-freeze historical TUNE receipt no longer matches its registered sources")
        result[label]={"root":card,"arm":r.name,"predictions":pred,"sources":refs,
                       "entry":"original complete TUNE using frozen raw1536 VLM features and archived submitted trajectories"}
    return result


def load_tune_scores(root, version, arms, tokens, logs):
    import score_navsim as native

    complete=root/"complete.json"
    r=read_json(complete)
    tensor=root/"tokens.npy"
    frozen=np.load(tensor,allow_pickle=False)
    if ((r["status"],r["protocol"],r["split"],r["scenes"],r["full_split_count"],r["full_split_covered"],
         r["binding_sha256"],r["groups"],r["value_unit"],r["per_scene_value_unit"])!=(
         "complete",version,"TUNE",17475,17475,True,ref(native.BINDING)["sha256"],None,"percentage_points","0_to_1")
            or frozen.dtype.kind!="U" or frozen.shape!=(17475,)
            or sorted(tokens)!=frozen.tolist() or ref(tensor)["sha256"]!=r["tokens_sha256"]):
        raise ValueError("Expected exactly 17,475 official matching TUNE rows in the registered native units")
    out={}
    clocks=None
    lineage=[ref(complete),ref(tensor)]
    coverage=set(tokens)
    for display,info in arms.items():
        arm=info["arm"]
        m=r["predictions"][arm]
        signed_pred=file_sha(info["predictions"])
        if (m["file"],m["sha256"],m["source_scene_count"])!=(signed_pred["path"],signed_pred["sha256"],17475):
            raise ValueError("Published TUNE scores refer to a different frozen trajectory")
        proof=r["models"][arm]
        table=root/arm/"per-scene.csv.gz"
        lineage.append(signed(table,proof["files_sha256"][table.name]))
        q={}
        time={}
        with gzip.open(table,"rt",encoding="utf-8",newline="") as stream:
            rows=csv.DictReader(stream)
            header=set(rows.fieldnames or ())
            if not {"token","score"}.issubset(header) or (version=="v2" and not {
                    "two_frame_extended_comfort","pdm_score","log_name","start_time"}.issubset(header)):
                raise ValueError("v2 must be the complete post-EC native score, and v1 native PDMS")
            for row in rows:
                token=row["token"]
                if token in q or token not in coverage:
                    raise ValueError("Unexpected or repeated official source token")
                value=float(row["score"])
                if not np.isfinite(value) or not 0<=value<=1:
                    raise ValueError("Malformed native 0–1 scene score")
                q[token]=100*value
                if version=="v2":
                    stamp=float(row["start_time"])
                    if not np.isfinite(stamp) or row["log_name"]!=logs[token]:
                        raise ValueError("Native ePDMS row does not identify the same temporal scene")
                    time[token]=stamp
        if q.keys()!=coverage or (clocks is not None and clocks!=time):
            raise ValueError("Incomplete scene or inter-policy temporal identity")
        if version=="v2":
            clocks=time
        out[display]=np.asarray([q[t] for t in tokens],dtype=float)
        if not np.isclose(out[display].mean(),proof["value"],atol=1e-8,rtol=0):
            raise ValueError("Independent arithmetic mean does not match the native complete score")
    return out,lineage,clocks


def cluster(sessions):
    names, codes, counts = np.unique(sessions, return_inverse=True, return_counts=True)
    if len(names) != 32 or min(counts)<1:
        raise ValueError("TUNE inference must cover all 32 original source recordings")
    draws=np.random.default_rng(BOOT_SEED).multinomial(len(names),np.ones(len(names))/len(names),size=DRAWS)
    return codes,counts,draws


def paired_difference(values,witness):
    codes,n,draws=witness
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or len(x)!=len(codes) or not np.isfinite(x).all():
        raise ValueError("Every paired comparison needs all signed TUNE draws")
    means=(draws@np.bincount(codes,weights=x,minlength=len(n)))/(draws@n)
    return {"gain_points":float(x.mean()),"recording_ci95":np.quantile(means,[.025,.975]).tolist(),
            "scenes":len(codes),"recordings":len(n)}


def studies(arms,witness):
    contrasts={label:paired_difference(arms[a]-arms[b],witness) for label,(a,b) in CONTROLS.items()}
    contrasts["adapter_by_rank_interaction"]=paired_difference(
        (arms["joint-rank"]-arms["head-rank"])-(arms["joint-single"]-arms["head-single"]),witness)
    return {"arm_means_points":{k:float(v.mean()) for k,v in arms.items()},"paired":contrasts,
            "against_historical_baselines":{arm:{base:paired_difference(arms[arm]-arms[base],witness)
                                                for base in ("warm","first-freeze")} for arm in ARMS}}


def new_tune(seed, version, tokens, logs):
    root,p,i,forecast,match,input_sha=verified_predictions("TUNE",seed)
    score_root=root/f"score-{version}"
    path=score_root/"online-release.json"
    rr=read_json(path)
    if (rr["status"],rr["comparison"],rr["profile"],rr["predictions"],rr["admission"],rr["original_input_sha256"])!=(
            "SIGNED_OFFICIAL_SCORE_ONLINE_LEVELS",match,i,forecast,p["admission"],input_sha):
        raise ValueError("TUNE scores must come from the four signed live online predictions")
    file_sha(rr["core"])
    arms={name:{"arm":name,"predictions":entry} for name,entry in forecast.items()}
    data,refs,clocks=load_tune_scores(score_root,version,arms,tokens,logs)
    profiles={f"{a}-s{seed}":forecast[a]["training_profile"] for a in ARMS}
    return data,profiles,[*refs,ref(path),i,match,*(x["release"] for x in forecast.values())],clocks


def unique_refs(sources):
    result={}
    for item in sources:
        key=item["path"]
        if key in result and result[key]!=item:
            raise ValueError("Two distinct histories use the same file path")
        result[key]=item
    return list(result.values())


def gate(stage, secondary):
    contract()
    if stage==3:
        gate_record(1)
    seeds=(1,) if stage==1 else (1,2,3)
    out=gate_path(stage).parent
    if out.exists():
        raise FileExistsError(out)
    root,prof,_=verified_profile("TUNE",1)
    rows=input_rows(root,prof)
    tokens=[r["token"] for r in rows]
    sessions=[r["session"] for r in rows]
    logs={r["token"]:r["log_name"] for r in rows}
    records=cluster(sessions)
    release={}
    bindings={}
    exposure={}
    input_hash=set()
    sources=[]
    baseline={s:history_identity(s) for s in seeds}
    for s in seeds:
        _,p,r,_,_,h=verified_predictions("TUNE",s)
        exposure[s]=p["train_input_match"]["common_exposure_sha256"]
        input_hash.add(h)
        if p["inputs_receipt"]!=prof["inputs_receipt"]:
            raise ValueError("All seeds must share the same originally sealed TUNE input roster")
        sources.extend((r,p["inputs_receipt"]))
    if len(input_hash)!=1 or len(set(exposure.values()))!=1:
        raise ValueError("Frozen starts use the same full original RGB observation and TRAIN exposure ledgers")
    for v in ("v2","v1") if secondary else ("v2",):
        matrices={}
        clocks=None
        for s in seeds:
            q,profiles,bound,stamp=new_tune(s,v,tokens,logs)
            sources.extend(bound)
            bindings.update(profiles)
            if clocks is not None and clocks!=stamp:
                raise ValueError("TUNE cross-seed EC scene clocks differ")
            clocks=stamp
            for name,b in baseline[s].items():
                x,refs,clock=load_tune_scores(b["root"]/v,v,{name:b},tokens,logs)
                if clocks!=clock:
                    raise ValueError("Historical baseline differs in the native per-scene temporal signature")
                q.update(x)
                sources.extend((*refs,*b["sources"]))
            matrices[s]=q
        average={name:np.mean([matrices[s][name] for s in seeds],axis=0) for name in matrices[1]}
        release[v]={"pooled_matched_seed_mean":studies(average,records),
                    "per_seed":{s:studies(matrices[s],records) for s in seeds}}
    contrasts=release["v2"]["pooled_matched_seed_mean"]["paired"]
    tests={k:contrasts[k] for k in ("joint_rank_minus_head_rank","joint_rank_minus_joint_single")}
    verdict=positive_gate(tests)
    if len(bindings)!=4*len(seeds):
        raise ValueError("Cannot make a decision without every registered profile")
    out.parent.mkdir(parents=True,exist_ok=True)
    work=out.with_name(f".{out.name}-{uuid4().hex}")
    work.mkdir()
    try:
        report={"status":"ONLINE_LEVELS_NATIVE_TUNE_ANALYSIS","split":"TUNE",
                "primary_protocol":"v2 one-stage native score including adjacent-frame EC",
                "recording_bootstrap":{"seed":BOOT_SEED,"draws":DRAWS,"unit":"source recording",
                                       "weight":"resample recording and recompute scene-weighted paired mean"},
                "historical_inputs":"Frozen original raw1536 historical predictions on the exact same official TUNE roster. Live observation hashes are compared only among current original-image arms.",
                "reports":release,"exposure_by_seed":exposure,"live_common_input_sha256":next(iter(input_hash)),
                "recording_scene_counts":dict(Counter(sessions)),"scenes":len(tokens),"recordings":32,"seeds":list(seeds)}
        json_write(work/"report.json",report)
        final_report={"path":str(out/"report.json"),"sha256":ref(work/"report.json")["sha256"]}
        r={"status":"ONLINE_LEVELS_TUNE_GATE","stage":stage,"contract_sha256":CONTRACT_SHA,"split":"TUNE","scenes":len(tokens),
           "recordings":32,"seeds":list(seeds),"primary_protocol":"v2","representative_seed":1,"go":verdict,
           "gate":{"passed":verdict,**tests},"training_profiles":bindings,"sources":unique_refs([*sources,final_report]),
           "stage_if_pass":"TRAIN s2 and s3" if stage==1 else "freeze all four seed-1 arms on official TEST/NavHard",
           "test_values_read_by_gate":False,"gate_source":ref(Path(__file__))}
        json_write(work/"complete.json",r)
        work.rename(out)
    finally:
        if work.exists():
            import shutil
            shutil.rmtree(work)
    print(f"ONLINE_LEVELS_TUNE_GATE stage {stage} go={verdict}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest="command",required=True)
    s=cmd.add_parser("score")
    s.add_argument("--split",choices=("TUNE","TEST","NAVHARD"),default="TUNE")
    s.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    s.add_argument("--protocol",choices=("v1","v2","navhard"),default="v2")
    s.add_argument("--workers",type=int,default=32)
    g=cmd.add_parser("gate")
    g.add_argument("--stage",type=int,choices=(1,3),required=True)
    g.add_argument("--include-v1",action="store_true")
    a=p.parse_args()
    if a.command=="gate":
        return gate(a.stage,a.include_v1)
    return score(a.split,a.seed,a.protocol,a.workers)


if __name__=="__main__":
    main()
