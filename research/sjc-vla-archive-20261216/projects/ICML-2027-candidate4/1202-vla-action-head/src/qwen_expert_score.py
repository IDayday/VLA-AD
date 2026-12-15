"""Run lossless native scoring and pair the fixed SFT command with eight frozen students."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import score_navsim as native
from qwen_expert_direct import MODEL_NAME, SEED, SOURCE_PLAN, TASK, local
from qwen_expert_pack import ROOT, accepted, binding
from qwen_isolated_final import (frozen, infer_proof, native_tools, read, root_of, sha, staged, store)
from qwen_isolated_final_report import contrast


def predictions(root,split,bind,bind_sha):
    folder=root/"inference"/split
    path=folder/(split+"-plans.json")
    row=read(folder/"complete.json")
    metadata={MODEL_NAME:{"path":str(path),"sha256":sha(path),
                          "state_sha256":bind["release"]["expert"]["weights_sha256"],"count":bind["counts"][split]}}
    if (row["status"],row["scenes"],row["split"],row["groups"],row["models"])!=(
        "EXACT_OFFICIAL_SFT_DIRECT_INFERRED",bind["counts"][split],split,{"native_expert":bind_sha},metadata):
        raise ValueError("No scoring before an exact single-trajectory full official manifest")
    return metadata


def score(args):
    root=local(args.root)
    bind,bind_sha=binding(root)
    protocol=args.protocol
    split="NAVHARD" if protocol=="navhard" else "TEST"
    source=root/f"{split}-cohort.json"
    if not 1<=args.workers<=len(os.sched_getaffinity(0)):
        raise ValueError("Request sufficient native scoring CPU workers")
    forecasts=predictions(root,split,bind,bind_sha)
    with staged(root/"scores"/protocol) as stage, native_tools(source) as (ev,scorer,_):
        tokens=sorted(ev.world_binding(split))
        options=SimpleNamespace(protocol=protocol,split=split,output=stage/"native",smoke=False,panel=None,
                                verify_scenes=4,workers=args.workers,
                                predictions=[f'{MODEL_NAME}={forecasts[MODEL_NAME]["path"]}'])
        scorer.evaluate_exact(options)
        evidence=scorer.check_output(options.output,protocol,split,tokens,forecasts,smoke=False)
        store(stage/"complete.json",{"status":"official_qwen_frozen_full",**evidence,
           "groups_freeze":{"native_expert":bind_sha},"inference_receipt_sha256":sha(root/"inference"/split/"complete.json"),
           "predictions":forecasts,"expert_release":bind["release"]})
    print(f"Accepted exact native SFT direct {protocol} scoring",flush=True)


def shared_prompts(root,bind,bind_sha):
    observed = {}
    for item in bind["chunks"]:
        if accepted(root,item,bind_sha,hash_bytes=True) is None:
            raise FileNotFoundError("Missing original expert processor-token evidence")
        for row in read(root/"blocks"/item["id"]/"observations.json"):
            key = row["query"]
            if key in observed:
                raise ValueError("Duplicate original expert observation")
            observed[key] = row
    count = {}
    source = TASK/"runtime/qwen_native_tiles_features"
    for split in ("TEST","NAVHARD"):
        folder = SOURCE_PLAN/split
        plan_path = folder/"plan.json"
        plan = read(plan_path)
        count[split] = 0
        if bind["source_observations"][split]["plan_sha256"]!=sha(plan_path):
            raise ValueError("Shared source native plan changed")
        for item in plan["chunks"]:
            incoming = folder/(item["name"]+".json")
            chunk = source/split/item["name"]
            receipt = read(chunk/"complete.json")
            if (sha(incoming)!=item["sha256"] or receipt["input_sha256"]!=item["sha256"]
                    or receipt["plan_sha256"]!=sha(plan_path)):
                raise ValueError("Native student processor metadata is bound to another input")
            arrays = {}
            for field in ("token","grid","prompt_digest"):
                name = field+".npy"
                if sha(chunk/name)!=receipt["files"][name]:
                    raise ValueError("Native student processor metadata changed")
                arrays[field] = np.load(chunk/name,allow_pickle=False)
            rows = read(incoming)
            if arrays["token"].tolist()!=[r["token"] for r in rows]:
                raise ValueError("Native student processor token order changed")
            for i,case in enumerate(rows):
                actual = observed[case["query"]]
                if (actual["token"]!=case["token"] or actual["log"]!=case["log_name"]
                        or actual["input_ids_sha256"]!=arrays["prompt_digest"][i].tobytes().hex()
                        or actual["visual_grid_thw"]!=arrays["grid"][i].tolist()):
                    raise ValueError("Different original prompt token sequence or visual grid in the comparison")
                count[split] += 1
    if count!=bind["counts"]:
        raise ValueError("Shared processor validation is not the complete paired manifest")
    return count


def pair(args):
    root=local(args.root)
    bind,bind_sha=binding(root)
    students_root=root_of("native",args.students_root)
    students,freeze,student_proof=frozen(students_root,"native")
    parity = shared_prompts(root,bind,bind_sha)
    expert_proof={"native_expert":bind_sha}
    teacher=[{"name":MODEL_NAME}]
    result, arrays = {},{}
    for protocol in ("v1","v2","navhard"):
        split="NAVHARD" if protocol=="navhard" else "TEST"
        binding_path=root/f"{split}-cohort.json"
        predictions(root,split,bind,bind_sha)
        student_binding,_=infer_proof(students_root,"native",split,students,student_proof)
        student_inference=read(students_root/"inference"/split/"complete.json")
        if student_inference["representation"]["representation_sha256"]!=bind["source_observations"][split]["plan_sha256"]:
            raise ValueError("Native student and public expert use different common observation plan")
        if sha(binding_path)!=sha(student_binding):
            raise ValueError("Public expert and student official evaluator cohorts differ")
        with native_tools(binding_path) as (_,__,report):
            expert_score, expert_values, expert_unit, expert_log = report.scoring_data(root,protocol,teacher,expert_proof)
            student_score, student_values, student_unit, student_log = report.scoring_data(
                students_root,protocol,students,student_proof)
            if not np.array_equal(expert_unit,student_unit) or not np.array_equal(expert_log,student_log):
                raise ValueError("Pairing source recordings and complete official units changed")
            baseline=expert_values[MODEL_NAME]
            deltas={k:v-baseline for k,v in student_values.items()}
            all_heads={k:contrast(report.stat_unit,v,student_log,protocol) for k,v in deltas.items()}
            objectives={}
            for objective,name in freeze["representatives"].items():
                arms=sorted([r for r in students if r["arm"]==objective],key=lambda r:r["seed"])
                seeds=[r["name"] for r in arms]
                if name not in seeds or len(seeds)!=2:
                    raise ValueError("Changed frozen native scratch representative")
                objectives[objective]={"representative":name,"representative_pair":all_heads[name],
                    "native_student_seed_mean_pair":contrast(report.stat_unit,
                         np.stack([deltas[s] for s in seeds]).mean(0),student_log,protocol),
                    "all_student_seeds":{s:all_heads[s] for s in seeds}}
        result[protocol]={"expert":expert_score,"students":student_score,"paired_students_minus_expert":all_heads,
                          "by_prespecified_student_objective":objectives,"primary":freeze["primary"]}
        names=list(deltas)
        arrays[protocol]={"units":student_unit,"source_recordings":student_log,"expert_scores_pp":baseline,
                          "student_names":np.asarray(names),"paired_student_minus_expert_pp":np.stack([deltas[k] for k in names])}
    with staged(root/"paired") as stage:
        for key,values in arrays.items():
            with (stage/f"{key}.npz").open("xb") as file:
                np.savez_compressed(file,**values)
        store(stage/"complete.json",{"status":"OFFICIAL_DIRECT_SFT_VS_FROZEN_NATIVE_SCRATCH",
             "expert_binding_sha256":bind_sha,"student_freeze_sha256":student_proof["native"],"expert":MODEL_NAME,
             "expert_fixed_seed":SEED,"keep_every_student_seed":True,"training_seed_and_expert_noise_not_paired":True,
             "exact_shared_prompt_ids_and_image_grid_counts":parity,
             "recording_bootstrap_draws":report.DRAWS,"bootstrap_seed":report.BOOT_SEED,"protocols":result,
             "arrays":{p:sha(stage/(p+".npz")) for p in arrays}})
    print("Accepted paired public expert and all eight native observations students.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("score","pair"):
        q=sub.add_parser(name)
        q.add_argument("--root",type=Path,default=ROOT)
        if name=="score":
            q.add_argument("--protocol",choices=native.VERSION,required=True)
            q.add_argument("--workers",type=int,default=32)
        else:
            q.add_argument("--students-root",type=Path)
    args=p.parse_args()
    globals()[args.command](args)


if __name__=="__main__":
    main()
