"""Independently freeze and evaluate the native-observation and extra-teacher students."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
import uuid

import numpy as np
import torch

import infer_policies
import score_navsim as native
from features_data import TASK
from features_pack import sha
from qwen_backbone import EXPECTED_SHA, REVISION
from qwen_native_features import LAYOUT, MASK

FAMILIES = {"native": ("qwen_native_final_v1", "qwen_native_tiles_corpus", "qwen_native_tiles_full_plan"),
            "extra": ("extra_teacher_final_v1", "qwen_backbone_corpus", "qwen_backbone_full")}
NATIVE_RECIPE = TASK/"config/qwen-native-tiles-scratch.json"
NATIVE_RUN = TASK/"runtime/qwen_native_tiles_scratch"
NATIVE_DEV = TASK/"results/qwen-native-tune"
EXTRA_RUN = TASK/"runtime/extra_teacher_full_students"
EXTRA_INPUT = TASK/"runtime/extra_teacher_full_inputs/input-binding.json"
EXTRA_CONTRACT = TASK/"research/extra-teacher-contract.md"
QUALIFICATION = TASK/"records/extra_teacher_train512_qualification.json"
POLICY = {"input_width":2560,"width":192,"depth":2,"ego_only":False}
COHORT_FILES = {"token.npy","index.npy","z.npy","mask.npy","aux.npy","complete.json"}
SCORER_SOURCE = native.BINDING
SOURCE_FILES = ("qwen_isolated_final.py","qwen_isolated_final_report.py","infer_policies.py","score_policies.py",
                "qwen_final_score.py","qwen_final_evaluation.py","qwen_final_report.py","continuous.py","direct_actor.py")
NATIVE_ARMS = ("rank_levels","single_level","levels","distill")
EXTRA_ARMS = ("v1/rank","v1/single","v1/distill","static/rank","static/single","static/distill")


def read(path):
    return json.loads(Path(path).read_bytes(),object_pairs_hook=native.unique_object)


def store(path,document):
    with Path(path).open("x") as sink:
        json.dump(document,sink,indent=2,sort_keys=True,allow_nan=False)
        sink.write("\n")


@contextmanager
def staged(dest):
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage = dest.with_name(f".{dest.name}-{uuid.uuid4().hex}")
    stage.mkdir()
    try:
        yield stage
        stage.rename(dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def root_of(family,path=None):
    root = (Path(path).resolve() if path else TASK/"runtime"/FAMILIES[family][0])
    if root.parent != TASK/"runtime" or not root.name.startswith(FAMILIES[family][0]):
        raise ValueError("Use a separate registered output root for this family")
    return root


def cohort_projection(split):
    """Decode only a registered heldout split from the canonical metadata index."""
    if split not in ("TEST","NAVHARD"):
        raise ValueError("Evaluation projection supports only the two locked heldout sets")
    with SCORER_SOURCE.open("rb") as handle, mmap.mmap(handle.fileno(),0,access=mmap.ACCESS_READ) as raw:
        marker = re.search(rb'"'+split.encode()+rb'"\s*:\s*(\[)',raw)
        if marker is None:
            raise ValueError("Missing registered scoring split")
        start = marker.start(1)
        depth = 0
        for part in re.compile(rb'"(?:[^"\\]|\\.)*"|[\[\]{}]').finditer(raw,start):
            value = part.group()
            if value in (b"[",b"{"):
                depth += 1
            elif value in (b"]",b"}"):
                depth -= 1
                if depth == 0:
                    selected = raw[start:part.end()]
                    break
        else:
            raise ValueError("Could not close the registered scoring split")
        source_digest = hashlib.sha256(raw).hexdigest()
    payload = b'{"'+split.encode()+b'":'+selected+b'}\n'
    cohort = native.load_cohort(payload,split)
    return payload,cohort,source_digest


@contextmanager
def native_tools(binding):
    """Run the existing lossless scorer and report with split-only metadata."""
    with patch.object(native,"BINDING",binding):
        import qwen_final_evaluation as ev
        import qwen_final_score as score
        import qwen_final_report as report
        digest = sha(binding)
        with patch.object(ev,"BINDING_SHA",digest),patch.object(score,"BINDING_SHA",digest):
            yield ev,score,report


def checkpoint(path,expected,step):
    data = torch.load(path,map_location="cpu",weights_only=True)
    if sha(path)!=expected or (data["architecture"],data["spec"],data["step"])!=("continuous_actor",POLICY,step):
        raise ValueError(f"Unexpected frozen checkpoint category, SHA, or final step: {path}")
    infer_policies.load_policy(path,"cpu")
    return data["provenance"]


def select(models,family):
    arms = NATIVE_ARMS if family=="native" else EXTRA_ARMS
    seeds = [270781,270782] if family=="native" else [270781,270782,270783]
    if len(models)!=len(arms)*len(seeds) or len({row["name"] for row in models})!=len(models):
        raise ValueError("Lost a baseline or registered seed")
    representatives = {}
    for arm in arms:
        rows = [r for r in models if r["arm"]==arm]
        if sorted(r["seed"] for r in rows)!=seeds:
            raise ValueError("Each baseline must retain every registered training seed")
        if family=="native":
            rows.sort(key=lambda r:(-r["tune_epdms"],-r["tune_pdms"],r["seed"]))
        else:
            rows.sort(key=lambda r:r["seed"])
        representatives[arm] = rows[0]["name"]
    return representatives


def native_models():
    from qwen_final_evaluation import audit_tune, resource_table, world_binding

    recipe = read(NATIVE_RECIPE)
    matched_path = NATIVE_RUN/"native-matched-exposure.json"
    match = read(matched_path)
    roster = read(NATIVE_RUN/"receipt.json")
    expected = {row["name"] for row in recipe["trials"]}
    corpus = TASK/"runtime"/FAMILIES["native"][1]
    train,tune = [read(corpus/s/"complete.json") for s in ("TRAIN","TUNE")]
    if ({*roster["completed"]}!=expected or roster["failures"] or match["native_format"]!=LAYOUT
            or match["arms"]!=8 or any(d["format"]!=LAYOUT or not d["is_full"] for d in (train,tune))
            or (train["rows"],tune["rows"])!=(85813,17475)):
        raise ValueError("Incomplete or wrong native training population")
    tokens = sorted(world_binding("TUNE"))
    models = {}
    actual = defaultdict(list)
    for trial in recipe["trials"]:
        name = trial["name"]
        folder = NATIVE_RUN/name
        current = read(folder/"complete.json")
        step = (recipe["common"]|trial)["steps"]
        weights,pred = folder/"weights.pt",folder/"TUNE-plans.json"
        if (current["status"]!="complete" or current["recipe"]!=(recipe["common"]|trial)
                or current["recipe_sha256"]!=sha(NATIVE_RECIPE)
                or current["native_bridge_sha256"]!=sha(TASK/"src/qwen_native_train.py")
                or current["native_format"]!=LAYOUT or current["train"]!=train or current["tune"]!=tune
                or current["initial_sha256"] is not None or step!=26000
                or current["scene_exposures"]!=2*48*26000 or current["predictions_sha256"]!=sha(pred)):
            raise ValueError(f"Native final step is not from the registered scratch trial: {name}")
        for file,digest in current["source_sha256"].items():
            if sha(TASK/"src"/file)!=digest:
                raise ValueError(f"Native training dependency changed: {file}")
        provenance = checkpoint(weights,current["checkpoint_sha256"],step)
        if provenance!={"method":"static-bank","visual":LAYOUT,"representation_sha256":train["representation_sha256"]}:
            raise ValueError("Native actor was trained with a different representation")
        resource_table(pred,tokens)
        actual[str(trial["seed"])].append([current["first_exposure_sha256"],current["full_exposure_sha256"],
                                          current["scene_exposures"]])
        models[name] = {"name":name,"arm":trial["objective"],"seed":trial["seed"],"source":str(weights),
                        "sha256":current["checkpoint_sha256"],"checkpoint_provenance":provenance,
                        "training_receipt_sha256":sha(folder/"complete.json"),
                        "tune_predictions":{"path":str(pred),"sha256":sha(pred)}}
    if dict(actual)!=match["signatures"] or any(len({tuple(x) for x in rows})!=1 for rows in actual.values()):
        raise ValueError("The native warm-free exposure receipt changed")
    values,proof = audit_tune(NATIVE_DEV,expected,tokens,models)
    for name,row in models.items():
        row.update(tune_epdms=values["v2"][name]["value"],tune_pdms=values["v1"][name]["value"])
    return list(models.values()),{"selection_source":"native_full_TUNE_ePDMS_PDMS_seed",
            "recipe_sha256":sha(NATIVE_RECIPE),"train":train,"tune":tune,"tune_audit":proof,
            "exposure_sha256":sha(matched_path)}


def extra_models(training,input_path):
    from extra_teacher_students import CONTRACT, EXTRA, attached

    training,input_path = Path(training).resolve(),Path(input_path).resolve()
    allowed = TASK/"runtime"
    for path in (training,input_path):
        if not path.is_relative_to(allowed) or not path.relative_to(allowed).parts[0].startswith("extra_teacher"):
            raise ValueError("Extra teacher branch must consume only the isolated TRAIN artifacts")
    binding = read(input_path)
    qualification = read(QUALIFICATION)
    gate = binding["qualification"]
    attach = attached(gate["source"],hash_bytes=True)
    if (gate!=qualification or gate["qualified"]!=["v1"] or binding["profile"]!="full"
            or binding["status"]!="TRAIN_ONLY_INPUTS_BOUND" or binding["rows"]!=85813
            or binding["public_deployment_nominee"]!="v1-rank-s1" or binding["representative_seed"]!=270781
            or binding["settings"]["steps"]!=26000 or binding["settings"]["pairs"]!=48
            or binding["contract_sha256"]!=sha(CONTRACT) or binding["qwen_weights_sha256"]!=EXPECTED_SHA
            or set(binding["teachers"])!={"v1"} or binding["resource"]!=EXTRA):
        raise ValueError(f"Formal extra resource branch is missing its real v1-only TRAIN qualification: {attach}")
    for name,digest in binding["sources"].items():
        if sha(TASK/"src"/name)!=digest:
            raise ValueError(f"Extra student training dependency changed: {name}")
    matched_path = training/"matched-exposure.json"
    r = read(matched_path)
    names = {x["name"] for x in binding["trials"]}
    if (r["input_binding_sha256"]!=sha(input_path) or r["teachers"]!=binding["teachers"] or r["TUNE_opened"] is not False
            or r["representative_seed"]!=270781 or r["deployment_nominee"]!="v1-rank-s1"
            or set(r["retained_final_weights"])!=names or len(names)!=18):
        raise ValueError("Extra teacher student roster is incomplete")
    attached(binding["teachers"]["v1"]["plan"],hash_bytes=True)
    models,actual = [],defaultdict(set)
    for trial in binding["trials"]:
        name = trial["name"]
        folder = training/name
        doc = read(folder/"complete.json")
        weight = folder/"weights.pt"
        bound = doc["identity"]
        if (doc["status"]!="TRAIN_ONLY_FINAL_FROZEN" or doc["step"]!=26000 or doc["scene_exposures"]!=2*48*26000
                or doc["representative"]!=(trial["seed"]==270781) or doc["no_development_or_test_inputs"] is not True
                or bound["input_binding_sha256"]!=sha(input_path) or bound["trial"]!=trial or bound["resource"]!=EXTRA
                or bound["qwen_weights_sha256"]!=EXPECTED_SHA or bound["spec"]!=POLICY
                or doc["checkpoint_sha256"]!=r["retained_final_weights"][name]
                or bound["teacher"]!=binding["teachers"].get(trial["teacher"])):
            raise ValueError(f"Extra student is not a frozen declared TRAIN-only terminal step: {name}")
        if checkpoint(weight,doc["checkpoint_sha256"],26000)!=bound:
            raise ValueError("Extra student checkpoint changed its resource or architecture binding")
        actual[str(trial["seed"])].add(tuple(doc[key] for key in
            ("first_exposure_sha256","full_exposure_sha256_chain","initial_seed_state_sha256","scene_exposures")))
        models.append({"name":name,"arm":trial["teacher"]+"/"+trial["mode"],"seed":trial["seed"],
             "source":str(weight),"sha256":doc["checkpoint_sha256"],"checkpoint_provenance":bound,
             "training_receipt_sha256":sha(folder/"complete.json")})
    if (any(len(x)!=1 for x in actual.values()) or {k:list(next(iter(x))) for k,x in actual.items()}!=r["seed_signatures"]
            or len({next(iter(x))[2] for x in actual.values()})!=3):
        raise ValueError("Extra student exposure or initialization is inconsistent")
    return models,{"selection_source":"TRAIN_only_locked_seed1","TUNE_opened":False,"contract_sha256":sha(EXTRA_CONTRACT),
            "train_binding_sha256":sha(input_path),"train_exposure_sha256":sha(matched_path),
            "teacher_resources":binding["teachers"],"qualification_sha256":sha(QUALIFICATION)}


def frozen(root,family):
    path = root/"freeze"
    receipt = read(path/"complete.json")
    models = read(path/"models.json")
    main_arm = "rank_levels" if family=="native" else "v1/rank"
    if (receipt["family"]!=family or receipt["status"]!="independently_frozen_before_test"
            or receipt["all_heads"]!=len(models) or receipt["primary_arm"]!=main_arm
            or receipt["models_sha256"]!=sha(path/"models.json") or receipt["representatives"]!=select(models,family)
            or receipt["primary"]!=receipt["representatives"][main_arm]
            or receipt["source_sha256"]!={name:sha(TASK/"src"/name) for name in SOURCE_FILES}):
        raise ValueError("Independent freeze receipt or source changed")
    for row in models:
        cp = Path(row["checkpoint"])
        if cp.parent!=path or cp.name!=row["name"]+".pt" or sha(cp)!=row["sha256"]:
            raise ValueError("Published frozen actor changed")
    return models,receipt,{family:sha(path/"complete.json")}


def freeze(args):
    root = root_of(args.family,args.root)
    if (root/"freeze").exists():
        frozen(root,args.family)
        return
    if args.family=="native":
        models,provenance = native_models()
        key,comparators = "rank_levels",["single_level","levels","distill"]
    else:
        models,provenance = extra_models(args.training,args.training_binding)
        key,comparators = "v1/rank",["v1/single","static/rank"]
    reps = select(models,args.family)
    if args.family=="extra" and reps[key]!="v1-rank-s1":
        raise ValueError("Extra student deployment nominee changed")
    dest = root/"freeze"
    with staged(dest) as stage:
        for row in models:
            target = stage/(row["name"]+".pt")
            shutil.copyfile(row["source"],target)
            if sha(target)!=row["sha256"]:
                raise ValueError("Copied frozen checkpoint changed")
            target.chmod(0o400)
            row["checkpoint"] = str(dest/target.name)
        store(stage/"models.json",models)
        store(stage/"complete.json",{"status":"independently_frozen_before_test","family":args.family,
               "all_heads":len(models),"models_sha256":sha(stage/"models.json"),"representatives":reps,
               "primary":reps[key],"primary_arm":key,"registered_reference_arms":comparators,
               "provenance":provenance,"source_sha256":{n:sha(TASK/"src"/n) for n in SOURCE_FILES}})
    print(f"{args.family}: independently frozen {len(models)} heads, primary={reps[key]}",flush=True)


def observations(family,split,binding,cohort):
    _,corpus_name,plan_name = FAMILIES[family]
    corpus = TASK/"runtime"/corpus_name
    folder = corpus/split
    proof = read(folder/"complete.json")
    plans = TASK/"runtime"/plan_name
    plan = plans/split/"plan.json"
    if {p.name for p in folder.iterdir()}!=COHORT_FILES or (
            proof["split"],proof["rows"],proof["shape"],proof["is_full"],proof["representation_sha256"])!=(
            split,len(cohort),[64,2560],True,sha(plan)):
        raise ValueError("Heldout corpus is not observation-only or lacks full representation binding")
    n = len(cohort)
    token,index,z,mask,aux = [np.load(folder/(key+".npy"),mmap_mode="r",allow_pickle=False)
                             for key in ("token","index","z","mask","aux")]
    if (token.shape!=(n,) or token.dtype.kind!="U" or len(set(token))!=n or set(token)!=set(cohort)
            or index.shape!=(n,) or index.dtype!=np.int64 or len(set(index))!=n
            or z.shape!=(n,64,2560) or z.dtype!=np.uint16 or mask.shape!=(n,64) or mask.dtype!=bool
            or aux.shape!=(n,24) or aux.dtype!=np.float32 or not np.isfinite(aux).all()
            or hashlib.sha256(token.tobytes()).hexdigest()!=proof["token_sha256"]):
        raise ValueError("Heldout feature types, ordering or keys changed")
    files = {name:sha(folder/name) for name in sorted(COHORT_FILES)}
    if family=="native":
        p = read(plan)
        raw = TASK/"runtime/raw_vlm_causal_v1"/split/"plan.json"
        if (proof["format"]!=LAYOUT or p["format"]!=LAYOUT or p["supervised"] is not False
                or p["profile"]!="full" or p["split"]!=split or p["width"]!=2560
                or p["backbone"]["revision"]!=REVISION
                or p["backbone"]["files"]["model.safetensors"]["sha256"]!=EXPECTED_SHA
                or p["source_identity"][split]["raw_plan_sha256"]!=sha(raw)
                or not np.all(mask==MASK) or np.any(z[:,48:52])
                or proof["files"]!={k:v for k,v in files.items() if k!="complete.json"}):
            raise ValueError("Expected fixed 48 native image slots and four zero masked pads")
    else:
        with native_tools(binding) as (ev,_,__):
            ev.check_feature_plan(split,proof,plans)
        if not mask[:,:52].all():
            raise ValueError("Expected frozen single-front observation layout")
    widths = Counter(map(len,token))
    if widths!=({16:450,17:5462} if split=="NAVHARD" else {16:12146}):
        raise ValueError("Heldout key lengths changed")
    if split=="NAVHARD" and len(native.load_mapping(native.HARD_MAPPING.read_bytes(),dict.fromkeys(token),cohort))!=225:
        raise ValueError("Incomplete real and synthetic NAVHARD groups")
    return corpus,token.tolist(),{"files_sha256":files,"representation_sha256":sha(plan),"key_lengths":dict(widths)}


def infer(args):
    root = root_of(args.family,args.root)
    models,_,freeze_proof = frozen(root,args.family)
    if torch.cuda.device_count()!=args.devices:
        raise ValueError("Expected declared physical GPU allocation")
    split = args.split
    payload,cohort,official_sha = cohort_projection(split)
    dest = root/"inference"/split
    with staged(dest) as stage:
        binding = stage/"scoring-cohort.json"
        binding.write_bytes(payload)
        corpus,tokens,representation = observations(args.family,split,binding,cohort)
        roster = stage/"models.json"
        store(roster,[{"name":m["name"],"checkpoint":m["checkpoint"]} for m in models])
        results = stage/"plans"
        subprocess.run([sys.executable,"-B","-u",str(TASK/"src/infer_policies.py"),"--mode","launch",
                        "--corpus",str(corpus),"--split",split,"--models",str(roster),"--out",str(results),
                        "--devices",str(args.devices),"--batch","256"],cwd=TASK,check=True)
        envelopes = {}
        with native_tools(binding) as (ev,_,__):
            for model in models:
                name = model["name"]
                p = results/name/(split+"-plans.json")
                entry = read(p.parent/"complete.json")
                if (entry["state_sha256"],entry["predictions_sha256"],entry["count"],entry["split"])!=(
                        model["sha256"],sha(p),len(tokens),split):
                    raise ValueError("Inference cannot bind this frozen checkpoint and exact roster")
                ev.resource_table(p,tokens)
                envelopes[name] = {"path":str(dest/"plans"/name/p.name),"sha256":sha(p),
                                   "state_sha256":model["sha256"],"count":len(tokens)}
        store(stage/"complete.json",{"status":"inferred_observation_only","family":args.family,"split":split,
                "groups":freeze_proof,"scenes":len(tokens),"binding_sha256":sha(binding),
                "official_source_binding_sha256":official_sha,"representation":representation,
                "inference_source_sha256":sha(TASK/"src/infer_policies.py"),"models":envelopes})
    print(f"{args.family}/{split}: exact roster of {len(models)} heads on {len(cohort)} heldout observations",flush=True)


def infer_proof(root,family,split,models,freeze_proof):
    folder = root/"inference"/split
    binding = folder/"scoring-cohort.json"
    receipt = read(folder/"complete.json")
    projected,_,source_digest = cohort_projection(split)
    if ((receipt["status"],receipt["family"],receipt["split"],receipt["groups"],receipt["scenes"],
         receipt["binding_sha256"],receipt["inference_source_sha256"])!=(
          "inferred_observation_only",family,split,freeze_proof,native.COUNT[split],sha(binding),
          sha(TASK/"src/infer_policies.py")) or set(receipt["models"])!={m["name"] for m in models}
            or receipt["official_source_binding_sha256"]!=source_digest or binding.read_bytes()!=projected):
        raise ValueError("Missing family-specific full inferred trajectories")
    forecasts = receipt["models"]
    for model in models:
        name = model["name"]
        path = folder/"plans"/name/(split+"-plans.json")
        if forecasts[name]!={"path":str(path),"sha256":sha(path),"state_sha256":model["sha256"],"count":native.COUNT[split]}:
            raise ValueError("Forecast artifact changed after inference")
    return binding,forecasts


def score(args):
    root = root_of(args.family,args.root)
    models,_,freeze_proof = frozen(root,args.family)
    protocol = args.protocol
    split = "NAVHARD" if protocol=="navhard" else "TEST"
    if not 1<=args.workers<=len(os.sched_getaffinity(0)):
        raise ValueError("Request adequate CPU slots for native scoring")
    binding,forecasts = infer_proof(root,args.family,split,models,freeze_proof)
    with staged(root/"scores"/protocol) as stage, native_tools(binding) as (ev,native_score,_):
        tokens = sorted(ev.world_binding(split))
        opts = SimpleNamespace(protocol=protocol,split=split,output=stage/"native",smoke=False,panel=None,
                               verify_scenes=4,workers=args.workers,
                               predictions=[f'{name}={item["path"]}' for name,item in forecasts.items()])
        native_score.evaluate_exact(opts)
        evidence = native_score.check_output(opts.output,protocol,split,tokens,forecasts,smoke=False)
        store(stage/"complete.json",{"status":"official_qwen_frozen_full","family":args.family,**evidence,
              "groups_freeze":freeze_proof,"inference_receipt_sha256":sha(root/"inference"/split/"complete.json"),
              "predictions":forecasts})
    print(f"{args.family}/{protocol}: accepted full native scorer and all {len(models)} frozen heads",flush=True)


def smoke(args):
    root = root_of("native",args.root)
    sources = (("native","runtime/qwen_native_tiles_dsw_corpus","runtime/qwen_native_tiles_dsw_grid/rank-levels-w192-s1/weights.pt"),
               ("extra","runtime/extra_teacher_dsw_inputs","runtime/extra_teacher_dsw_grid/v1-rank-s1/weights.pt"))
    with staged(root/"engineering") as stage:
        evidence = {}
        for kind,corpus,checkpoint_path in sources:
            out = stage/kind
            (out/"lanes").mkdir(parents=True)
            roster = out/"models.json"
            store(roster,[{"name":"engineering","checkpoint":str(TASK/checkpoint_path)}])
            n = len(np.load(TASK/corpus/"TRAIN/token.npy",allow_pickle=False))
            infer_policies.worker(SimpleNamespace(models=roster,corpus=TASK/corpus,split="TRAIN",device="cpu",
                                                   out=out,devices=n,rank=0,batch=1))
            with np.load(out/"lanes/000.npz",allow_pickle=False) as f:
                if f["plans"].shape!=(1,1,8,3) or not np.isfinite(f["plans"]).all():
                    raise ValueError("Real CPU observer did not emit one finite plan")
            evidence[kind] = {"TRAIN_inputs":1,"checkpoint_sha256":sha(TASK/checkpoint_path)}
        binding,_,_ = cohort_projection("NAVHARD")
        path = stage/"scoring-cohort.json"
        path.write_bytes(binding)
        import score_policies
        class S:
            protocol="navhard"
            output=stage/"writer-smoke"
        token = "00000000000000001"
        def fake_evaluate(options):
            roster,_,_ = score_policies.inputs(None,None)
            options.output.mkdir()
            score_policies.write_array(options.output/"tokens.npy",np.asarray(roster,dtype="U16"))
        with native_tools(path) as (_,adapter,__):
            with patch.object(score_policies,"evaluate",fake_evaluate),patch.object(
                    score_policies,"inputs",lambda *_:([token],None,{})):
                adapter.evaluate_exact(S())
        if np.load(S.output/"tokens.npy",allow_pickle=False).tolist()!=[token]:
            raise ValueError("Lossless adapter truncated an engineering 17-character identity")
        store(stage/"complete.json",{"status":"cpu_only_engineering","single_real_TRAIN_candidate_per_family":evidence,
             "lossless_17_token":True,"test_scores_executed":False,"TUNE_opened":False})
    print("Two actual CPU TRAIN predictions and lossless writer healthy; no scoring executed.",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ("freeze","infer","score","smoke"):
        p=sub.add_parser(name)
        p.add_argument("--root",type=Path)
        if name!="smoke":
            p.add_argument("--family",choices=FAMILIES,required=True)
        if name=="freeze":
            p.add_argument("--training",type=Path,default=EXTRA_RUN)
            p.add_argument("--training-binding",type=Path,default=EXTRA_INPUT)
        if name=="infer":
            p.add_argument("--split",choices=("TEST","NAVHARD"),required=True)
            p.add_argument("--devices",type=int,choices=(16,),default=16)
        if name=="score":
            p.add_argument("--protocol",choices=native.VERSION,required=True)
            p.add_argument("--workers",type=int,default=32)
    args=parser.parse_args()
    torch.set_num_threads(1)
    globals()[args.command](args)


if __name__=="__main__":
    main()
