"""Prepare and execute the four frozen online-levels arms on the original image roster."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from features_data import TASK, read_json
from lora_vlm_data import json_write, ref, signed
from lora_vlm_eval_input import COUNTS, observations, references


TOP = TASK / "runtime/lora_vlm_online_eval"
CONTRACT = TASK / "research/online-levels-scaling.md"
CONTRACT_SHA = "fd724e1703e89fdfac3a6c57920280323b9d5783de657fb363e2c6868c3883d1"
ARMS = ("joint-rank", "head-rank", "joint-single", "head-single")
DECK = TASK / "runtime/lora_vlm_online_levels_inputs"
CARD_COUNT = 16
OBS = TASK / "src/lora_vlm_eval.py"
ENTRY = Path(__file__).resolve()


def run_name(arm, seed):
    return TASK / "runtime" / f"lora_vlm_online_{arm}_s{seed}"


def partition(split, seed):
    if split not in COUNTS or seed not in (1, 2, 3) or split != "TUNE" and seed != 1:
        raise ValueError("Formal inference is fixed to seed 1 for all four arms")
    return TOP / f"{split}-s{seed}"


def contract():
    return signed(CONTRACT, CONTRACT_SHA)


def file_sha(obj):
    seen = signed(Path(obj["path"]), obj["sha256"])
    if any(obj[k] != v for k, v in seen.items()):
        raise ValueError("Reference identity changed")
    return seen


def gate_path(stage):
    return TOP / ("gate-s1" if stage == 1 else "gate-s123") / "complete.json"


def positive_gate(contrasts):
    a = contrasts["joint_rank_minus_head_rank"]
    b = contrasts["joint_rank_minus_joint_single"]
    ci = a["recording_ci95"]
    val = [a["gain_points"], b["gain_points"], *ci]
    if not all(np.isfinite(val)) or len(ci) != 2 or ci[0] > ci[1]:
        raise ValueError("Malformed paired TUNE contrast")
    return bool(a["gain_points"] >= .20 and ci[0] > 0 and b["gain_points"] > 0)


def gate_record(stage):
    p = gate_path(stage)
    d = read_json(p)
    required = (1,) if stage == 1 else (1, 2, 3)
    names = {f"{arm}-s{s}" for arm in ARMS for s in required}
    if ((d["status"], d["stage"], d["contract_sha256"], d["scenes"], d["recordings"],
         d["seeds"], d["primary_protocol"], d["representative_seed"]) !=
            ("ONLINE_LEVELS_TUNE_GATE", stage, CONTRACT_SHA, 17475, 32, list(required), "v2", 1)
            or set(d["training_profiles"]) != names
            or d["go"] is not d["gate"]["passed"]
            or d["go"] is not positive_gate(d["gate"])):
        raise ValueError(f"Invalid registered TUNE gate: {p}")
    if not d["go"]:
        raise PermissionError(f"The registered TUNE criterion stopped at stage {stage}")
    report_path=p.with_name("report.json")
    source_paths={item["path"] for item in d["sources"]}
    if not {str(report_path),*(str(partition("TUNE",s)/"score-v2/online-release.json") for s in required)}<=source_paths:
        raise ValueError("A passing gate must bind every complete native v2 receipt and its analysis")
    report=read_json(report_path)
    if (report["scenes"],report["recordings"],report["seeds"])!=(17475,32,list(required)):
        raise ValueError("Unexpected TUNE gate report denominator")
    paires=report["reports"]["v2"]["pooled_matched_seed_mean"]["paired"]
    if any(d["gate"][key]!=paires[key] for key in ("joint_rank_minus_head_rank","joint_rank_minus_joint_single")):
        raise ValueError("Passing gate contrasts do not match the signed TUNE analysis")
    for key, artifact in d["training_profiles"].items():
        arm, seed = key.rsplit("-s", 1)
        if Path(artifact["path"]) != run_name(arm, int(seed)) / "profile.json":
            raise ValueError("Selected representatives do not match the registered starts")
        file_sha(artifact)
    for item in d["sources"]:
        f = Path(item["path"])
        if not f.is_relative_to(TASK) or any(n in f.name for n in ("TEST-", "NAVHARD-")):
            raise ValueError("Wrong evidence on the experimental branch")
        file_sha(item)
    return d, ref(p)


def admission(split, seed):
    """Check the stage gates before touching any of the requested input split."""
    contract()
    if split != "TUNE":
        return gate_record(3)[1]
    return gate_record(1)[1] if seed != 1 else None


def roster_checks(split, rows, *, smoke=False):
    expected = 4 if smoke else COUNTS[split]
    tokens = [row["token"] for row in rows]
    width = {n: sum(len(t) == n for t in tokens) for n in sorted(set(map(len, tokens)))}
    if (len(tokens) != expected or len(set(tokens)) != expected
            or any(not re.fullmatch(r"[a-z0-9]{16,17}", t) for t in tokens)):
        raise ValueError("The official original-image input roster is incomplete or malformed")
    if split == "TUNE" and not smoke:
        if set(width) != {16} or len({row["session"] for row in rows}) != 32:
            raise ValueError("Expected 17,475 complete TUNE tokens from 32 source recordings")
    if split == "NAVHARD" and not smoke and width != {16: 450, 17: 5462}:
        raise ValueError("NavHard preparation must preserve all 17-character keys")
    return width


def prepared_inputs(split):
    from score_navsim import BINDING, load_cohort

    root = TOP / "inputs" / split
    if root.exists():
        info = read_json(root / "complete.json")
        if info["split"] != split or info["rows"] != COUNTS[split]:
            raise ValueError("Changed common observation manifest")
        file_sha(info["official_binding"])
        for row in info["raw_split_files"]:
            file_sha(row)
        for block in info["chunks"]:
            signed(root / f"{block['name']}.json", block["sha256"])
        return root, info
    raw = observations(split)
    widths = roster_checks(split, raw)
    world = load_cohort(BINDING.read_bytes(), split)
    if set(world) != {row["token"] for row in raw}:
        raise ValueError("The native camera roster and exact official replay universe differ")
    if split == "TUNE" and any(world[row["token"]]["log_name"] != row["log_name"] for row in raw):
        raise ValueError("Original camera log attribution differs from the scoring binding")
    root.parent.mkdir(parents=True, exist_ok=True)
    temp = root.with_name(f".{root.name}-{uuid4().hex}")
    temp.mkdir()
    try:
        blocks = []
        for pos in range(0, len(raw), 128):
            name = f"chunk{len(blocks):05d}"
            subset = raw[pos:pos + 128]
            f = temp / (name + ".json")
            json_write(f, subset)
            blocks.append({"name": name,"rows":len(subset),"sha256":ref(f)["sha256"]})
        result = {"status": "SEALED_CAUSAL_ORIGINAL_OBSERVATIONS", "split":split,"rows":len(raw),
                  "chunks":blocks,"key_width_counts":widths,"raw_split_files":[ref(p) for p in references(split)],
                  "official_binding":ref(BINDING)}
        json_write(temp / "complete.json", result)
        temp.rename(root)
        return root, result
    finally:
        if temp.exists():
            import shutil
            shutil.rmtree(temp)


def bind_family(seed):
    import torch
    from lora_vlm import public_binding
    from lora_vlm_eval_model import bind_run, verify_pair
    from online_levels_train import ACTORS, OnlineData, recipe

    base = public_binding()
    data = ref(DECK / "complete.json")
    manifest = read_json(DECK / "complete.json")
    if (manifest["status"], manifest["engineering"], manifest["rows"], manifest["contract_sha256"],
            manifest["opened_score_splits"], manifest["v1_full_sha_verified"]) != (
            "COMPLETE_TRAIN_ONLY_ONLINE_MENUS",False,85813,CONTRACT_SHA,["TRAIN"],True):
        raise ValueError("Expected the full genuine 85,813-scene TRAIN menu")
    cat = Path(manifest["catalog"]["root"])
    if cat != TASK / "runtime/lora_vlm_catalog_train":
        raise ValueError("Unexpected training raw input catalog")
    catalog = signed(cat / "complete.json", manifest["catalog"]["receipt_sha256"])
    c = read_json(cat / "complete.json")
    if (c["engineering"],c["catalog_scenes"],c["full_train_sessions"]) != (False,85813,130):
        raise ValueError("Training catalog coverage does not match the contract")
    catalog_files = {filename:signed(cat / filename,c["catalog_hashes"][filename])
                     for filename in ("index.npz","observations.jsonl")}
    deck_files = {filename:signed(DECK / filename,value) for filename,value in manifest["files"].items()}
    # Reconstruct the ordered token, menu ID, native q, expert and teacher-slot hash.
    _, expected_exposure = OnlineData(DECK,"full",verify=False).exposure(recipe("joint-rank"))
    init = signed(TASK / f"runs/raw-mechanism-v1/reversal-s{seed}/weights.pt", ACTORS[seed])
    arms = {}
    profiles = {}
    audit = {}
    for arm in ARMS:
        root = run_name(arm,seed)
        bound = bind_run(root,base)
        path = root/"profile.json"
        p = read_json(path)
        tag = arm.rsplit("-",1)[-1]
        if (p["format"],p["stage"],p["arm"],p["seed"],p["gpus"],p["mode"],p["contract"]) != (
             "candidate4-online-levels-v1","full",arm,seed,16,tag+"_levels" if tag=="rank" else "single_level",contract()):
            raise ValueError(f"Incorrect registered train identity: {root}")
        if (p["recipe"],p["initial_actor"],p["data"],p["updates_per_epoch"],p["train_images_per_epoch"],
                p["tail_images"],p["public_vlm"]) != (recipe(arm),init,data,2682,85813,21,base):
            raise ValueError(f"Training changed budget, objective, labels, model or initialization: {root}")
        if seed==1 and p["seed_expansion"] is not None:
            raise ValueError("The original start must precede the condition gate")
        if seed!=1:
            if p["seed_expansion"] != gate_record(1)[1]:
                raise ValueError("Additional training start lacks its immutable seed-1 gate binding")
        for item in p["source"]:
            file_sha(item)
        epoch = read_json(root/"epoch-0001/receipt.json")
        terminal=read_json(root/"complete.json")
        initial_adapters=epoch["initial_adapters"]
        final_adapters=epoch["final_adapters"]
        provenance=torch.load(bound["weights"]["path"],map_location="cpu",weights_only=True)["provenance"]
        if ((epoch["status"],epoch["last_minibatch_images"],epoch["tail_images"],epoch["dummy_photo_forwards"])!=
                ("complete",21,21,5)
                or terminal["initial_adapters"]!=initial_adapters or terminal["final_adapters"]!=final_adapters
                or terminal["exposure_sha256"]!=expected_exposure
                or not initial_adapters["a"]["nonzero"] or initial_adapters["b"]["nonzero"]
                or (final_adapters==initial_adapters)!=(not bound["updated"])
                or (provenance["arm"],provenance["seed"],provenance["stage"],provenance["training_data"],
                    provenance["updates"],provenance["exposure_sha256"])!=(arm,seed,"full",data,2682,expected_exposure)):
            raise ValueError(f"Terminal DDP batch, treatment or checkpoint identity mismatch: {root}")
        evidence={k:v for k,v in epoch.items()
                  if k in {"training_images","updates","tail_images","ddp_world","exposure_sha256",
                           "profile_sha256","replica_parameters_equal","dummy_photo_forwards","initial_adapters","final_adapters"}}
        if (len(bound["epochs"])!=1 or epoch["exposure_sha256"] != expected_exposure
                or bound["updated"]!=(arm.startswith("joint-"))):
            raise ValueError(f"Training adapter or exposure disagrees for {root}")
        arms[arm]=bound
        profiles[arm]=p
        audit[arm]=evidence
    for loss in ("rank","single"):
        verify_pair({arm:arms[arm] for arm in ARMS if arm.endswith("-"+loss)})
    if len({audit[arm]["exposure_sha256"] for arm in ARMS})!=1:
        raise ValueError("The four registered arms used different actual exposure ledgers")
    if any(audit[arm]["initial_adapters"]!=audit["joint-rank"]["initial_adapters"] for arm in ARMS):
        raise ValueError("The four freeze arms did not start from the same actual A and zero B adapters")
    def outside_treatment(p):
        skip={"arm","mode","recipe"}
        training = {k:v for k,v in p.items() if k not in skip}
        training["recipe"] = {k:v for k,v in p["recipe"].items() if k not in {"lora_lr","objective"}}
        training["nonfactorial_objective"] = {k:v for k,v in p["recipe"]["objective"].items() if k not in {"mode","pref_weight"}}
        return training
    if any(outside_treatment(profiles[arm])!=outside_treatment(profiles["joint-rank"]) for arm in ARMS):
        raise ValueError("Unregistered cross-factorial training differences")
    return base, arms, {"common_exposure_sha256":expected_exposure,"recomputed_exposure_hash":True,
        "same_loss_verified_pairs":[["joint-rank","head-rank"],["joint-single","head-single"]],
        "train_menu_receipt":data,"train_menu_files":deck_files,"raw_catalog_receipt":catalog,
        "raw_catalog_files":catalog_files,"initial_actor":init,"epochs":audit}


def prepare(split, seed):
    from lora_vlm_eval import FORMAT, load_profile, sources
    from lora_vlm_train import environment

    dest=partition(split,seed)
    permit=admission(split,seed)
    if dest.exists():
        frozen,_=load_profile(dest)
        if frozen["admission"]!=permit or frozen["contract"]!=contract() or frozen["online_levels_evaluator"]!=ref(ENTRY):
            raise ValueError("Frozen evaluation profile changed")
        return dest
    base,arms,audit=bind_family(seed)
    if split != "TUNE":
        decision,_=gate_record(3)
        if {a:arms[a]["train_profile"] for a in ARMS} != {
                a:decision["training_profiles"][f"{a}-s1"] for a in ARMS}:
            raise ValueError("Official evaluation is fixed to the four original seed-1 weights")
    inputs, info=prepared_inputs(split)
    temp=dest.with_name(f".{dest.name}-{uuid4().hex}")
    temp.mkdir()
    try:
        (temp/"inputs").symlink_to(inputs, target_is_directory=True)
        profile={"format":FORMAT,"split":split,"engineering":False,"rows":info["rows"],"arms":arms,
                 "raw_split_files":info["raw_split_files"],"chunks":info["chunks"],"gpus":CARD_COUNT,"processes_per_device":1,
                 "public_vlm":base,"sources":sources(),"environment":environment(),"inputs_receipt":ref(inputs/"complete.json"),
                 "observation":"Current original CAM_F0 and four causal ego states, 2800 right-padded tokens and raw 64x1536 BF16",
                 "output":"One eight-pose rear-axle [x,y,yaw] trajectory per actual token; full native Online evaluator per arm",
                 "seed":seed,"contract":contract(),"admission":permit,"train_input_match":audit,"online_levels_evaluator":ref(ENTRY)}
        json_write(temp/"profile.json",profile)
        temp.rename(dest)
    finally:
        if temp.exists():
            import shutil
            shutil.rmtree(temp)
    print(f"Prepared {dest} with {info['rows']} causal observations, four fully signed arms",flush=True)
    return dest


class OneObservation:
    """Run the unchanged preprocessor once per case and audit the consumed tensors in each arm."""

    def __init__(self, models, digest_update):
        self.original = {arm: model.original_prepare for arm,model in models.items()}
        self.digest_update = digest_update
        self.case = None
        self.prepared = None
        self.audit_token = None
        for model in models.values():
            model.original_prepare = self.get

    def get(self, case):
        if case is not self.case:
            raise ValueError("Shared input is scoped to exactly one observed scene")
        inputs, aux = self.prepared
        # The unchanged transfer code assembles each arm's private device tensors.
        return dict(inputs), aux

    def __call__(self, case):
        self.case=case
        reference=next(iter(self.original.values()))
        self.prepared=reference(case)
        if self.audit_token is None:
            def hashed(values):
                h=hashlib.sha256()
                self.digest_update(h, case["token"], *values)
                return h.hexdigest()
            expected=hashed(self.prepared)
            if any(hashed(f(case))!=expected for f in self.original.values()):
                raise ValueError("Resident standalone model preprocessors disagree on the rank's first real case")
            self.audit_token=case["token"]


def verified_profile(split, seed):
    from lora_vlm_eval import load_profile

    permit=admission(split,seed)
    root=partition(split,seed)
    profile,identity=load_profile(root)
    if (profile["admission"]!=permit or profile["online_levels_evaluator"]!=ref(ENTRY)
            or profile["contract"]!=contract() or profile["seed"]!=seed
            or profile["split"]!=split or profile["engineering"] or tuple(profile["arms"])!=ARMS):
        raise ValueError("This profile is outside the frozen online levels family")
    file_sha(profile["inputs_receipt"])
    return root,profile,identity


def worker(split,seed,rank,identity_sha):
    import torch
    from features_online import RawCases
    from lora_vlm_eval import FORMAT, destination, finished, source_rows
    from lora_vlm_eval_model import Online, update_digest

    root,p,r=verified_profile(split,seed)
    if r["sha256"]!=identity_sha or not 0<=rank<CARD_COUNT or torch.cuda.device_count()!=1:
        raise ValueError("Shared evaluation worker has wrong frozen profile or device")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dirs=lambda arm,c: destination(root,arm,c)
    todo=[]
    for chunk in p["chunks"][rank::CARD_COUNT]:
        missing=[arm for arm in ARMS if finished(dirs(arm,chunk),chunk,p["arms"][arm],r) is None]
        if missing:
            todo.append((chunk,missing))
    if not todo:
        return
    rank_cache=root/"runtime"/f"shared-rank-{rank:02d}"
    rank_cache.mkdir(parents=True,exist_ok=True)
    started=monotonic()
    roster=[arm for arm in ARMS if any(arm in missing for _,missing in todo)]
    models={arm:Online(p["arms"][arm],p["public_vlm"],"cuda:0",rank_cache/arm) for arm in roster}
    torch.cuda.synchronize()
    load=monotonic()-started
    borrow=OneObservation(models,update_digest)
    raw=RawCases(max_logs=2)
    for chunk,missing in todo:
        started=monotonic()
        block=source_rows(root,chunk)
        plans={arm:{} for arm in missing}
        observations_hashes={arm:{} for arm in missing}
        first=None
        for row in block:
            case, future=raw.one(row,supervised=False)
            token=row["token"]
            if future is not None or case["token"]!=token:
                raise ValueError("The model accepts only original observed input")
            borrow(case)
            for arm in missing:
                pose,digest,_=models[arm].one(case)
                plans[arm][token]=pose.tolist()
                observations_hashes[arm][token]=digest
            if len({observations_hashes[arm][token] for arm in missing})!=1:
                raise ValueError("Actual pixel/prompt/RoPE/causal aux consumption differs across arms")
            if first is None:
                first=monotonic()-started
        for arm in missing:
            out=dirs(arm,chunk)
            out.parent.mkdir(parents=True,exist_ok=True)
            tmp=out.with_name(f".{out.name}-{uuid4().hex}")
            tmp.mkdir()
            try:
                json_write(tmp/"plans.json",plans[arm])
                json_write(tmp/"observations.json",observations_hashes[arm])
                json_write(tmp/"receipt.json",{"format":FORMAT,"profile_sha256":identity_sha,"arm":arm,
                    "weights":p["arms"][arm]["weights"],"input":chunk,"rank":rank,"world":CARD_COUNT,
                    "model_load_seconds":load,"device":torch.cuda.get_device_name(0),
                    "device_visible":os.environ.get("CUDA_VISIBLE_DEVICES"),"compute_seconds":monotonic()-started,
                    "first_scene_seconds":first,"peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,
                    "shared_raw_preprocessing":True,"standalone_processor_parity_token":borrow.audit_token,
                    "resident_process_models":roster,"files":{name:ref(tmp/name)["sha256"] for name in ("plans.json","observations.json")}})
                tmp.rename(out)
            finally:
                if tmp.exists():
                    import shutil
                    shutil.rmtree(tmp)
        print(f"rank {rank} {chunk['name']} matched {len(block)} original inputs for {missing}",flush=True)


def match(split,seed):
    from lora_vlm_eval import collect, compare

    root,p,r=verified_profile(split,seed)
    for arm in ARMS:
        collect(root,arm,p,r)
    # The native collector replays the ordered per-token binary digest and verifies each chunk.
    compare(SimpleNamespace(root=root,arm=list(ARMS)))
    receipt=read_json(root/"comparison.json")
    if set(receipt["arms"])!=set(ARMS) or len({x["original_input_sha256"] for x in receipt["arms"].values()})!=1:
        raise ValueError("Exact original observations are required for the complete four-arm comparison")
    return receipt


def environment_for_worker():
    return dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")


def launch(split,seed,arm):
    import torch
    from lora_vlm_eval import validate_launch

    root=prepare(split,seed)
    root,p,r=verified_profile(split,seed)
    if arm is not None:
        subprocess.run([sys.executable,"-u","-B",str(OBS),"launch","--root",str(root),"--arm",arm],
                       env=environment_for_worker(),cwd=TASK,check=True)
        return
    validate_launch(p)
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if (len(devices)!=CARD_COUNT or len(set(devices))!=CARD_COUNT or "" in devices
            or torch.cuda.device_count()!=CARD_COUNT
            or any(torch.cuda.get_device_name(i)!="PPU-ZW810E" for i in range(CARD_COUNT))):
        raise ValueError("Full inference requires the actually allocated 16 PPU-ZW810E devices")
    for obj in p["arms"].values():
        for key in ("weights","run_complete","train_profile"):
            file_sha(obj[key])
        for row in obj["epochs"]:
            file_sha(row["receipt"])
    logs=root/"runtime"/f"shared-launch-{uuid4().hex[:10]}"
    logs.mkdir(parents=True,exist_ok=False)
    with ExitStack() as locks:
        for arm in ARMS:
            arm_dir=root/arm
            arm_dir.mkdir(exist_ok=True)
            guard=locks.enter_context((arm_dir/".launch.lock").open("a"))
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        processes=[]
        start=monotonic()
        pending=[root/arm/"chunks"/chunk["name"]/"receipt.json" for arm in ARMS for chunk in p["chunks"]]
        total=len(pending)
        prev=-1
        update=None
        if os.getenv("COMPUTE_POOL_RUN_DIR"):
            sys.path.insert(0,str(TASK.parents[1]/"compute-pool"))
            from poollib.monitor import progress as update
        try:
            for i,d in enumerate(devices):
                cmd=[sys.executable,"-u","-B",str(ENTRY),"worker","--split",split,"--seed",str(seed),
                     "--rank",str(i),"--profile-sha256",r["sha256"]]
                with (logs/f"rank-{i:02d}.log").open("x") as out:
                    processes.append(subprocess.Popen(cmd,env=dict(environment_for_worker(),CUDA_VISIBLE_DEVICES=d),
                                                       stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT))
            while True:
                errors=[(i,t.poll()) for i,t in enumerate(processes) if t.poll() not in (None,0)]
                if errors:
                    raise RuntimeError(f"Per-device inference failed {errors}, see {logs}")
                pending=[f for f in pending if not f.is_file()]
                completed=total-len(pending)
                if completed!=prev:
                    print(f"{split} seed {seed} four-arm chunks {completed}/{total}",flush=True)
                    prev=completed
                if update is not None:
                    update(completed,total,f"online_levels_{split}_s{seed}")
                if all(t.poll()==0 for t in processes):
                    break
                sleep(8)
            match(split,seed)
            json_write(logs/"complete.json",{"status":"FOUR_ARMS_MATCHED","wall_seconds":monotonic()-start,
                                             "profile":r,"comparison":ref(root/"comparison.json")})
        finally:
            for t in processes:
                if t.poll() is None:
                    t.terminate()
            for t in processes:
                try:
                    t.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    t.kill()
                    t.wait()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="command",required=True)
    for name in ("prepare","launch","match","worker"):
        p=sub.add_parser(name)
        p.add_argument("--split",choices=tuple(COUNTS),default="TUNE")
        p.add_argument("--seed",type=int,choices=(1,2,3),default=1)
        if name=="launch":
            p.add_argument("--arm",choices=ARMS,help="Use the original per-arm resident launcher")
        if name=="worker":
            p.add_argument("--rank",type=int,required=True)
            p.add_argument("--profile-sha256",required=True)
    a=ap.parse_args()
    if a.command=="worker":
        return worker(a.split,a.seed,a.rank,a.profile_sha256)
    if a.command=="launch":
        return launch(a.split,a.seed,a.arm)
    return {"prepare":prepare,"match":match}[a.command](a.split,a.seed)


if __name__=="__main__":
    main()
