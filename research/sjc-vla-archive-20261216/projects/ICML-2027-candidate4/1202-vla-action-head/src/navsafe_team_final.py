"""Freeze, dynamically evaluate, resume and summarize the registered PPU S0 trios."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
from time import monotonic
from uuid import uuid4

import numpy as np

import navsafe_team_matrix as matrix
from navsafe_team_run_scene import atomic, sha
from node import JOBS, identity

TASK = matrix.TASK
ROOT = matrix.ROOT
ENGINE = ROOT/"engine"
DATA = Path("/mnt/data_and_weight/Public_Space/NavSafe/full_test")
NAV = ENGINE/"NavSafe-infty/navsafe"
RECIPES = NAV/"benchmark/recipes/benchmark"
RUN = TASK/"src/navsafe_team_run.sh"
CONTRACT = TASK/"research/navsafe-team-ppu.md"
GATE = ("0027991369e05ab2","0057ce5b81c35a81")
ARMS = matrix.ARMS
PASS, EVENT = "PASS_SCORED_EXPERIMENTAL_PPU","UNSCORABLE_EVENT_NOT_MET"
FINISHED = {PASS,EVENT}
DEVICE = "PPU-ZW810E"
EXPERIMENT = "candidate4-navsafe-s0-senior-ppu-trios-v1"
ATTEMPTS = 2
DRAW_SEED = 270911
DRAWS = 10000
OPTIONS = {"--render-backend":"ppu_experimental","--model-type":"candidate4_team_policy",
           "--traffic-mode":"semi_reactive","--controller":"lqr","--execution-mode":"controller",
           "--ego-replay-frames":"8","--replan-rate":"5","--sim-dt":"0.1","--eval-seed":"0",
           "--eval-frames":"1200","--route-time-limit-s":"120","--terminate-on-collision":None,
           "--camera-resolution-scale":"1.0","--recipe-dir":str(RECIPES),"--log-level":"INFO"}
RUN_SOURCES = ("navsafe_team_final.py","navsafe_team_run.sh","navsafe_team_env.sh","navsafe_team_python.sh",
               "navsafe_team_run_scene.py","navsafe_team_matrix.py","navsafe_team_eval.py",
               "navsafe_candidate_python.sh","navsafe_team_policy_server.py","navsafe_candidate_policy.py",
               "navsafe_candidate_trace.py","navsafe_worker.py","navsafe_adapter.py","raw_vlm.py",
               "continuous_policy.py","continuous.py","direct_actor.py","action_head.py","features_online.py","node.py")
ENGINE_ROOT_FILES = ("classify_event_outcome.py","observation_bridge.py","nurec_appearance.py",
                     "ppu_actor_gait.py","ppu_ppisp_legacy.py","ppu_recipe_adapter.py","ppu_sky_sampler.py",
                     "runtime_code/hg_runtime_native_v2.py",".candidate4-source-ready")
INFRA_TEXT = re.compile(r"CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED|failed to initialize CUDA|"
                        r"out of disk space|No space left on device|Stale file handle|Remote I/O error|"
                        r"Connection reset by peer|Input/output error|Resource temporarily unavailable",re.I)
RECOG = Path("/mnt/workspace/ReCogDrive")
OFFICIAL_IL = RECOG/"1106-il_v2_k32_cross_benchmark_evaluation/transfer_final_10275c316f/resources/MODEL_FINAL.json"
IL_BACKBONE_CONFIG = RECOG/"1016-rl_representation_analysis/configs/repair_final_baseline.json"
IL_MODULES = RECOG/"1016-rl_representation_analysis/code/upstream/model"
VLM = Path("/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/ReCogDrive-VLM-2B")
VLM_SHA = "79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c"


def read(path):
    return matrix.load(Path(path))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def formal(path):
    dest = Path(path).resolve()
    if dest.parent!=ROOT/"runs" or not dest.name.startswith("formal-s0-"):
        raise ValueError("Use a specific candidate4 formal-s0-* runs directory")
    return dest


def weights(path,expected=None):
    path = Path(path).resolve()
    digest = sha(path)
    if expected is not None and digest!=expected:
        raise ValueError(f"Model fingerprint changed: {path}")
    st = path.stat()
    return {"path":str(path),"sha256":digest,"bytes":st.st_size,"mtime_ns":st.st_mtime_ns}


def frozen_models():
    catalog = TASK/"weights/frozen-primary-v1/models.json"
    selection_path = catalog.with_name("selection.json")
    selection = read(selection_path)
    if (selection["primary_name"],selection["control_name"],selection["models_sha256"])!=(
            "primary-s2","matched-control-s2",sha(catalog)):
        raise ValueError("Project primary and matched-control checkpoint selection changed")
    rows = {r["name"]:r for r in read(catalog)}
    result = {}
    for role in ("primary","control"):
        name = selection[role+"_name"]
        row = rows[name]
        result[role] = {"name":name,"weights":weights(row["checkpoint"],row["sha256"])}
    base, = [entry for entry in read(OFFICIAL_IL)["policies"] if entry["policy"]=="IL_REPAIR"]
    config = Path(base["config"]["path"])
    if base["config"].get("sha256") not in (None,sha(config)):
        raise ValueError("Historical normal IL config changed")
    cfg = read(config)
    if cfg["base_family"]!="IL_V2":
        raise ValueError("Expected actual historical IL_V2 native policy")
    head_config = Path(cfg["native_head_source"])
    head = read(head_config)["weights"]
    official_vlm = Path(read(IL_BACKBONE_CONFIG)["vlm"]).resolve()
    result["il-base"] = {"name":"historical-public-native-IL_V2-Base_only","one_diffusion_command":True,
        "head":weights(head["path"],head["sha256"]),"vlm":weights(official_vlm/"model.safetensors",
            VLM_SHA if official_vlm==VLM.resolve() else None),
        "references":{str(p):sha(p) for p in (OFFICIAL_IL,config,head_config,IL_BACKBONE_CONFIG)}}
    shared = result["il-base"]["vlm"] if official_vlm==VLM.resolve() else weights(VLM/"model.safetensors",VLM_SHA)
    return {"arms":result,"raw_candidate_vlm":shared,"selection_sha256":sha(selection_path),"models_sha256":sha(catalog)}


def sources():
    paths = [TASK/"src"/name for name in RUN_SOURCES]
    paths += [ENGINE/name for name in ENGINE_ROOT_FILES]
    # Only source and configuration files in the active simulator copy. No episode
    # artifacts or auxiliary model weights participate in this binding.
    paths += [p for p in NAV.rglob("*.py") if "__pycache__" not in p.parts]
    paths += sorted(RECIPES.glob("*.yaml"))
    paths += [p for p in VLM.iterdir() if p.suffix in (".py",".json",".txt")
              and p.name not in ("all_results.json","train_results.json","trainer_state.json")]
    paths += [IL_MODULES/"recogdrive_backbone.py",IL_MODULES/"recogdrive_diffusion_planner.py"]
    paths += [TASK/"src/navsafe_team_manifest.py",ROOT/"env/.candidate4-complete"]
    return {str(path):sha(path) for path in sorted(set(paths))}


def scene_inventory():
    import yaml
    catalog = ROOT/"catalog280.json"
    provenance = ROOT/"source-provenance.json"
    ticket = read(provenance)
    raw = read(catalog)
    if ((ticket["catalog_sha256"],raw["count"],raw["seed"],raw["sim_dt"],raw["replan_rate_frames"],
         raw["time_limit_s"],raw["initial_ego_replay_frames"],raw["traffic"],raw["controller"])!=(
            sha(catalog),280,0,.1,5,120,8,"semi_reactive","lqr") or Path(raw["data_root"])!=DATA):
        raise ValueError("Team exact scene catalog or protocol changed")
    recipes = defaultdict(list)
    for path in RECIPES.glob("*.yaml"):
        recipes[path.stem.rsplit(".",1)[-1]].append(path)
    rows = []
    for item in raw["scenes"]:
        token = item["token"]
        folder = DATA/token
        path = folder/"manifest.json"
        published = read(path)
        meta = published["scenario_meta"]
        event, = meta["taxonomy_leaves"]
        name, = meta["taxonomy_leaf_names"]
        recipe_candidates = sorted(recipes[token])
        if len(recipe_candidates)>1:
            raise ValueError("Ambiguous active PPU scene recipe")
        recipe = recipe_candidates[0] if recipe_candidates else None
        edited = bool(recipe and yaml.safe_load(recipe.read_text()).get("actors"))
        if ((published["token"],sha(path),edited)!=(token,item["manifest_sha256"],item["edited"])
                or (folder/(token+".usdz")).stat().st_size!=item["usdz_bytes"]):
            raise ValueError(f"Changed authoritative scene or editing declaration: {token}")
        rows.append({**item,"log":published["log"],"source_recording":published["log"].rsplit("_",2)[0],
                     "event_type":event,"event_name":name,"usdz_declared_sha256":published["usdz_sha256"],
                     "recipe_index_path":str(recipe) if recipe else None,
                     "recipe_index_sha256":sha(recipe) if recipe else None,
                     "recipe":str(recipe) if edited else None,
                     "recipe_sha256":sha(recipe) if edited else None})
    if len({r["token"] for r in rows})!=280 or Counter(r["edited"] for r in rows)!={False:218,True:62}:
        raise ValueError("Frozen scope is exactly 280 original/edited team scenes")
    return rows,{"catalog_sha256":sha(catalog),"team_provenance_sha256":sha(provenance),
                 "original_navsafe_commit":ticket["navsafe_upstream_commit"],
                 "nurec_source_commit":ticket["team_nurec_source_dir_commit"]}


def plan_shards(rows):
    """Fill equal-size shards by independently interleaving both editing strata."""
    lanes = [[] for _ in range(8)]
    index = 0
    for flag in (False,True):
        for row in sorted((r for r in rows if r["edited"]==flag),key=lambda r:(r["event_type"],r["token"])):
            lanes[index%8].append(row["token"])
            index += 1
    if [len(lane) for lane in lanes]!=[35]*8:
        raise ValueError("Expected eight 35-scene complete shards")
    return lanes


def gate_tokens(rows):
    tokens = []
    for edited,anchor in zip((False,True),GATE,strict=True):
        subset = [r["token"] for r in rows if r["edited"]==edited]
        if anchor not in subset:
            raise ValueError("A registered engineering anchor changed editing membership")
        others = sorted((t for t in subset if t!=anchor),
                        key=lambda t:hashlib.sha256(("candidate4-s0-gate-v1/"+t).encode()).digest())
        tokens.extend([anchor,*others[:7]])
    return tokens


def put(path,doc):
    if path.exists():
        raise FileExistsError(path)
    atomic(path,doc)


def freeze(args):
    root = formal(args.root)
    if root.exists():
        raise FileExistsError(root)
    callback_gate = Path(args.callback_evidence).resolve()
    if not callback_gate.is_relative_to(ROOT/"runs"):
        raise ValueError("Use a current candidate4 real DSW callback attempt")
    old = read(callback_gate/"attempt_status.json")
    if old["state"]!=PASS or old["policy"]!="callback" or old["token"]!=GATE[0]:
        raise ValueError("The current callback needs a real finished engineering replay")
    rows,upstream = scene_inventory()
    profiles = sources()
    if "trajectory_ego_f32" not in (TASK/"src/navsafe_candidate_trace.py").read_text():
        raise ValueError("Formal closure must preserve complete 8×3 trajectory values")
    base = ROOT/"runs/dsw-il-base-002799-v3"
    gate_row, = [r for r in rows if r["token"]==GATE[0]]
    reference = verified_episode(base,gate_row,"il-base",strict_plans=False)["pre_control_input"]
    current = verified_episode(callback_gate,gate_row,"primary",strict_plans=False)["pre_control_input"]
    if reference!=current:
        raise ValueError("Current technical first controlled input does not match native S0")
    model_identity = frozen_models()
    render_assets = [ENGINE/"models/sky_inpainting/big-lama.pt",
                     ENGINE/"models/harmonizer/harmonizer_nontemporal.pt"]
    render_weights = [weights(path) for path in render_assets]
    rows2,upstream2 = scene_inventory()
    if sources()!=profiles or (rows2,upstream2)!=(rows,upstream):
        raise ValueError("A source changed during the machine freeze")
    root.mkdir()
    put(root/"freeze.json",{"status":"FROZEN_S0_PPU_PROTOCOL","experiment":EXPERIMENT,
        "contract_sha256":sha(CONTRACT),"catalog":upstream,"sources":profiles,"models":model_identity,
        "renderer_checkpoints":render_weights,"devices":{"authorized_node_ids":sorted(JOBS),
            "physical_ppu_per_shard":16,"model":DEVICE,"per_ppu_concurrent_episodes":1},
        "episodes":rows,"shards":plan_shards(rows),"arms":list(ARMS),"preflight_scene_tokens":gate_tokens(rows),
        "argv_options":OPTIONS,"seed":0,"technical_attempts":ATTEMPTS,
        "criterion":{"primary_mean_strictly_above":50.,"paired_gain_at_least":3.,"each_baseline":True},
        "technical_DSW":{"old_IL_comparison_sha256":sha(ROOT/"dsw-il-base-comparison.json"),
                         "current_callback_status_sha256":sha(callback_gate/"attempt_status.json"),
                         "pre_control_input_exact":True,"formal_reused":False},
        "frozen_utc":stamp()})
    print(sha(root/"freeze.json"),flush=True)


def verify_freeze(root,check_files=False):
    path = root/"freeze.json"
    data = read(path)
    if (data["status"],data["experiment"],data["arms"],data["seed"],data["argv_options"],
            data["criterion"])!=("FROZEN_S0_PPU_PROTOCOL",EXPERIMENT,list(ARMS),0,OPTIONS,
                 {"primary_mean_strictly_above":50.,"paired_gain_at_least":3.,"each_baseline":True}) or (
            data["contract_sha256"]!=sha(CONTRACT) or data["shards"]!=plan_shards(data["episodes"])
            or data["preflight_scene_tokens"]!=gate_tokens(data["episodes"])):
        raise ValueError("Wrong formal freeze identity")
    if check_files:
        if sources()!=data["sources"]:
            raise ValueError("Frozen PPU source, environment or recipe changed")
        policy = data["models"]
        files = [policy["raw_candidate_vlm"],policy["arms"]["il-base"]["head"],policy["arms"]["il-base"]["vlm"],
                 *(policy["arms"][a]["weights"] for a in ("primary","control")), *data["renderer_checkpoints"]]
        for r in files:
            stat = Path(r["path"]).stat()
            if (stat.st_size,stat.st_mtime_ns)!=(r["bytes"],r["mtime_ns"]):
                raise ValueError("Checkpoint changed since recorded SHA")
        rows,proof = scene_inventory()
        if (rows,proof)!=(data["episodes"],data["catalog"]):
            raise ValueError("Test data or native event profile changed")
    return data,sha(path)


@contextmanager
def claim(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield f


def verify_options(status,path,row,arm):
    argv = status["argv"]
    if argv[1:4]!=["-u","-B",str(TASK/"src/navsafe_team_eval.py")]:
        raise ValueError("Unknown native simulator entry")
    flags = iter(argv[4:])
    options = {}
    for k in flags:
        if k in options:
            raise ValueError("Repeated simulator parameter")
        options[k] = None if k=="--terminate-on-collision" else next(flags)
    expected = {**OPTIONS,"--py123d-data-root":str(DATA/row["token"]/"arrow"),"--output-dir":str(path),
                "--checkpoint":"il-base" if arm=="il-base" else "callback"}
    if options!=expected:
        raise ValueError("Formal simulator options changed")


def verified_episode(path,row,arm,*,strict_plans=True):
    status_path = path/"attempt_status.json"
    status = read(status_path)
    if (status["state"] not in FINISHED or status["exit_code"]!=0 or status["seed"]!=0
            or status["token"]!=row["token"] or status["edited"]!=row["edited"]
            or status["renderer"]!="experimental_PPU_not_NRE" or status["scene_manifest_sha256"]!=row["manifest_sha256"]
            or status["recipe"]!=row["recipe"] or status["recipe_sha256"]!=row["recipe_sha256"]
            or status["termination"] in ("infra_failure","trace_exhausted")):
        raise ValueError("Episode is not a valid observed policy outcome")
    verify_options(status,path,row,arm)
    trace_path = path/"policy_inputs.jsonl"
    plan_path = path/"plan_records.json"
    pre_control,count = matrix.trace(trace_path)
    traces = [json.loads(line) for line in trace_path.read_text().splitlines()]
    if {t["seed"] for t in traces}!={0} or len({t["scenario"] for t in traces})!=1:
        raise ValueError("Trace does not retain exact S0 simulator scenario identity")
    plans = read(plan_path)
    observed_frames = [t["frame"] for t in traces]
    if (observed_frames!=sorted(set(observed_frames)) or
            plans["handoff_frame"]!=8 or pre_control[-1]["frame"]!=8 or not any(
            not p.get("is_warmup",False) for p in plans["predictions"])):
        raise ValueError("Incomplete observed policy control window")
    for t in traces:
        if not all(re.fullmatch("[a-f0-9]{64}",t[k]) for k in ("rgb_sha256","history_sha256","status_sha256","plan_sha256")):
            raise ValueError("Malformed observed policy input digest")
        value = t.get("trajectory_ego_f32")
        if value is None and not strict_plans:
            continue
        a = np.asarray(value,dtype="<f4")
        if a.shape!=(8,3) or not np.isfinite(a).all() or hashlib.sha256(a.tobytes()).hexdigest()!=t["plan_sha256"]:
            raise ValueError("Missing or altered actual eight-pose physical output")
    files = {p.name:sha(p) for p in (status_path,trace_path,plan_path)}
    score = status.get("score")
    if status["state"]==PASS:
        m = path/"navsafe_metrics.json"
        score_meta = read(m)
        if (score_meta["status"]!="scored" or score_meta["metrics"]["driving_score"]!=score
                or score_meta["scenario"]["token"]!=row["token"] or not math.isfinite(score) or not 0<=score<=100
                or sha(m)!=status["scoring_sha256"] or sha(plan_path)!=status["plans_sha256"]):
            raise ValueError("Native score differs from its original episode artifact")
        files[m.name] = status["scoring_sha256"]
    else:
        reason,metrics = path/"event_outcome.json",path/"metrics.json"
        if score is not None or not reason.is_file() or read(reason)["state"]!=EVENT or not metrics.is_file():
            raise ValueError("Do not assign a score to a non-triggered official event")
        files.update({p.name:sha(p) for p in (reason,metrics)})
    for name in ("inserted_actor_visibility.json","inserted_actor_trace.jsonl"):
        file = path/name
        if file.is_file():
            files[name] = sha(file)
    return {"state":status["state"],"score":score,"success":status.get("success"),
            "frames":status.get("frames"),"termination":status.get("termination"),"reason":status.get("reason"),
            "elapsed_s":status.get("elapsed_s"),"visibility_unverified":status.get("visibility_unverified",[]),
            "actors":status.get("actors",{}),"file_sha256":files,"trace_records":count,
            "pre_control_input":pre_control,"attempt":str(path)}


def infra_status(attempt,status,process=None,launcher=None):
    if (attempt/"navsafe_metrics.json").exists() or (attempt/"event_outcome.json").exists():
        return False
    if status is None and process is None:
        return True
    if status is not None and (status.get("state")=="RUNNING" or status.get("exit_code") in (124,-9,137,143)):
        return True
    if process is not None and process["returncode"] in (124,-9,137,143):
        return True
    return any(log is not None and log.is_file() and INFRA_TEXT.search(log.read_text(errors="replace")[-40000:])
               for log in (attempt/"run.log",launcher))


def recorded_operation(path,row,arm,frozen_sha):
    active = read(path.with_suffix(".launch.json"))
    if ((active["freeze_sha256"],active["token"],active["arm"])!=(frozen_sha,row["token"],arm)
            or active["node"] not in JOBS or not 0<=active["logical_slot"]<16 or not active["visible_device"]):
        raise ValueError("Existing attempt lacks same-source machine provenance")
    return active


def settle(root,row,arm,device,slot,node,frozen_sha,claim_fd,timeout_s):
    folder = root/"episodes"/row["token"]/arm
    folder.mkdir(parents=True,exist_ok=True)
    done = folder/"accepted.json"
    if done.exists():
        proof = read(done)
        stored = Path(proof["attempt"])
        if stored.parent!=folder:
            raise ValueError("Accepted attempt is outside its own arm")
        recorded_operation(stored,row,arm,frozen_sha)
        if verified_episode(stored,row,arm)!=proof:
            raise ValueError("Accepted episode artifact changed")
        return proof
    for ix in range(1,ATTEMPTS+1):
        attempt = folder/f"attempt-{ix:02d}"
        previous_lock = attempt.with_suffix(".launch.json")
        process = attempt.with_suffix(".process.json")
        launcher = folder/f"launcher-{ix:02d}.log"
        archived = folder/"infra_archive"/attempt.name
        if archived.exists():
            evidence = read(archived/"archive.json")
            if evidence["reason"]!="infrastructure_only" or evidence["freeze_sha256"]!=frozen_sha:
                raise ValueError("Infrastructure archive has a different source")
            continue
        if attempt.exists() or previous_lock.exists():
            recorded_operation(attempt,row,arm,frozen_sha)
        else:
            put(previous_lock,{"freeze_sha256":frozen_sha,"token":row["token"],"arm":arm,
                               "node":node,"visible_device":device,"logical_slot":slot,"started_utc":stamp()})
            env = lane_env(root,device,node,slot,arm)
            with launcher.open("x") as log:
                proc = subprocess.run(["bash",str(RUN),row["token"],str(attempt),"--policy",
                    "il-base" if arm=="il-base" else "callback","--timeout-s",str(timeout_s)],cwd=TASK,
                    env=env,pass_fds=(claim_fd,),stdout=log,stderr=subprocess.STDOUT,check=False)
            put(process,{"returncode":proc.returncode,"launcher_log_sha256":sha(launcher)})
        status_path = attempt/"attempt_status.json"
        status = read(status_path) if status_path.exists() else None
        if status is not None and status.get("state") in FINISHED:
            result = verified_episode(attempt,row,arm)
            put(done,result)
            return result
        if not infra_status(attempt,status,read(process) if process.is_file() else None,launcher):
            return {"state":"REJECTED","score":None,"reason":"unvalidated_or_completed_output_preserved",
                    "attempt":str(attempt)}
        # No valid native scored or event-denied record is ever run a second time.
        archived.parent.mkdir(exist_ok=True)
        attempt.mkdir(exist_ok=True)
        put(attempt/"archive.json",{"freeze_sha256":frozen_sha,"reason":"infrastructure_only","utc":stamp()})
        attempt.rename(archived)
    return {"state":"REJECTED","score":None,"reason":"infrastructure_budget_exhausted",
            "attempt":str(folder/"infra_archive")}


def lane_env(root,device,node,slot,arm=None):
    cache = ROOT/"cache"/root.name/node/f"lane-{slot:02d}"
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=device,NAVSAFE_WORKER_RUNTIME=str(cache),
               NAVSAFE_TEAM_FAST_PREFIX="1",C4_NAVSAFE_HOST_PYTHON=os.environ.get("C4_NAVSAFE_HOST_PYTHON",shutil.which("python3")))
    for key in ("NAVSAFE_TEAM_CALLBACK","NAVSAFE_TEAM_CALLBACK_PYTHON","NAVSAFE_TEAM_CALLBACK_LD_LIBRARY_PATH",
                "C4_NAVSAFE_ARM","C4_NAVSAFE_TRACE","NAVSAFE_TEAM_LANE_CACHE","NAVSAFE_TEAM_PYHOME"):
        env.pop(key,None)
    if arm in ("primary","control"):
        env.update(C4_NAVSAFE_ARM=arm,NAVSAFE_TEAM_CALLBACK=str(TASK/"src/navsafe_candidate_policy.py"))
    return env


def infrastructure_preflight(root,node,roster):
    folder=root/"node-proofs"/node
    folder.mkdir(exist_ok=True,parents=True)
    try_ct = folder/(f"preflight-{uuid4().hex}")
    try_ct.mkdir()
    def lane(item):
        i,d = item
        env = lane_env(root,d,node,i)
        result = subprocess.run(["bash",str(RUN),"--preflight"],cwd=TASK,env=env,capture_output=True,text=True)
        path = try_ct/f"gpu-{i:02d}.log"
        path.write_text(result.stdout+result.stderr)
        if result.returncode or DEVICE not in result.stdout or "PPU renderer import passed" not in result.stdout:
            raise RuntimeError(f"Physical PPU/renderer preflight failed: {path}")
        return {"slot":i,"physical_visible_id":d,"log_sha256":sha(path)}
    with ThreadPoolExecutor(max_workers=16) as pool:
        evidence = list(pool.map(lane,enumerate(roster)))
    put(try_ct/"complete.json",{"node":node,"physical_cards":evidence,"gpu_model":DEVICE,"utc":stamp()})
    return str(try_ct/"complete.json")


def trial_group(root,row,device,slot,node,frozen_sha,timeout):
    dest = root/"episodes"/row["token"]
    dest.mkdir(parents=True,exist_ok=True)
    with claim(dest/"scene.lock") as fd:
        result = {}
        for arm in ARMS:
            try:
                result[arm] = settle(root,row,arm,device,slot,node,frozen_sha,fd.fileno(),timeout)
            except (ValueError,RuntimeError,OSError,KeyError,StopIteration) as error:
                result[arm] = {"state":"REJECTED","score":None,"reason":str(error)}
        admitted = all(result[a]["state"] in FINISHED for a in ARMS)
        same = admitted and all(result[a]["pre_control_input"]==result[ARMS[0]]["pre_control_input"] for a in ARMS)
        previous = dest/"trio.json"
        proof = {"freeze_sha256":frozen_sha,"token":row["token"],"all_initial_inputs_exactly_matched":same,
                 "arms":result}
        if previous.exists() and read(previous)["all_initial_inputs_exactly_matched"]:
            if read(previous)!=proof:
                raise ValueError("An accepted matched trio changed after publication")
        else:
            atomic(previous,proof)
        print(f"{row['token']} {node} physical={device} {'paired' if same else 'held'}",flush=True)
        return proof


def run(args):
    root = formal(args.root)
    frozen,freeze_sha = verify_freeze(root,check_files=True)
    node = identity()
    roster = os.getenv("CUDA_VISIBLE_DEVICES","").split(",")
    if (node not in frozen["devices"]["authorized_node_ids"] or len(roster)!=16 or len(set(roster))!=16
            or any(not d for d in roster)):
        raise ValueError("Use a full explicit 16-PPU allocation on an authorized node")
    rows = {r["token"]:r for r in frozen["episodes"]}
    if args.command=="gate":
        tokens = frozen["preflight_scene_tokens"]
        stage = root/"gate"
    else:
        gate = read(root/"gate/complete.json")
        if (gate["freeze_sha256"]!=freeze_sha or gate["state"]!="ALL_TRIOS_ACCEPTED"
                or gate["tokens"]!=frozen["preflight_scene_tokens"]):
            raise ValueError("First pass the exact 16-scene true DLC gate")
        tokens = frozen["shards"][args.shard]
        stage = root/"shards"/f"{args.shard:02d}"
    stage.mkdir(parents=True,exist_ok=True)
    with claim(stage/"job.lock"):
        start = monotonic()
        proof = infrastructure_preflight(root,node,roster)
        queue = Queue()
        for token in tokens:
            queue.put(rows[token])
        def lane(slot):
            if args.command=="gate":
                row = rows[tokens[slot]]
                return [trial_group(root,row,roster[slot],slot,node,freeze_sha,args.timeout_s)]
            values = []
            while True:
                try:
                    row = queue.get_nowait()
                except Empty:
                    return values
                try:
                    values.append(trial_group(root,row,roster[slot],slot,node,freeze_sha,args.timeout_s))
                except BlockingIOError:
                    # A surviving child still holds this claim. This shard stays incomplete.
                    values.append({"token":row["token"],"all_initial_inputs_exactly_matched":False,
                                   "arms":{},"freeze_sha256":freeze_sha,"reason":"active_scene_claim"})
        with ThreadPoolExecutor(max_workers=16) as pool:
            results = [p for group in pool.map(lane,range(16)) for p in group]
        accepted = [r["token"] for r in results if r["all_initial_inputs_exactly_matched"]]
        done = len(accepted)==len(tokens) and set(accepted)==set(tokens)
        result = {"experiment":EXPERIMENT,"freeze_sha256":freeze_sha,"node":node,"preflight":proof,
                  "preflight_sha256":sha(proof),"tokens":list(tokens),"accepted_tokens":sorted(accepted),
                  "held_tokens":sorted(set(tokens)-set(accepted)), "elapsed_seconds":monotonic()-start,
                  "state":"ALL_TRIOS_ACCEPTED" if done else "INCOMPLETE"}
        terminal = stage/"complete.json"
        if terminal.exists():
            if read(terminal)["state"]=="ALL_TRIOS_ACCEPTED" and read(terminal)["freeze_sha256"]==freeze_sha and done:
                return
            raise ValueError("Existing accepted shard must remain immutable")
        if done:
            put(terminal,result)
        else:
            atomic(stage/"partial.json",result)
            raise RuntimeError(f"Unaccepted scenes kept for classification: {result['held_tokens']}")


def intervals(delta,rows):
    if not rows:
        return {"unit_count":0,"point_difference":None,"recording_ci95":None,"event_stratified_ci95":None}
    groups = np.asarray([r["source_recording"] for r in rows])
    _,inv = np.unique(groups,return_inverse=True)
    count = np.bincount(inv)
    sums = np.bincount(inv,weights=delta)
    rng = np.random.default_rng(DRAW_SEED)
    ix = rng.integers(len(count),size=(DRAWS,len(count)))
    sample = sums[ix].sum(1)/count[ix].sum(1)
    rec = np.percentile(sample,[2.5,97.5]).tolist() if len(count)>1 else None
    by_event = defaultdict(list)
    for value,row in zip(delta,rows,strict=True):
        by_event[row["event_type"]].append(value)
    event_sample = np.zeros(DRAWS)
    by_cluster = np.random.default_rng(DRAW_SEED)
    for event,values in sorted(by_event.items()):
        values = np.asarray(values)
        ix = by_cluster.integers(len(values),size=(DRAWS,len(values)))
        event_sample += values[ix].sum(1)
    strat = np.percentile(event_sample/len(rows),[2.5,97.5]).tolist() if len(rows)>1 else None
    return {"unit_count":len(rows),"point_difference":float(np.mean(delta)),"source_recordings":len(count),
            "recording_ci95":rec,"event_stratified_ci95":strat,
            "eligible_event_counts":{key:len(values) for key,values in sorted(by_event.items())}}


def statistics(rows):
    counts,pairs = {},{}
    for arm in ARMS:
        items = [r["arms"].get(arm,{"state":"MISSING","score":None}) for r in rows]
        scorable = [v for v in items if v["state"]==PASS]
        scores = [v["score"] for v in scorable]
        counts[arm] = {"expected":len(rows),"valid":len(scores),
                      "event_unscorable":sum(v["state"]==EVENT for v in items),
                      "rejected":sum(v["state"]=="REJECTED" for v in items),
                      "missing":sum(v["state"]=="MISSING" for v in items),
                      "mean_driving_score":float(np.mean(scores)) if scores else None,
                      "success_count":sum(bool(x["success"]) for x in scorable),
                      "episodes_with_unverified_inserted_visibility":sum(bool(x.get("visibility_unverified"))
                                                                         for x in items),
                      "unverified_inserted_actor_count":sum(len(x.get("visibility_unverified",[])) for x in items),
                      "termination_counts":dict(Counter(x.get("termination") for x in [*scorable,*[v for v in items
                                                                                               if v["state"]==EVENT]]))}
    for comparator in ("il-base","control"):
        paired = [r for r in rows if r["arms"].get("primary",{}).get("state")==PASS
                  and r["arms"].get(comparator,{}).get("state")==PASS]
        delta = [x["arms"]["primary"]["score"]-x["arms"][comparator]["score"] for x in paired]
        difference = intervals(delta,paired)
        pairs[comparator] = {**difference,"noncommon_denominator":len(rows)-len(paired),
                            "paired_primary_mean":float(np.mean([x["arms"]["primary"]["score"] for x in paired]))
                                                   if paired else None,
                            "paired_baseline_mean":float(np.mean([x["arms"][comparator]["score"] for x in paired]))
                                                    if paired else None}
    return {"arms":counts,"primary_paired_vs":pairs}


def read_trios(root,frozen,freeze_sha,*,strict):
    rows = []
    for scene in frozen["episodes"]:
        token = scene["token"]
        directory = root/"episodes"/token
        path = directory/"trio.json"
        result = {"arms":{},**scene}
        if not path.exists():
            if strict:
                raise ValueError(f"Missing official trio: {token}")
            rows.append(result)
            continue
        original = read(path)
        if (original["freeze_sha256"],original["token"])!=(freeze_sha,token):
            raise ValueError("A trio was produced for a different experiment")
        same = original["all_initial_inputs_exactly_matched"]
        if strict and (not same or set(original["arms"])!=set(ARMS)):
            raise ValueError(f"Official trio missing initial input parity: {token}")
        result["arms"] = dict(original["arms"])
        for arm,out in original["arms"].items():
            if out["state"] not in FINISHED:
                continue
            if not same:
                result["arms"][arm] = {**out,"state":"REJECTED","diagnostic_prior_state":out["state"]}
                continue
            folder = directory/arm
            path = Path(out["attempt"])
            if path.parent!=folder or read(folder/"accepted.json")!=out:
                raise ValueError("Missing published accepted episode")
            recorded_operation(path,scene,arm,freeze_sha)
            if verified_episode(path,scene,arm)!=out:
                raise ValueError("Accepted official episode diagnostics changed")
        if same:
            saved = [r["pre_control_input"] for r in result["arms"].values()]
            if len(saved)!=3 or saved[1:]!=saved[:-1]:
                raise ValueError("Matched initial inputs are not exact")
        rows.append(result)
    return rows


def validate_stage(root,stage,freeze_sha,tokens):
    doc = read(stage/"complete.json")
    preflight = Path(doc["preflight"])
    if (doc["state"]!="ALL_TRIOS_ACCEPTED" or doc["freeze_sha256"]!=freeze_sha or doc["node"] not in JOBS
            or doc["tokens"]!=list(tokens) or doc["accepted_tokens"]!=sorted(tokens) or doc["held_tokens"]
            or not preflight.is_relative_to(root/"node-proofs") or doc["preflight_sha256"]!=sha(preflight)):
        raise ValueError("Missing exact accepted shard or full physical admission")
    device = read(preflight)
    if (device["node"]!=doc["node"] or device["gpu_model"]!=DEVICE or len(device["physical_cards"])!=16
            or len({x["physical_visible_id"] for x in device["physical_cards"]})!=16
            or sorted(x["slot"] for x in device["physical_cards"])!=list(range(16))):
        raise ValueError("Physical PPU node proof changed")
    for r in device["physical_cards"]:
        if sha(preflight.parent/f"gpu-{r['slot']:02d}.log")!=r["log_sha256"]:
            raise ValueError("A PPU preflight log changed")
    return sha(stage/"complete.json")


def aggregate(args):
    root = formal(args.root)
    frozen,freeze_sha = verify_freeze(root,check_files=True)
    if args.diagnostic:
        rows = read_trios(root,frozen,freeze_sha,strict=False)
        file = root/"current-diagnostic.json"
        atomic(file,{"status":"partial_diagnostic_not_formal","freeze_sha256":freeze_sha,
                     "registered_scenes":280,"registered_episode_pairs":840,"counts":statistics(rows)["arms"],
                     "held":[r["token"] for r in rows if any(r["arms"].get(a,{}).get("state") not in FINISHED for a in ARMS)],
                     "created_utc":stamp()})
        print(str(file),flush=True)
        return
    gate = validate_stage(root,root/"gate",freeze_sha,frozen["preflight_scene_tokens"])
    shards = [validate_stage(root,root/"shards"/f"{i:02d}",freeze_sha,ids) for i,ids in enumerate(frozen["shards"])]
    rows = read_trios(root,frozen,freeze_sha,strict=True)
    overall = statistics(rows)
    counts = overall["arms"]
    if (len(rows)!=280 or len({r["token"] for r in rows})!=280
            or sum(v["valid"]+v["event_unscorable"] for v in counts.values())!=840
            or any(v["rejected"] or v["missing"] for v in counts.values())):
        raise ValueError("Formal report requires all 280 scenes, 840 outcomes and no unresolved attempt")
    by_edit = {str(flag):statistics([r for r in rows if r["edited"]==flag]) for flag in (False,True)}
    by_event = {event:statistics([r for r in rows if r["event_type"]==event])
                for event in sorted({r["event_type"] for r in rows})}
    targets = {}
    primary_mean = counts["primary"]["mean_driving_score"]
    for key,info in overall["primary_paired_vs"].items():
        delta = info["point_difference"]
        targets[key] = {"primary_gt_50":primary_mean is not None and primary_mean>50,
                        "paired_gain_ge_3":delta is not None and delta>=3,
                        "meets_both":primary_mean is not None and primary_mean>50 and delta is not None and delta>=3}
    report = {"status":"COMPLETE_280_840_PAIRED_S0_EXPERIMENTAL_PPU","experiment":EXPERIMENT,
              "scope":"team experimental PPU event protocol, not official NRE renderer",
              "freeze_sha256":freeze_sha,"gate_sha256":gate,"shards_sha256":shards,"seed":0,
              "scenes":280,"paired_episode_outcomes":840,"scoring":overall,
              "by_edit":by_edit,"by_event":by_event,"target":targets,
              "target_met_against_both":all(x["meets_both"] for x in targets.values()),
              "bootstrap":{"unit":"paired differences on common native eligible episodes",
                           "draws":DRAWS,"seed":DRAW_SEED,"intervals":["source recording cluster","event-stratified scene"]},
              "historical_IL":{"unpaired_external_reference":47.683,"used_in_new_comparisons":False},
              "rows":rows,"created_utc":stamp()}
    put(root/"complete.json",report)
    print(f"Published exact 280×3 final native S0 evaluation: {root/'complete.json'}",flush=True)


def smoke(args):
    rows,source = scene_inventory()
    row, = [r for r in rows if r["token"]==GATE[0]]
    base = ROOT/"runs/dsw-il-base-002799-v3"
    proof = verified_episode(base,row,"il-base",strict_plans=False)
    exact = read(ROOT/"dsw-il-base-comparison.json")
    if (not exact["scored_plan_exactly_equal"] or exact["score_absolute_difference"]!=0
            or exact["replay_input_trace_sha256"]!=proof["file_sha256"]["policy_inputs.jsonl"]):
        raise ValueError("Historical engineering replay changed")
    bins = plan_shards(rows)
    assert len({x for sequence in bins for x in sequence})==280
    assigned = gate_tokens(rows)
    assert len(set(assigned))==16 and set(GATE)<=set(assigned)
    toy = [{"source_recording":"r1","event_type":"V-8","arms":{
        "il-base":{"state":PASS,"score":48.,"success":False,"termination":"done"},
        "primary":{"state":PASS,"score":53.,"success":True,"termination":"done"},
        "control":{"state":PASS,"score":50.,"success":True,"termination":"done"}}},
        {"source_recording":"r2","event_type":"R-1","arms":{
        "il-base":{"state":EVENT,"score":None,"success":False,"termination":"off_drivable"},
        "primary":{"state":PASS,"score":55.,"success":True,"termination":"done"},
        "control":{"state":PASS,"score":51.,"success":True,"termination":"done"}}},
        {"source_recording":"r3","event_type":"R-2","arms":{
        "il-base":{"state":"REJECTED","score":None},
        "primary":{"state":PASS,"score":56.,"success":True,"termination":"done"},
        "control":{"state":PASS,"score":54.,"success":True,"termination":"done"}}}]
    s = statistics(toy)
    assert s["arms"]["il-base"]["event_unscorable"]==1 and s["arms"]["il-base"]["rejected"]==1
    assert s["primary_paired_vs"]["il-base"]["unit_count"]==1 and s["primary_paired_vs"]["il-base"]["point_difference"]==5
    assert s["primary_paired_vs"]["control"]["unit_count"]==3
    assert infra_status(Path("/does-not-exist"),{"exit_code":124})
    assert not infra_status(Path("/does-not-exist"),{"state":"FAILED_OR_UNVALIDATED","exit_code":1})
    result = {"status":"ENGINEERING_ONLY_NO_NEW_DSW_EXECUTION","catalog":source,
              "existing_true_historical_IL_replay":{"token":row["token"],"initial_frames":[x["frame"] for x in proof["pre_control_input"]],
                                                    "true_trace_records":proof["trace_records"],"legacy_trace_formal_reuse":False},
              "shard_sizes":[len(x) for x in bins],"scope":280,"gate_tokens_16":assigned,
              "bootstrap_and_missing_event_fixture_passed":True,
              "qualification_is_not_full_280x3":True,"source_sha256":sha(Path(__file__))}
    path = args.out.resolve()
    if path.parent!=TASK/"records" or not path.name.startswith("navsafe_team_final"):
        raise ValueError("Use an isolated project engineering receipt")
    put(path,result)
    print("True prior engine replay and synthetic denominator checks passed.",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    for name in ("freeze","gate","shard","aggregate","smoke"):
        q = sub.add_parser(name)
        if name!="smoke":
            q.add_argument("--root",type=Path,default=ROOT/"runs/formal-s0-v1")
        if name=="freeze":
            q.add_argument("--callback-evidence",type=Path,required=True)
        if name in ("gate","shard"):
            q.add_argument("--timeout-s",type=int,default=3600)
        if name=="shard":
            q.add_argument("--shard",type=int,choices=range(8),required=True)
        if name=="aggregate":
            q.add_argument("--diagnostic",action="store_true")
        if name=="smoke":
            q.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    {"freeze":freeze,"gate":run,"shard":run,"aggregate":aggregate,"smoke":smoke}[args.command](args)


if __name__=="__main__":
    main()
