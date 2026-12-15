"""Scratch Qwen students with immutable TRAIN-only teacher and observation files."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch
from scipy.spatial import cKDTree

from continuous import ContinuousActor
from direct_actor import coordinates, trajectory_loss
from level_loss import level_objective
from matched_data import eligible_actions
from public_planner_teacher import PLAN, RELEASES, ROOT, TASK, read, sha, stamp
from public_planner_teacher_export import dataset, load_rows, verify_audit, verify_part
from train_data import Corpus, embedding, tensor, utilities
from train_direct import autocast, dump

CONTRACT = TASK/"research/extra-teacher-contract.md"
QWEN = TASK/"runtime/qwen_backbone_corpus/TRAIN"
QWEN_PLAN = TASK/"runtime/qwen_backbone_full/TRAIN/plan.json"
V2 = TASK/"results/drivesuprim-pack"
V1 = TASK/"results/dawam-v1-pack/TRAIN.npy"
AUDIT = TASK/"records/public-planner-teacher-audit.json"
NATIVE_REFERENCE = TASK/"records/public-planner-teacher-dsw-v2.json"
ARRAYS = ("index","token","z","mask","aux","gt","label_row","partners")
MODES = {"rank":("rank_levels",.111915), "single":("single_level",.078379), "distill":(None,0.)}
SOURCES = ("extra_teacher_students.py","continuous.py","direct_actor.py","train_data.py","train_direct.py",
           "level_loss.py","matched_data.py","public_planner_teacher_export.py",
           "public_planner_teacher_value_score.py","public_planner_teacher_value.py")
EXTRA = "Qwen-Drive-front-2560-extra-published-four-camera-teacher-v1"


def writable(path):
    p = Path(path).resolve()
    runtime = TASK/"runtime"
    if not p.is_relative_to(runtime) or p == runtime or not p.relative_to(runtime).parts[0].startswith("extra_teacher"):
        raise ValueError("Keep students in runtime/extra_teacher*")
    return p


def layout(path):
    return {k:np.load(path/(k+".npy"),mmap_mode="r",allow_pickle=False) for k in ARRAYS}


def stamp_file(path, checksum=None):
    st = path.stat()
    return {"path":str(path),"bytes":st.st_size,"mtime_ns":st.st_mtime_ns,"sha256":checksum}


def attached(binding, *, hash_bytes=False):
    path = Path(binding["path"])
    actual = stamp_file(path,binding["sha256"])
    if actual!=binding or hash_bytes and binding["sha256"]!=sha(path):
        raise ValueError(f"Frozen TRAIN file changed: {path}")
    return path


def native_gate(score_root):
    from public_planner_teacher_value import PANEL, MODELS, lock
    from public_planner_teacher_value_score import PROTOCOLS, load_plans, stats, verify_scores

    score_root = Path(score_root).resolve()
    if not score_root.is_relative_to(ROOT/"value"):
        raise ValueError("Use only the independent TRAIN512 native value result")
    final = score_root/"complete.json"
    receipt = read(final)
    plan_root = ROOT/"value/formal-plans"
    plans, identity, rows = load_plans(plan_root,False)
    if (receipt["status"]!="TRAIN512_NATIVE_VALUE_REVIEW" or
        (receipt["split"],receipt["scenes"],receipt["recordings"],receipt["bootstrap_recording_draws"])!=
        ("TRAIN",512,130,10000) or receipt["plans_sha256"]!=identity["plans_sha256"] or
        receipt["proof_sha256"]!=sha(plan_root/"complete.json") or receipt["panel_sha256"]!=sha(PANEL) or
        receipt["registered_contract_sha256"]!=lock() or receipt["tune_or_test_scored"] is not False):
        raise ValueError("Wrong TRAIN512 value qualification")
    proofs = {}
    for version,(scalar,teacher) in PROTOCOLS.items():
        matrix,digest,official = verify_scores(score_root/version,version,scalar,plans,rows)
        recompute = stats(matrix,teacher,rows)
        given = receipt["protocols"][version]
        reproducible = all(np.allclose(
            np.r_[row["mean_native_points"],row["paired_delta_s2_points"],row["recording_bootstrap95_points"]],
            np.r_[given["arms"][arm]["mean_native_points"],given["arms"][arm]["paired_delta_s2_points"],
                  given["arms"][arm]["recording_bootstrap95_points"]], rtol=0,atol=1.e-10)
            for arm,row in recompute["arms"].items())
        if (given["official_field"]!=scalar or given["official_receipt_sha256"]!=digest
                or given["singleton_verifications"]!=512*len(MODELS)
                or given["matched_teacher"]!=teacher or given["passed"]!=recompute["passed"]
                or not reproducible):
            raise ValueError("Native TRAIN512 qualification cannot be independently reproduced")
        proofs[version] = {"qualified":recompute["passed"],"delta_and_ci":recompute["arms"][teacher],
                           "official_field":scalar,"independent_receipt_sha256":digest}
    return {"source":stamp_file(final,sha(final)),"protocols":proofs,
            "qualified":[v for v,p in proofs.items() if p["qualified"]]}


def train_manifest():
    plan_path = QWEN_PLAN
    proof = read(QWEN/"complete.json")
    if (proof["split"],proof["rows"],proof["shape"],proof["is_full"])!=("TRAIN",85813,[64,2560],True):
        raise ValueError("Expected the frozen full Qwen front TRAIN data")
    if proof["representation_sha256"]!=sha(plan_path):
        raise ValueError("TRAIN Qwen merged observations differ from frozen feature plan")
    arrays = layout(QWEN)
    if (len(arrays["token"])!=85813 or len(set(arrays["token"]))!=85813
            or len(set(arrays["index"]))!=85813 or any(len(t)!=16 for t in arrays["token"])
            or hashlib.sha256(arrays["token"].tobytes()).hexdigest()!=proof["token_sha256"]):
        raise ValueError("Lost complete Qwen TRAIN identities")
    return arrays,proof


def check_plans(array,n):
    if array.shape!=(n,8,3) or array.dtype!=np.float32 or not np.isfinite(array).all():
        raise ValueError("Teacher must supply one finite FP32 eight-pose TRAIN trajectory per registered token")


def engineering_bundle(out, arrays):
    proof = read(NATIVE_REFERENCE)
    if (proof["split"]!="TRAIN" or proof["teacher_input_count"]!=4 or len(proof["inputs"])!=6 or proof["interval_seconds"]!=.5
            or proof["horizon_seconds"]!=4 or proof["audit_receipt_sha256"]!=verify_audit(AUDIT)):
        raise ValueError("The true native teacher smoke receipt changed")
    keys = list(proof["inputs"])
    by_token = {token:row for row,token in enumerate(arrays["token"].tolist())}
    pick = np.array([by_token[token] for token in keys],dtype=np.int64)
    raw = TASK/"runtime/corpus-raw/TRAIN"
    source_id = np.load(raw/"index.npy",allow_pickle=False)
    source_log = np.load(raw/"log.npy",allow_pickle=False)
    logs = source_log[pick]
    if not np.array_equal(source_id[pick],arrays["index"][pick]):
        raise ValueError("Frozen Qwen and raw TRAIN source differ at paired indices")
    partners = np.array([[next((j for j in range(len(pick)) if logs[j]!=logs[i]),-1)]
                         for i in range(len(pick))],dtype=np.int64)
    if (partners<0).any():
        raise ValueError("Native smoke needs distinct source logs")
    data = out/"TRAIN"
    data.mkdir()
    for name in ARRAYS:
        value = partners if name=="partners" else arrays[name][pick]
        np.save(data/(name+".npy"),value,allow_pickle=False)
    teachers = {}
    for version in RELEASES:
        r = proof["runs"][version]
        version_receipt = TASK/f"records/public-planner-teacher-export-{version}.json"
        native = read(version_receipt)
        if (r["scenes"]!=6 or r["max_abs_pose_delta"]>1.e-6 or r["checkpoint"]["sha256"]!=RELEASES[version][2] or
                native["native_runtime"]["checkpoint_sha256"]!=RELEASES[version][2]
                or native["count"]!=6 or native["max_abs_difference"]>1.e-6
                or native["reference_sha256"]!=sha(NATIVE_REFERENCE)):
            raise ValueError("The upstream native teacher identity is not verified")
        plans = np.asarray([r["upstream_trajectories"][token] for token in keys],dtype=np.float32)
        wrapper = np.asarray([r["wrapper_trajectories"][token] for token in keys],dtype=np.float32)
        check_plans(plans,6)
        if not np.array_equal(plans,wrapper):
            raise ValueError("Native and wrapper teacher trajectories differ")
        path = out/(version+".npy")
        np.save(path,plans,allow_pickle=False)
        teachers[version] = {"plan":stamp_file(path,sha(path)),"teacher_weight_sha256":RELEASES[version][2],
                             "native_receipt_sha256":sha(version_receipt),"native_reference_sha256":sha(NATIVE_REFERENCE)}
    return data,teachers


def exact_export(out,version,source,arrays):
    proof_path = source/"complete.json"
    proof = read(proof_path)
    planned, membership = dataset()
    if (proof["status"],proof["split"],proof["rows"],proof["teacher_version"],proof["source_train_plan_sha256"])!=(
            "EXACT_FULL_TRAIN_EXPORT","TRAIN",85813,version,sha(PLAN/"plan.json")) or (
            proof["checkpoint_sha256"]!=RELEASES[version][2] or proof["audit_sha256"]!=verify_audit(AUDIT)):
        raise ValueError("Missing separately qualified exact full TRAIN export")
    indices = {int(idx):pos for pos,idx in enumerate(arrays["index"])}
    seen = np.zeros(len(indices),dtype=bool)
    plans = np.empty((len(indices),8,3),dtype=np.float32)
    for item in planned["chunks"]:
        rows = load_rows(item,membership)
        block = source/item["name"]
        if proof["shard_receipts_sha256"].get(item["name"])!=sha(block/"complete.json"):
            raise ValueError("Teacher shard identity differs from the immutable export")
        verify_part(source,item,rows,version,proof["audit_sha256"])
        with np.load(block/"plans.npz",allow_pickle=False) as f:
            idx = np.array([indices[int(i)] for i in f["index"]])
            if seen[idx].any() or not np.array_equal(arrays["token"][idx],f["token"]):
                raise ValueError("Native teacher changed a TRAIN token-to-index binding")
            plans[idx] = f["plan"]
            seen[idx] = True
    if not seen.all():
        raise ValueError("Missing teacher trajectories on TRAIN")
    check_plans(plans,len(seen))
    path = out/(version+".npy")
    np.save(path,plans,allow_pickle=False)
    return {"plan":stamp_file(path,sha(path)),"teacher_weight_sha256":RELEASES[version][2],
            "full_native_export_sha256":sha(proof_path),"native_audit_sha256":proof["audit_sha256"]}


def label_sources(rows,tokens):
    blocks = {}
    for block in np.unique(rows//128):
        name = f"TRAIN.{int(block):06d}"
        proof = V2/"blocks"/(name+".json")
        r = read(proof)
        take = rows//128==block
        expected = np.asarray(r["identity"]["tokens"],dtype=str)
        if not np.array_equal(expected[rows[take]%128],tokens[take]):
            raise ValueError("Original static label TRAIN tokens differ from the Qwen TRAIN row")
        payload = V2/"blocks"/(name+".npy")
        blocks[name] = {"proof_sha256":sha(proof),"array":stamp_file(payload,r["data_sha256"])}
    return blocks


def prepare(args):
    out = writable(args.out)
    if out.exists():
        raise FileExistsError(out)
    if args.profile=="full" and args.score_root is None:
        raise ValueError("Formal input binding requires the completed 512 TRAIN value qualification")
    qualifier = None if args.profile=="smoke" else native_gate(args.score_root)
    if qualifier is not None and not qualifier["qualified"]:
        print("Neither teacher met the locked TRAIN value gate. Only the technical smoke is enabled.",flush=True)
        return
    out.mkdir(parents=True)
    try:
        arrays,proof = train_manifest()
        if args.profile=="smoke":
            data,teachers = engineering_bundle(out,arrays)
        else:
            data = QWEN
            teachers = {v:exact_export(out,v,ROOT/f"TRAIN-{v}",arrays) for v in qualifier["qualified"]}
        inputs = layout(data)
        source_arrays = {name:stamp_file(data/(name+".npy"),sha(data/(name+".npy"))) for name in ARRAYS}
        blocks = label_sources(inputs["label_row"],inputs["token"])
        vocab = V2/"vocab_10hz.npy"
        label_source = {"v2_train_blocks":blocks,"vocab":stamp_file(vocab,sha(vocab)),
                        "v1_train":stamp_file(V1,sha(V1) if args.profile=="full" else None)}
        seeds = (270781,) if args.profile=="smoke" else (270781,270782,270783)
        settings = dict(width=64,depth=1,pairs=2,steps=4,vocab=256) if args.profile=="smoke" else (
            dict(width=192,depth=2,pairs=48,steps=26000,vocab=8192))
        settings.update(input_width=2560,lr=.00032,decay=.015,teacher_regularization=.045,
                        v1_weight=.5,local_slots=64,global_slots=48)
        trials = [dict(name=f"{teacher}-{mode}-s{seed-270780}",teacher=teacher,mode=mode,seed=seed)
                  for teacher in ["static",*teachers] for mode in MODES for seed in seeds]
        receipt = {"status":"TRAIN_ONLY_INPUTS_BOUND","profile":args.profile,"rows":len(inputs["token"]),
                   "resource":EXTRA,"initialization":"from_scratch","representative_seed":270781,
                   "public_deployment_nominee":("v2-rank-s1" if "v2" in teachers else "v1-rank-s1")
                    if qualifier is not None else None,
                   "contract_sha256":sha(CONTRACT),"sources":{key:sha(TASK/"src"/key) for key in SOURCES},
                   "qwen_train_origin":proof,
                   "qwen_weights_sha256":read(QWEN_PLAN)["backbone"]["files"]["model.safetensors"]["sha256"],
                   "data":source_arrays,"label_sources":label_source,
                   "teachers":teachers,"qualification":qualifier,"settings":settings,"trials":trials}
        dump(out/"input-binding.json",receipt)
        print(f"{args.profile} TRAIN rows={receipt['rows']} frozen trials={len(trials)}",flush=True)
    except BaseException:
        import shutil
        shutil.rmtree(out)
        raise


class TrainOnlyCorpus:
    """The frozen sampling algorithm, with an explicitly TRAIN-only data loader."""
    sample = Corpus.sample

    def __init__(self,binding,device):
        cfg = binding["settings"]
        z = {k:np.load(attached(p,hash_bytes=k!="z" or binding["profile"]=="smoke"),
                       mmap_mode="r",allow_pickle=False) for k,p in binding["data"].items()}
        n = len(z["token"])
        if n!=binding["rows"] or z["z"].shape!=(n,64,2560) or z["gt"].shape!=(n,8,3):
            raise ValueError("Malformed TRAIN dimensions")
        self.device = device
        self.has_v1 = True
        self.z = tensor(z["z"],device).view(torch.bfloat16)
        self.mask,self.aux,self.gt = [tensor(z[name],device) for name in ("mask","aux","gt")]
        self.indices = tensor(z["index"],device)
        self.partners = tensor(z["partners"],device).long()
        self.valid = tensor(np.flatnonzero(z["partners"][:,0]>=0),device).long()
        labels = binding["label_sources"]
        vocab = np.load(attached(labels["vocab"],hash_bytes=True),mmap_mode="r",allow_pickle=False)
        if len(vocab)!=8192 or vocab.shape[1:]!=(40,3):
            raise ValueError("Changed frozen static bank")
        ids = np.sort(np.random.default_rng(270403).choice(len(vocab),cfg["vocab"],replace=False)) if (
            cfg["vocab"]<len(vocab)) else np.arange(len(vocab))
        self.original_ids = tensor(ids,device)
        poses = np.ascontiguousarray(vocab[ids,4::5])
        self.poses = tensor(poses,device)
        self.local = tensor(eligible_actions(z["aux"],poses,min(192,len(ids))),device).long()
        near = cKDTree(embedding(poses)).query(embedding(z["gt"]),k=min(32,len(ids)),workers=1)[1]
        self.expert = tensor(near.astype(np.int32),device).long()
        v1 = np.load(attached(labels["v1_train"]),mmap_mode="r",allow_pickle=False)
        if v1.shape!=(85813,8192,6):
            raise ValueError("Unexpected registered v1 TRAIN packaging")
        rows = z["label_row"]
        self.labels = torch.empty((n,len(ids),14),device=device,dtype=torch.float16)
        for block in np.unique(rows//128):
            loc = np.flatnonzero(rows//128==block)
            name = f"TRAIN.{int(block):06d}"
            claim = labels["v2_train_blocks"][name]
            if sha(V2/"blocks"/(name+".json"))!=claim["proof_sha256"]:
                raise ValueError("TRAIN static block receipt changed")
            v2 = np.load(attached(claim["array"]),mmap_mode="r",allow_pickle=False)
            if v2.shape[1:]!=(8192,8) or v2.dtype!=np.float16:
                raise ValueError("Unexpected registered v2 TRAIN packaging")
            packed = np.concatenate((v2[rows[loc,None]%128,ids],v1[rows[loc,None],ids]),axis=-1)
            self.labels[tensor(loc,device)] = tensor(packed,device)


def one(actor,bank,teacher,batch,mode,cfg):
    scenes,ids,labels = batch
    rows = scenes.flatten()
    p = actor(bank.z[rows].float(),bank.mask[rows],bank.aux[rows])
    expert = bank.gt[rows]
    ids = ids[:,None].expand(-1,2,-1).reshape(len(rows),-1)
    actions = bank.poses[ids]
    q = utilities(labels,True,cfg["v1_weight"])[0].reshape_as(ids)
    if teacher is None:
        distances = (coordinates(actions)-coordinates(expert)[:,None]).norm(dim=-1)
        index = (q-cfg["teacher_regularization"]*distances).argmax(1)
        target = actions[torch.arange(len(rows),device=p.device),index]
    else:
        target = teacher[rows]
    bc = trajectory_loss(p,expert)
    distill = trajectory_loss(p,target)
    name, coefficient = MODES[mode]
    rank = p.sum()*0.
    if name is not None:
        with torch.autocast(device_type=p.device.type,enabled=False):
            rank,_ = level_objective(p,actions,q,name,margin=.25,top_band=.10)
    return .20*bc+.80*distill+coefficient*rank, (bc,distill,rank)


def weights(path,obj):
    temp = path.with_suffix(".pending")
    torch.save(obj,temp)
    temp.replace(path)


def chain(previous,*items):
    h = hashlib.sha256(bytes.fromhex(previous))
    for item in items:
        h.update(item.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(args):
    manifest = writable(args.binding)
    binding = read(manifest)
    if binding["status"]!="TRAIN_ONLY_INPUTS_BOUND" or binding["contract_sha256"]!=sha(CONTRACT) or any(
            sha(TASK/"src"/key)!=value for key,value in binding["sources"].items()):
        raise ValueError("Changed EXTRA branch input binding or source")
    if binding["profile"]=="full":
        known = binding["qualification"]
        receipt = attached(known["source"],hash_bytes=True)
        reproduced = native_gate(receipt.parent)
        if (not known["qualified"] or known["qualified"]!=reproduced["qualified"]
                or set(binding["teachers"])!=set(reproduced["qualified"]) or args.stop_after is not None):
            raise ValueError("Full trials must be qualified and retain the locked final step")
    trial, = [t for t in binding["trials"] if t["name"]==args.trial]
    cfg = binding["settings"]
    device = torch.device(args.device)
    out = writable(args.out)/args.trial
    out.mkdir(parents=True,exist_ok=True)
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args,manifest,binding,trial,cfg,device,out)


def execute(args,manifest,binding,trial,cfg,device,out):
    spec = dict(width=cfg["width"],depth=cfg["depth"],input_width=cfg["input_width"],ego_only=False)
    identity = {"trial":trial,"input_binding_sha256":sha(manifest),"resource":EXTRA,
                "teacher":binding["teachers"].get(trial["teacher"]),"spec":spec,
                "qwen_weights_sha256":binding["qwen_weights_sha256"],
                "device_type":device.type,"accelerator":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
                "torch_version":str(torch.__version__)}
    done = out/"complete.json"
    if done.exists():
        prior = read(done)
        if prior["identity"]!=identity or prior["checkpoint_sha256"]!=sha(out/"weights.pt"):
            raise ValueError("Existing final checkpoint differs from its frozen identity")
        return
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(trial["seed"])
    if device.type=="cuda":
        torch.cuda.manual_seed_all(trial["seed"])
    bank = TrainOnlyCorpus(binding,device)
    teacher = None
    if identity["teacher"] is not None:
        array = np.load(attached(identity["teacher"]["plan"],hash_bytes=True),allow_pickle=False)
        check_plans(array,binding["rows"])
        teacher = tensor(array,device)
    actor = ContinuousActor(**spec).to(device)
    optim = torch.optim.AdamW(actor.parameters(),lr=cfg["lr"],weight_decay=cfg["decay"])
    samples = torch.Generator(device=device).manual_seed(trial["seed"]+101)
    zero,first,exposure = "00"*32,None,"00"*32
    started = monotonic()
    start = 0
    checkpoint = out/"resume.pt"
    if checkpoint.exists():
        prior = torch.load(checkpoint,map_location="cpu",weights_only=True)
        if prior["identity"]!=identity:
            raise ValueError("Cannot resume changed trial input, precision or hardware")
        actor.load_state_dict(prior["actor"],strict=True)
        optim.load_state_dict(prior["optimizer"])
        samples.set_state(prior["samples"])
        start,first,exposure = prior["step"],prior["first"],prior["exposure"]
    initial = hashlib.sha256()
    torch.manual_seed(trial["seed"])
    for item in ContinuousActor(**spec).state_dict().values():
        initial.update(item.numpy().tobytes())
    stop = cfg["steps"] if args.stop_after is None else min(args.stop_after,cfg["steps"])
    warm = min(250,max(1,cfg["steps"]//16))
    for step in range(start+1,stop+1):
        fraction = min(1.,step/warm)*(.12+.88*(1+math.cos(math.pi*max(0,step-warm)/max(1,cfg["steps"]-warm)))/2)
        optim.param_groups[0]["lr"] = cfg["lr"]*fraction
        batch = bank.sample(cfg["pairs"],cfg["local_slots"],cfg["global_slots"],samples)
        scenes,ids,labels = batch
        exposure = chain(exposure,bank.indices[scenes],bank.original_ids[ids])
        if step==1:
            first = chain(zero,bank.indices[scenes],bank.original_ids[ids],labels)
        with autocast(device,True):
            loss,_ = one(actor,bank,teacher,batch,trial["mode"],cfg)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(),5.,error_if_nonfinite=True)
        optim.step()
        if step%500==0 or step==stop:
            weights(checkpoint,dict(identity=identity,actor=actor.state_dict(),optimizer=optim.state_dict(),
                                    samples=samples.get_state(),step=step,first=first,exposure=exposure))
            print(f"{trial['name']} TRAIN update {step}/{cfg['steps']}",flush=True)
    if stop!=cfg["steps"]:
        return
    policy = out/"weights.pt"
    weights(policy,dict(architecture="continuous_actor",spec=spec,state_dict={k:v.detach().cpu() for k,v in actor.state_dict().items()},
                        step=cfg["steps"],provenance=identity))
    dump(done,{"status":"TRAIN_ONLY_FINAL_FROZEN","identity":identity,"step":cfg["steps"],
               "first_exposure_sha256":first,"full_exposure_sha256_chain":exposure,
               "initial_seed_state_sha256":initial.hexdigest(),"checkpoint_sha256":sha(policy),
               "representative":trial["seed"]==binding["representative_seed"],
               "scene_exposures":2*cfg["pairs"]*cfg["steps"],"no_development_or_test_inputs":True,
               "seconds_this_invocation":monotonic()-started,"created_utc":stamp()})


def grid(args):
    manifest,root = writable(args.binding),writable(args.out)
    binding = read(manifest)
    devices = os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if devices==[""]:
        devices=list(map(str,range(args.devices)))
    if len(devices)!=args.devices or len(set(devices))!=args.devices or torch.cuda.device_count()!=args.devices:
        raise ValueError("Grid must match the allocated physical device IDs")
    if binding["profile"]=="full" and args.devices!=16:
        raise ValueError("Formal work uses the registered 16-card DLC allocation")
    jobs = [t["name"] for t in binding["trials"]]
    root.mkdir(exist_ok=True,parents=True)
    logs = root/"logs"
    logs.mkdir(exist_ok=True)
    def lane(rank):
        for name in jobs[rank::args.devices]:
            cmd = [sys.executable,"-B",__file__,"train","--binding",str(manifest),"--out",str(root),"--trial",name]
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank],OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
            with (logs/(name+".log")).open("a") as log:
                subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(args.devices) as pool:
        list(pool.map(lane,range(args.devices)))
    verify(args)


def verify(args):
    manifest,root = writable(args.binding),writable(args.out)
    binding = read(manifest)
    proofs,by_seed = {},defaultdict(set)
    for trial in binding["trials"]:
        folder = root/trial["name"]
        item = read(folder/"complete.json")
        if (item["status"],item["identity"]["trial"],item["identity"]["input_binding_sha256"],item["checkpoint_sha256"])!=(
                "TRAIN_ONLY_FINAL_FROZEN",trial,sha(manifest),sha(folder/"weights.pt")):
            raise ValueError("Missing or changed final teacher student")
        proofs[trial["name"]] = item["checkpoint_sha256"]
        by_seed[trial["seed"]].add(tuple(item[k] for k in ("first_exposure_sha256",
                                    "full_exposure_sha256_chain","initial_seed_state_sha256","scene_exposures")))
    if any(len(group)!=1 for group in by_seed.values()) or len({next(iter(group))[2] for group in by_seed.values()})!=len(by_seed):
        raise ValueError("Expected paired exposure and independent initial states across seeds")
    dump(root/"matched-exposure.json",{"input_binding_sha256":sha(manifest),"teachers":binding["teachers"],
          "seed_signatures":{seed:list(values)[0] for seed,values in by_seed.items()},
          "retained_final_weights":proofs,"deployment_nominee":binding["public_deployment_nominee"],
          "representative_seed":270781,"TUNE_opened":False})
    print(f"Verified {len(proofs)} fixed final student policies",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation",required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--profile",choices=("smoke","full"),required=True)
    p.add_argument("--score-root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    for name in ("train","grid","verify"):
        p = sub.add_parser(name)
        p.add_argument("--binding",type=Path,required=True)
        p.add_argument("--out",type=Path,required=True)
        if name=="train":
            p.add_argument("--trial",required=True)
            p.add_argument("--stop-after",type=int)
            p.add_argument("--device",default="cuda:0")
        if name=="grid":
            p.add_argument("--devices",type=int,choices=(1,16),required=True)
    args = parser.parse_args()
    globals()[args.operation](args)


if __name__=="__main__":
    main()
