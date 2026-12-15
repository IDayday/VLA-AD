"""Measure the two execution substitutions using only exact already recorded source inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import lzma
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from anchor_explore import OLD,TASK,read,unchanged
from bc_expand import array,atomic_file,bind,mapper
from navhard_recovery_safe_actor import MODES,RecoverySafe
from navhard_selector_fit import intervals
from offset_recovery_fourth_actor import BANK,choices,features
from offset_recovery_fourth_fit import ROOT as FOUR,buffers
from offset_selector_pack import EXTERNAL,actual_capture,certified

ROOT=OLD/"navhard-recovery-safe"
PLAN=TASK/"research/edge-navhard-recovery-safe-execution.md"
LOCK=ROOT/"frozen.json"
ACTOR=Path(__file__).with_name("navhard_recovery_safe_actor.py")
ROLES=("design","confirm")
DIRECT="recorded-error"
FIELDS=("source_Diagnostic_noEC","no_at_fault_collisions","drivable_area_compliance",
        "time_to_collision_within_bound","ego_progress")


def prepare():
    start=FOUR/"source-four-accepted.json"
    target=FOUR/"target-exploratory/fixed-paired.json"
    origin=read(start)["learned"][DIRECT]
    if origin["frozen_readout"]!={"mode":"gated-recovery","estimated_shift_m":0.,"estimated_idm_gain":.25}:
        raise ValueError("This is the frozen recorded ADE/endpoint recovery switch")
    data={"original_recorder":origin["policy"],"original_source":bind(start),"original_target":bind(target),
          "plan":bind(PLAN),"only_substitute_if_old_code":3,"modes":list(MODES),"actor":bind(ACTOR)}
    unchanged(LOCK,data)
    for mode in MODES:
        unchanged(ROOT/"policies"/(mode+".json"),{"original_recorder":origin["policy"],"mode":mode,"frozen":bind(LOCK)})
    return data


def physical_source(role,raw):
    folder=EXTERNAL/"expanded"/role
    forecast=read(folder/"forecast.json")
    catalogue={v["named_observation"]["moved"]["token"]:v["source_index"] for v in forecast["exact_rows"]}
    idx=np.asarray([catalogue[t] for t in raw["moved_tokens"]],dtype=np.int64)
    files=actual_capture(role,forecast["source_causal_capture"])
    return idx,{k:np.load(path,allow_pickle=False,mmap_mode="r") for k,path in files.items()},forecast


@torch.inference_mode()
def capture(role,smoke=False):
    torch.set_num_threads(1)
    bound=prepare()
    loaded=RecoverySafe(ROOT/"policies"/(MODES[1]+".json"))
    data=buffers(role)
    r=read(FOUR/"source-four-accepted.json")["learned"][DIRECT]["slices"][role]
    selected={}
    for name,field in (("natural","natural_actions"),("moved","offset_actions")):
        x=torch.from_numpy(data[name+"_causal"])
        ids=np.asarray([choices(loaded.selector.evidence(x[i:i+1]),loaded.selector.rule)[0] for i in range(len(x))])
        if dict(zip(BANK,np.bincount(ids,minlength=4).tolist(),strict=True))!=r[field]["each"]:
            raise ValueError("Original recorded selector choice distribution differs on the same true source inputs")
        selected[name]=ids
    natural=mapper("TRAIN")
    status=array("TRAIN","aux")
    nlut={str(t):i for i,t in enumerate(natural.tokens)}
    idx,shifted,forecast=physical_source(role,data)
    changed={}
    for name,ids in selected.items():
        take=np.flatnonzero(ids==3)
        if smoke:
            take=take[:2]
        cmds=[]
        for j in take:
            if name=="moved":
                t=idx[j]
                z,q=[torch.from_numpy(np.array(shifted[k][t,1],copy=True)).view(torch.bfloat16)[None] for k in ("z","q")]
                aux=torch.from_numpy(np.array(shifted["aux"][t,1],copy=True))[None]
            else:
                t=nlut[data["natural_tokens"][j]]
                x=natural.gather(np.asarray([t]))
                z,q=x["z"],x["query"]
                aux=torch.from_numpy(np.array(status[t:t+1],copy=True))
            actual,anchored=loaded.bank.all(z,q,aux,True)
            if not np.array_equal(actual[0].view(np.uint32),data[name+"_commands"][j].view(np.uint32)):
                raise ValueError("Comparing a new reference changed an original actual command")
            old=choices(loaded.selector.evidence(features(z,actual,aux)),loaded.selector.rule)
            if old[0]!=3 or not np.isfinite(anchored).all():
                raise ValueError("False trigger or invalid anchored command")
            cmds.append(anchored[0])
        changed[name]=(take,np.asarray(cmds,np.float32).reshape(len(take),8,3))
    out=ROOT/(role+"-engineering" if smoke else role)
    out.mkdir(parents=True,exist_ok=True)
    payload=out/"effects.npz"
    atomic_file(payload,lambda f:np.savez(f,**selected,
                **{side+"_new":p for side,(_,p) in changed.items()},**{side+"_affected":ids for side,(ids,_) in changed.items()}))
    log=out/"source-forecast.json"
    unchanged(log,{"assembled":bind(payload),"same_original_selector":bound["original_recorder"],
              "causal_source":bind(FOUR/role/"four-source-pack.json"),"shifted_actor_input":bind(EXTERNAL/"expanded"/role/"forecast.json"),
              "affected":{side:len(t) for side,(t,p) in changed.items()},"bits_of_unaffected_commands_preserved":True,"smoke":smoke})
    print(role,{side:len(z[0]) for side,z in changed.items()},flush=True)


_SETTINGS=None


def reactor():
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
        os.environ[key]="1"
    sys.path.insert(0,str(TASK/"src/edge_external"))
    import offset_native_cache as engine
    global _SETTINGS
    _SETTINGS=engine.runtime()(2,navhard=True)


def actual(action):
    token,ref,sent=action
    import offset_native_cache as engine
    exact=certified(ref["exact_cache"])
    if ref["source_frame_type"]!="SYNTHETIC" or ref["real_source_token"]!=token:
        raise ValueError("The anchored execution must use the frozen true moved source initial state")
    points=engine.play(lzma.decompress(exact.read_bytes()),sent,_SETTINGS,trace=False)
    scores=[points["source_Diagnostic_noEC"],*[points["native_components"][k] for k in FIELDS[1:]]]
    return scores,{"token":token,"physical_cache":ref["exact_cache"],
                   "sent":points["same_local_input_command_sha256"],"real_IDM_states":points["actual_ego_states_sha256"]}


def native(role,smoke=False):
    out=ROOT/(role+"-engineering" if smoke else role)
    capture=read(out/"source-forecast.json")
    data=buffers(role)
    with np.load(certified(capture["assembled"]),allow_pickle=False) as source:
        ni,oi=[source[k+"_affected"] for k in ("natural","moved")]
        nc,oc=[source[k+"_new"] for k in ("natural","moved")]
    v1=out/"natural-v1"
    token=data["natural_tokens"][ni]
    if not v1.exists():
        path=out/"factor-native-input.npz"
        atomic_file(path,lambda f:np.savez(f,tokens=token,poses=nc[:,None],candidate_ids=np.zeros((len(ni),1),np.int64)))
        with TemporaryDirectory(dir=out) as temp:
            staging=Path(temp)/"v1"
            workers=max(1,min(14,len(ni),len(os.sched_getaffinity(0))))
            subprocess.run([sys.executable,"-Bu","src/score_candidates.py","--protocol","v1","--split","TRAIN","--input",str(path),
                            "--batch-size","1","--verify-per-scene","1","--workers",str(workers),"--output",str(staging)],cwd=TASK,check=True)
            staging.rename(v1)
    proof=read(v1/"complete.json")
    if not np.array_equal(np.load(v1/"tokens.npy",allow_pickle=False),token) or proof["verified"]!=len(token):
        raise ValueError("Different affected true source observations in v1")
    actual_v1=100*np.load(v1/"metrics.npy",allow_pickle=False)[:,0,proof["metric_names"].index("score")]
    parent=EXTERNAL/"expanded"/role/"early/true/complete.json"
    episode=read(parent)["episode_receipts"]
    to_score=[]
    for j,command in zip(oi,oc,strict=True):
        who=data["moved_tokens"][j]
        doc=read(certified(episode[who]))
        to_score.append((who,doc["cache_evidence"],command))
    with ProcessPoolExecutor(max_workers=min(12,len(to_score)),mp_context=multiprocessing.get_context("spawn"),initializer=reactor) as pool:
        results=list(pool.map(actual,to_score,chunksize=2))
    responds=out/"changed-native-measurements.npz"
    atomic_file(responds,lambda f:np.savez(f,natural_idx=ni,moved_idx=oi,clean_v1=actual_v1,native_moved=100*np.asarray([v for v,_ in results])))
    unchanged(out/"source-scored.json",{"fixed_unchanged_original":capture["same_original_selector"],"inputs":bind(out/"source-forecast.json"),
              "outputs":bind(responds),"original_correct_cache_received_from":bind(parent),
              "four_second_source_native_IDM_physical_changes":[r for _,r in results],"source_v1":bind(v1/"complete.json")})
    print(role,"scored",len(ni),len(oi),flush=True)


def report():
    frozen=prepare()
    observations={}
    for role in ROLES:
        out=ROOT/role
        d=buffers(role)
        man=read(out/"source-scored.json")
        with np.load(certified(man["outputs"]),allow_pickle=False) as p:
            v={k:p[k].copy() for k in p.files}
        live=read(out/"source-forecast.json")
        with np.load(certified(live["assembled"]),allow_pickle=False) as commands:
            clean,moved=[commands[k].copy() for k in ("natural","moved")]
        peer=read(EXTERNAL/"expanded"/role/"early/recovery-fourth/complete.json")
        with np.load(certified(peer["data"]),allow_pickle=False) as t:
            source=100*t["labels"][:,:,[(t["metric_names"]==field).nonzero()[0].item() for field in FIELDS]]
            roles=read(EXTERNAL/"expanded"/role/"forecast.json")["exact_rows"]
            who=[roles[k]["named_observation"]["moved"]["token"] for k in t["source_index"]]
            keys={k:i for i,k in enumerate(who)}
            grids=source[[keys[k] for k in d["moved_tokens"]]]
        a,b=np.arange(len(clean)),np.arange(len(moved))
        logged=d["natural_v1"]
        y=logged[a,clean]
        x=grids[b,moved]
        x_fixed=grids[b,np.where(moved==3,1,moved)]
        y_fixed=logged[a,np.where(clean==3,1,clean)]
        x_anchor=x.copy()
        y_anchor=y.copy()
        x_anchor[v["moved_idx"]]=v["native_moved"]
        y_anchor[v["natural_idx"]]=v["clean_v1"]
        scores={DIRECT:{"natural_v1":float(y.mean()),"shifted":dict(zip(FIELDS,x.mean(0).tolist(),strict=True))}}
        for mode,candidates,complete_v1 in zip(MODES,(x_fixed,x_anchor),(y_fixed,y_anchor),strict=True):
            paired={k:intervals(candidates[:,i]-x[:,i],d["moved_log"]) for i,k in enumerate(FIELDS)}
            plain=intervals(candidates[:,0]-grids[:,2,0],d["moved_log"])
            logs=intervals(complete_v1-logged[:,2],d["natural_log"])
            qualified=(float(complete_v1.mean())>=94 and logs["value"]>=-.55 and plain["value"]>=2 and paired[FIELDS[0]]["value"]>=-1
              and max(paired[k]["value"] for k in FIELDS[1:3])>=.25 and min(paired[k]["value"] for k in FIELDS[1:4])>=-.5)
            scores[mode]={"natural_v1":float(complete_v1.mean()),"shifted":dict(zip(FIELDS,candidates.mean(0).tolist(),strict=True)),
                          "paired_vs_direct":paired,"native_vs_fixed_ordinary":plain,"v1_vs_fixed_ordinary":logs,
                          "source_gate":bool(qualified)}
        observations[role]={"native_source":bind(out/"source-scored.json"),"models":scores,
                            "source_natural":len(a),"source_moved":len(b),"recorder_choice_fourth_moved":int(np.count_nonzero(moved==3)),
                            "recorder_choice_fourth_natural":int(np.count_nonzero(clean==3))}
    chosen=[a for a in MODES if observations["confirm"]["models"][a]["source_gate"]]
    unchanged(ROOT/"accepted.json",{"frozen":bind(LOCK),"original_readout":frozen["original_recorder"],"phases":observations,
              "matched_source_qualified_for_target":chosen})
    print(observations["confirm"],chosen,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","capture","native","smoke","report"))
    p.add_argument("--role",choices=ROLES)
    a=p.parse_args()
    if a.phase in ("prepare","report"):
        (prepare if a.phase=="prepare" else report)()
    elif a.phase=="smoke":
        capture("confirm",smoke=True)
        native("confirm",smoke=True)
    else:
        (capture if a.phase=="capture" else native)(a.role)
