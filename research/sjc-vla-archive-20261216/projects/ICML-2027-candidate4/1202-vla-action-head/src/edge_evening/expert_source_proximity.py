"""Compare existing dual-target readouts to the verified single-sample G2 source archive."""

from pathlib import Path

import numpy as np
import torch

from capture import TRAIN, bound_train, past_state
from dense_eval import Base
from local_consensus import predict_batch
from local_controls import commands, NOMINEE
from local_locomotion import chords, TASK
from transfer_new import digest, read, unchanged


RAW=TASK/"runtime/edge-expert-distill/capture"
OUT=TASK/"runtime/edge-expert-behavior-resource-audit"
TRANSFER="behavior-local-pull-e80-r400"
FIXED=(NOMINEE,TRANSFER,"same-epsilon-ungated","same-gate-winner-pull")


def motion_scores(y, target, recorded, cohort):
    plan=y[cohort]; a=target[cohort]; b=recorded[cohort]
    d=plan-a
    u=chords(plan)[0]
    return {"scenes":len(a),"expert_ade_m":float(np.linalg.norm(d[...,:2],axis=-1).mean()),
            "expert_wrapped_yaw_mean_rad":float(np.abs(np.arctan2(np.sin(d[...,2]),np.cos(d[...,2]))).mean()),
            "recorded_ade_m":float(np.linalg.norm(plan[...,:2]-b[...,:2],axis=-1).mean()),
            "plans_progress_over_half_m_first_second":int((u[:,:2].sum(1)>.5).sum()),
            "plans_with_any_negative_longitudinal_segment":int((u<-.02).any(1).sum())}


def main():
    source=read(RAW/"complete.json"); archived=RAW/"commands.npz"
    if source["rows"]!=5120 or source["commands"]!=digest(archived):
        raise ValueError("The frozen single-sample native expert source changed")
    with np.load(archived,allow_pickle=False) as cached:
        tokens=cached["tokens"].astype(str); teachers=cached["poses"]
    f, index, _, sig=bound_train("sft-g2","fit"); positions={t:i for i,t in enumerate(f.tokens.astype(str))}
    rows=np.asarray([positions[t] for t in tokens]); actual=past_state(index[rows]);
    ground=np.load(TRAIN/"gt.npy",mmap_mode="r",allow_pickle=False)[index[rows]]
    sessions=np.load(TRAIN/"session.npy",mmap_mode="r",allow_pickle=False)[index[rows]].astype(str)
    causal=np.abs(actual[:,16])<.5
    x=chords(ground)[0]; reverse=x<-.02
    selections={"all":np.ones(len(tokens),dtype=bool),"observed_low_speed":causal,
                "recorded_restart":causal&(x[:,:2].sum(1)>.5)&(x.sum(1)>2),
                "recorded_reverse":(reverse[:,:-1]&reverse[:,1:]).any(1)}
    torch.set_num_threads(6); model=Base(); results={a:[] for a in FIXED}
    with torch.inference_mode():
        for start in range(0,len(rows),48):
            take=slice(start,start+48); observed=f.gather(rows[take]); y,_,score,_=model(observed["z"],observed["query"],torch.from_numpy(actual[take]))
            p,s=y.numpy(),score.numpy(); result=commands(p,s)[0]
            result[TRANSFER]=predict_batch(p,s,[TRANSFER])[TRANSFER]
            for a in results:
                results[a].append(result[a])
    outputs={k:np.concatenate(v) for k,v in results.items()}
    outputs.update({"native-expert-single-seed":teachers[:,0],"historical-single-DrivoR":teachers[:,1]})
    proof={"status":"READ_ONLY_SOURCE_EXPERT_PROXIMITY_COMPLETE","observations":len(tokens),"recordings":len(set(sessions)),
           "description":"Source A descriptive comparison on existing exposure. No target score, new fit or policy nomination.",
           "native_single_seed":20261122,"causal_feature_acceptance":sig,"source_commands":digest(archived),
           "source_contract":digest(RAW/"complete.json"),"frozen_behavior_source":digest(TASK/"runtime/edge-local-consensus/frozen-policy.json"),
           "cohorts":{c:{"scenes":int(m.sum()),"recordings":len(set(sessions[m])),
                  "policies":{name:motion_scores(plan,teachers[:,0],ground,m) for name,plan in outputs.items()}} for c,m in selections.items()}}
    unchanged(OUT/"source-proximity.json",proof)
    print({c:{k:v["expert_ade_m"] for k,v in d["policies"].items()} for c,d in proof["cohorts"].items()},flush=True)


if __name__=="__main__":main()
