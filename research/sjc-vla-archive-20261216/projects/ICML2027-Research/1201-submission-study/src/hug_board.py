"""Freeze single-observation HUGSIM cohorts and physically continuous future interventions."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from study_common import PILOT,TASK,arrays,digest,load,save,stable_hash

SOURCE=PILOT/"inputs/world-motion"
DIRECTORY=TASK/"inputs/hug"
BOARD=DIRECTORY/"roster.json"
RULE=TASK/"notes/hug-design.md"
SALT="submission-feedback-hug-20261201-v1"
DT=.25
STEPS=16
WORLDS=("brake2","brake08","cruise","accelerate12","accelerate_then_brake","brake_then_accelerate")


def displacements(initial_speed):
    accels=np.array([[-2,-2],[-.8,-.8],[0,0],[1.2,1.2],[1.6,-2],[-1.6,2]],dtype=float)
    out=np.zeros((len(accels),STEPS+1))
    for w,pair in enumerate(accels):
        v=float(initial_speed)
        for t in range(STEPS):
            u=pair[int(t>=STEPS//2)]
            t0=DT if u==0 else min(DT,max(0.,((15 if u>0 else 0)-v)/u))
            final=v+u*t0
            out[w,t+1]=out[w,t]+v*t0+.5*u*t0*t0+final*(DT-t0)
            v=float(np.clip(final,0,15))
    if np.min(np.diff(out,axis=1)) < -1e-10:
        raise ValueError("Unexpected reversal in the registered traffic programs")
    return out


def freeze():
    manifest=SOURCE/"manifest.json"
    grouped=defaultdict(list)
    for c in load(manifest)["cases"]:
        grouped[c["group"]].append(c)
    strata=defaultdict(list)
    for group,rows in grouped.items():
        row=min(rows,key=lambda q:stable_hash(SALT,"state",q["id"]))
        strata[group.split("/")[0]].append(row)
    chosen=[]
    for dataset,rows in sorted(strata.items()):
        rows.sort(key=lambda q:stable_hash(SALT,"split",q["group"]))
        for j,c in enumerate(rows):
            ident=c["id"]
            factual=("slow","fast")[int(stable_hash(SALT,"factual",ident)[:6],16)%2]
            folder=SOURCE/"rendered"/ident
            record=load(folder/"RENDER.json")
            if record["case_id"]!=ident or not record["current_rgb_exact"]:
                raise ValueError(f"Invalid factual sensor receipt {ident}")
            seeds=[[int(stable_hash(SALT,ident,language,k)[:8],16)%2147483647 for k in range(2)] for language in ("greedy","sampled")]
            row={"id":ident,"group":c["group"],"dataset":dataset,"split":"development" if j<4 else "confirmation",
                 "factual_history":factual,"render_sha256":digest(folder/"RENDER.json"),"frames_sha256":record["frames_sha256"],
                 "step":c["decision_step"],"initial_speed":c["speed_m_s"][factual],"action_seeds":seeds,
                 "text_seed":int(stable_hash(SALT,"text",ident)[:8],16)%2147483647}
            chosen.append(row)
    chosen.sort(key=lambda q:stable_hash(SALT,"order",q["id"]))
    payload={"formula_salt":SALT,"source_sha256":digest(manifest),"rule_sha256":digest(RULE),
             "source_cohort":"known reconstruction backgrounds, newly decoded candidates and post-decision worlds",
             "worlds":list(WORLDS),"rows":chosen}
    save(BOARD,payload,immutable=True)
    print({part:sum(r["split"]==part for r in chosen) for part in ("development","confirmation")},flush=True)


def select(split,rank=0,shards=1,limit=None):
    if not 0<=rank<shards:raise ValueError("Incorrect shard")
    rows=load(BOARD)["rows"]
    if split!="all": rows=[r for r in rows if r["split"]==split]
    return rows[:limit][rank::shards]


def normalize_rows(rows):
    sys.path.insert(0,str(PILOT/"src"))
    import world_motion_inputs
    source={c["id"]:c for c in load(SOURCE/"manifest.json")["cases"]}
    for r in rows:
        dest=DIRECTORY/"physical"/(r["id"]+".json")
        if dest.exists():continue
        template=source[r["id"]]
        case=world_motion_inputs.normalize(template)
        assert case["id"]==r["id"] and template["group"]==r["group"] and case["pair_id"]==template["pair_id"]
        assert case["decision_step"]==r["step"] and case["group"]==case["clear"]["reconstruction"]==case["traffic"]["reconstruction"]
        keep=("id","pair_id","decision_step","clear","traffic","simulator_seed","ego_states_prefix","steering","actor_boxes_prefix","actor_asset_mount_height")
        case={k:case[k] for k in keep}
        case["group"]=r["group"]
        save(dest,case,immutable=True)
        print("normalized",r["id"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","normalize"))
    parser.add_argument("--split",choices=("development","confirmation","all"),default="all")
    parser.add_argument("--rank",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    if args.stage=="freeze":freeze()
    else:normalize_rows(select(args.split,args.rank,args.shards,args.limit))
