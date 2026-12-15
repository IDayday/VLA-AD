"""Freeze one PDM subset using only candidate-side features and deterministic tie breaks."""
import argparse
import json
from collections import Counter
from hashlib import sha256

import numpy as np
import pandas as pd
from filtering import TAGS, TARGETS, classify
from source_data import ROOT, load_candidates, digest, write, read, SEED

DEST=ROOT/"data"
STATE=["x","y","x_past","y_past","lat0","yaw0","speed","history_turn","exit_time"]
PRIORITY=("curve","interaction","recovery","braking","junction","obstacle","ordinary")
COLUMNS=["tag_"+k for k in TAGS]


def enriched():
    data=pd.read_pickle(ROOT/"work/qualified.pkl")
    states=pd.DataFrame(read(ROOT/"work/initial-0.json"),
                        columns=["child","sha","x","y","x_past","y_past","t"])
    assert states.child.equals(data.child) and states.sha.equals(data.source_sha)
    data=data.join(states.drop(columns=["child","sha"]))
    data=classify(data)
    data["eligible"]=data.quality_ok & data[COLUMNS].any(axis=1)
    data["labels"]=data[COLUMNS].values @ (1<<np.arange(len(TAGS)))
    data["best"]=data[["rank_"+k for k in TAGS]].max(axis=1)
    data["log_size"]=data.groupby("log").child.transform("size")
    data["bonus"]=.035*(data.steer!="straight")+.025*(data.speed>10)-.045*(data.log_size/2000).clip(upper=1)
    # Prefer smooth joins to history. Retain a lower penalty for documented urgent corrections.
    support=data.corrected | data.cross_traffic | (data.exit_time<=1.5)
    data["transition_cost"]=(.11*(data.jump/3).clip(0,1.5) + np.where(support,.11,.31)*(data.jump>3)
                             +.13*(data.margin4<.1)+.14*(data.quality<.88)+.10*(data.residual>1.8))
    data["bonus"]-=data.transition_cost
    data["merit"]=data.best+data.bonus
    return data


def distinct(left,right):
    # Compare both ends of the real 1.5 s history as well as the start state.
    return ((np.hypot(left[...,0]-right[...,0],left[...,1]-right[...,1])>=1.0)
            | (np.hypot(left[...,2]-right[...,2],left[...,3]-right[...,3])>=1.0)
            | (abs(left[...,4]-right[...,4])>=.40)
            | (abs(left[...,5]-right[...,5])>=3.0)
            | (abs(left[...,6]-right[...,6])>=.8)
            | (abs(left[...,7]-right[...,7])>=2)
            | ((np.minimum(left[...,8],right[...,8])<=2) & (np.maximum(left[...,8],right[...,8])==4)))


def fast_choices(data,limit):
    # Compare at most ten possible pairs per parent; allow the highest-quality singleton.
    fast=data[data.eligible & data.fast].sort_values(["merit","tie"],ascending=[False,True])
    first=fast.drop_duplicates("parent").index
    pairs=fast[["parent"]].reset_index().merge(fast[["parent"]].reset_index(),on="parent")
    a,b=pairs.index_x.to_numpy(),pairs.index_y.to_numpy()
    state=data[STATE].to_numpy()
    valid=(a<b)&distinct(state[a],state[b])
    pairs=pairs.loc[valid].copy()
    scores=data.merit.to_numpy()
    pairs["value"]=scores[a[valid]]+scores[b[valid]]
    top=pairs.sort_values(["value","index_x","index_y"],ascending=[False,True,True]).drop_duplicates("parent")
    top["gain"]=top.value-top.parent.map(fast.drop_duplicates("parent").set_index("parent").merit)
    top=top.sort_values(["gain","parent"],ascending=[False,True])
    capacity=len(first)+len(top)
    top=top.iloc[:max(0,limit-len(first))]
    singles=first[~data.parent.loc[first].isin(top.parent)]
    indexes=np.r_[singles,top.index_x,top.index_y].astype(int)
    return indexes,capacity


def select(data):
    fast,capacity=fast_choices(data,26000)
    print("fast capacity",capacity,"used",len(fast),flush=True)
    selected={}
    available=TARGETS.copy()
    # Deal with single-tag fast scenes first, then preferentially match specialty tags.
    high=data.loc[fast].copy()
    high["choices"]=high[COLUMNS].sum(axis=1)
    order=high.sort_values(["choices","merit","tie"],ascending=[True,False,True])
    for i,labels in zip(order.index,order.labels):
        for k in PRIORITY:
            if available[k]>0 and labels & (1<<TAGS.index(k)):
                selected[i]=k
                available[k]-=1
                break
    print("unfilled after fast",available,flush=True)
    low=data[data.eligible & ~data.fast].copy()
    state=data[STATE].to_numpy()
    parents=data.parent.to_numpy()
    used={}
    for i in selected:
        used.setdefault(parents[i],[]).append(i)
    # In each stratum prefer previously unseen parents and avoid domination by one log.
    log_counts=Counter(data.loc[list(selected),"log"])
    logs=data.log.to_numpy()
    for k in PRIORITY:
        candidates=low[low["tag_"+k]].copy()
        candidates["utility"]=candidates["rank_"+k]+candidates.bonus
        candidates=candidates.sort_values(["utility","tie"],ascending=[False,True])
        target=available[k]
        for permitted in [1,2]:
            for i in candidates.index:
                if available[k]==0:
                    break
                prior=used.get(parents[i],[])
                if i in selected or len(prior)>=permitted or log_counts[logs[i]]>=650:
                    continue
                if prior and not distinct(state[prior[0]],state[i]):
                    continue
                selected[i]=k
                used.setdefault(parents[i],[]).append(i)
                log_counts[logs[i]]+=1
                available[k]-=1
            if not available[k]:
                break
        print(k,target,"remaining",available[k],flush=True)
    assert sum(available.values())==0,available
    data["main"]=pd.Series(selected).reindex(data.index).fillna("")
    data["selected"]=data.main!=""
    data["decision"]=np.select([~data.quality_ok,~data.eligible, data.selected],
                                [data.reason,"outside_tags","selected"],default="quota_or_diversity")
    return capacity


def summarize(data):
    turning=data[(data.speed>2)&(data.speed<=10)&data.history_turn.abs().between(2,10)]
    return dict(turn_cohort=len(turning),turn_jump_over3=int((turning.jump>3).sum()),
                rows=len(data),parents=int(data.parent.nunique()),logs=int(data.log.nunique()),
                above5=int(data.fast.sum()),above10=int((data.speed>10).sum()),
                teacher_score=float(data.score.mean()),mean_jump=float(data.jump.mean()),
                jump_over3=float((data.jump>3).mean()),quality=float(data.quality.mean()),
                turns=data.steer.value_counts().to_dict(),max_per_log=int(data.log.value_counts().max()))


def validate(data):
    selected=data[data.selected]
    assert len(selected)==65000 and selected.child.is_unique
    assert selected.main.value_counts().to_dict()==TARGETS
    assert selected.quality_ok.all() and (selected["flags"]=="").all()
    assert selected.images.eq(20).all() and selected.image_sha.is_unique
    assert selected.source_sha.is_unique and selected.fingerprint.is_unique
    assert selected.partition.str.contains("_pdm_").all()
    for k in TAGS:
        assert selected.loc[selected.main==k,"tag_"+k].all()
    assert selected.parent.value_counts().max()<=2
    paired=selected[selected.parent.duplicated(keep=False)].sort_values("parent")
    assert distinct(paired[STATE].values[::2],paired[STATE].values[1::2]).all()
    assert (selected[["no_at_fault_collisions","drivable_area_compliance","driving_direction_compliance",
                      "time_to_collision_within_bound","comfort"]]==1).all().all()
    return selected


def publish(data,capacity,verify):
    selected=validate(data)
    rows=load_candidates()
    assert data.child.tolist()==[row[2] for row in rows]
    roster=[rows[i] for i in selected.index]
    signature=sha256((json.dumps(roster,separators=(",",":"))+"\n").encode()).hexdigest()
    stats=dict(status="PASS",seed=SEED,candidates=summarize(data),qualified=summarize(data[data.quality_ok]),
               eligible=summarize(data[data.eligible]),selected=summarize(selected),
               decisions=data.decision.value_counts().to_dict(),fast_capacity=capacity,
               by_class={k:summarize(selected[selected.main==k]) for k in TAGS},
               selected_per_parent=selected.parent.value_counts().value_counts().to_dict(),
               selected_per_partition=selected.partition.value_counts().to_dict(),
               retained_single_correction=int(selected.single_correction.sum()),
               risk_count=int(selected.risk.sum()),labels=selected[COLUMNS].sum().to_dict(),
               roster_sha256=signature,teacher_sha256=digest(DEST/"teacher.csv.gz"))
    print(json.dumps(stats["selected"]),stats["decisions"],signature)
    assert stats["selected"]["above5"]>=26000 and stats["selected"]["above5"]<=29250
    out=DEST/"simscale-pdm-65k.json"
    if verify:
        assert digest(out)==signature and read(out)==roster
        index=pd.read_csv(DEST/"selected.csv",dtype={"child":str})
        assert index.child.to_list()==selected.child.to_list() and index.main.to_list()==selected.main.to_list()
        assert json.loads(json.dumps(stats))==read(ROOT/"records/selection.json")
        write(ROOT/"records/replay.json",dict(status="PASS",sha256=signature,identical_ids_and_order=True,
              identical_labels=True,identical_statistics=True,count=len(index)))
        return
    write(out,roster)
    assert digest(out)==signature
    selected[["child","parent","log","partition","main","speed","steer","score","jump","quality",
              "single_correction","lat0","lat4","yaw0","yaw4","margin0","margin4","exit_time",
              "image_sha","source_sha",*COLUMNS]].to_csv(DEST/"selected.csv",index=False)
    data.to_csv(DEST/"candidate-audit.csv.gz",index=False,compression=dict(method="gzip",compresslevel=1))
    write(ROOT/"records/selection.json",stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    data=enriched()
    capacity=select(data)
    if args.preview:
        print(summarize(validate(data)))
        print(pd.crosstab(data[data.selected].main,data.fast))
    else:
        publish(data,capacity,args.verify)
