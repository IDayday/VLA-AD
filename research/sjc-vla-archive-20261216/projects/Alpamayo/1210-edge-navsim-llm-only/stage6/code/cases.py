"""Review the original nCoC epoch 4. None of these tables are inputs to selection."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path
import argparse
import json
import pickle

import numpy as np
import pandas as pd
from source_data import (TASK, ROOT, HARD_INDEX, BATCH4, global_planar, local_poses, frames_at,
                         read, write, digest, retry)

S4=TASK/"stage4"
CKPT=(TASK/"runs/train/checkpoint-5268").resolve()
SEED=20261121
OUT=ROOT/"records/cases"


def history_for_log(item):
    path, group=item
    frames=frames_at(path)
    positions={frame["token"]:i for i,frame in enumerate(frames)}
    result={}
    for case in group:
        token=case["token"]
        i=positions[token]
        clip=frames[i-3:i+1]
        assert [f["token"] for f in clip]==case["history_frame_tokens"]
        h=np.array([global_planar(f) for f in clip])
        result[token]=local_poses(h,h[3])
    return result


def nav_histories(hard):
    groups=defaultdict(list)
    histories={}
    if hard:
        for case in read(HARD_INDEX/"navhard-cases.json"):
            groups[case["raw_path"]].append(case)
        with ThreadPoolExecutor(8) as pool:
            for block in pool.map(history_for_log,groups.items()):
                histories.update(block)
    else:
        root=BATCH4/"selection/index"
        for token,log,i in read(root/"TEST.json"):
            groups[log].append((token,i))
        for log,items in groups.items():
            records=frames_at(root/f"{log}.inputs.pkl")[2]
            for token,i in items:
                histories[token]=records[i][0]
    return histories


def nav(hard):
    root=S4/"runs/navhard/plain/20261121" if hard else TASK/"runs/navtest/epoch-04"
    marker=read(root/"identity.json")
    assert Path(marker["checkpoint"])==CKPT and marker["seed"]==SEED
    folder=root/"v2"
    if hard:
        scores=pd.read_pickle(folder/"official-pair-scores.pkl").set_index("token")
    else:
        scores=pd.read_csv(folder/"scene-scores.csv",dtype={"token":str}).set_index("token")
        scores["v1"]=pd.read_csv(root/"v1/scene-scores.csv",dtype={"token":str}).set_index("token").score
    history=nav_histories(hard)
    assert scores.index.is_unique and set(scores.index)==set(history)
    def extract(p):
        with np.load(p) as data:
            plans=data["plan"]
            tokens=data["token"]
            assert int(data["seed"])==SEED
        raw=frames_at(folder/(p.stem+".pkl"))
        assert raw.token.to_list()==list(tokens)
        states=np.stack(raw.ego_simulated_states)
        begin=states[:,0,:3]
        displacement=states[:,5::5,:2]-begin[:,None,:2]
        c,s=np.cos(begin[:,2]),np.sin(begin[:,2])
        projected=np.stack([displacement[:,:,0]*c[:,None]+displacement[:,:,1]*s[:,None],
                            displacement[:,:,1]*c[:,None]-displacement[:,:,0]*s[:,None]],axis=-1)
        h=np.stack([history[t] for t in tokens])
        turn=-np.rad2deg(h[:,2,2])
        return pd.DataFrame(dict(token=tokens,speed=2*np.linalg.norm(h[:,2,:2],axis=1),
            previous_deg=turn,first_deg=np.rad2deg(plans[:,0,2]),jump=abs(np.rad2deg(plans[:,0,2])-turn),
            end_y=plans[:,-1,1],end_deg=np.rad2deg(plans[:,-1,2]),progress=raw.ego_progress,
            track_error=np.linalg.norm(projected[:,-1]-plans[:,-1,:2],axis=1),
            offroad=raw.drivable_area_compliance.eq(0),collision=raw.no_at_fault_collisions.lt(1),
            ttc=raw.time_to_collision_within_bound.lt(1),stage=raw.frame_type+1))
    with ThreadPoolExecutor(6) as pool:
        df=pd.concat(pool.map(extract,sorted((root/"pred").glob("*.npz")))).set_index("token")
    assert df.index.is_unique and set(df.index)==set(history)
    df=df.join(scores[["score","weight"] if hard else ["score","v1"]])
    df["failure"]=df.score.eq(0)
    df["event"]=np.select([df.offroad,df.collision,df.failure,df.ttc],["offroad","collision","other_zero","ttc"],default="positive")
    df["condition"]=np.select([df.previous_deg.abs()>=2,df.speed>5],["turning","fast_straight"],default="other")
    df["hard"]=(df.previous_deg.abs()>=2)|(df.speed>8)
    df["success"]=df.score>=.8
    return df.reset_index()


def navsafe(folder):
    receipt=read(folder/"accepted.json")
    metrics=read(folder/"navsafe_metrics.json")
    assert receipt["seed"]==SEED and receipt["token"]==folder.name and receipt["variant"]=="plain"
    trajectory=np.load(folder/"vehicle_states.npy",allow_pickle=False)[:,:2]
    plans=read(folder/"plan_records.json")
    measured=np.linalg.norm(np.diff(trajectory,axis=0),axis=1)/plans["sim_dt"]
    data=[x for x in plans["predictions"] if not x["is_warmup"]]
    if not data:
        raise ValueError(folder)
    gaps=[]
    for item in data:
        k=item["frame"]
        world=np.asarray(item["selected_world"])
        horizon=min(5,len(trajectory)-1-k,len(world)-1)
        if horizon>0:
            executed=trajectory[k+horizon]-trajectory[k]
            gaps.append(np.linalg.norm((world[horizon]-world[0])-executed))
    last=data[-1]
    plan=np.asarray(last["selected_ego"])
    scenario=metrics["scenario"]
    tags="|".join(scenario["taxonomy_leaf_names"])
    return dict(token=folder.name,score=receipt["driving_score"]/100,success=bool(receipt["success"]),
                failure=not receipt["success"],condition=tags,event=receipt["termination"],
                speed=float(np.mean(measured[8:18])) if len(measured)>8 else 0,
                terminal_speed=float(np.mean(measured[-10:])),end_y=plan[-1,0],
                track_error=float(np.mean(gaps[-4:])) if gaps else None,
                progress=metrics["driving_score_breakdown"]["route_completion_pct"]/100,
                hard=bool(scenario["has_inserted_actors"] or scenario["signal_override"] or
                          any(k in tags for k in ("Bicycle","Yield","Intersection","Pedestrian","T-Bone","Merge","Wrong-Way"))),
                edited=scenario["has_inserted_actors"],frame=metrics["termination"]["frame"])


def hugsim(folder):
    evidence=read(folder/"COMPLETE.json")
    assert Path(evidence["checkpoint"])==CKPT and evidence["seed"]==SEED
    raw=frames_at(folder/"data.pkl")[0]["frames"]
    metrics=evidence["raw_official_scores"]
    terminal=evidence["terminal"]
    poses=np.array([f["ego_box"][:2] for f in raw])
    speed=4*np.linalg.norm(np.diff(poses,axis=0),axis=1)
    gaps=[]
    for k in range(max(0,len(raw)-10),len(raw)-2):
        plan=raw[k].get("planned_traj")
        if plan and len(plan["traj"]) and plan["timestep"]==.5:
            gaps.append(np.linalg.norm(np.array(plan["traj"][0][:2])-poses[k+2]))
    mode=evidence["mode"].split("_")[0]
    collision=bool(terminal["collision"])
    short=metrics["rc"]<.5
    return dict(token=evidence["scenario_id"],score=metrics["hdscore"],condition=mode,
                domain=evidence["dataset"],speed=float(np.mean(speed[:4])) if len(speed) else 0,
                terminal_speed=float(np.mean(speed[-4:])) if len(speed) else 0,
                track_error=float(np.mean(gaps)) if gaps else None,collision=collision,
                event="collision" if collision else "low_completion" if short else "other",
                progress=metrics["rc"],nc=metrics["nc"],dac=metrics["dac"],ttc=metrics["ttc"],
                empty_first_view=any(not cam["has_nonzero_rgb"] for cam in evidence["first_cameras"].values()),
                truncated=terminal["truncated"],hard=mode in ("hard","extreme"),
                failure=short or collision,success=(metrics["rc"]>=.9 and not collision),frame=len(raw))


def closed_loop(kind):
    root=S4/"runs"/kind/"plain/20261121"
    receipt=read(S4/f"records/{kind}-plain-20261121.json")
    assert receipt["seed"]==SEED and Path(receipt["checkpoint"])==CKPT
    if kind=="navsafe":
        folders=sorted(p.parent for p in root.glob("*/accepted.json"))
        func=navsafe
    else:
        folders=sorted(p.parent for p in root.glob("episodes/*/*/COMPLETE.json"))
        func=hugsim
    with ThreadPoolExecutor(8) as pool:
        df=pd.DataFrame(list(pool.map(func,folders)))
    assert len(df)==receipt["coverage"]
    if kind=="navsafe":
        assert np.isclose(df.score.mean()*100,receipt["mean_driving_score"])
    else:
        assert np.isclose(df.score.mean(),receipt["scores"]["hdscore"])
    return df


def alpasim():
    folder=S4/"alpasim-handoff/complete-final"
    plan=read(folder/"plan.json")
    assert plan["seed"]==SEED and Path(next(m["checkpoint"] for m in plan["models"] if m["label"]=="plain"))==CKPT
    df=pd.read_csv(ROOT/"work/alpa.csv")
    assert set(df.token)=={s["clip"] for s in plan["scenes"]}
    df["failure"]=df.fault
    df["success"]=~df.fault & df.score.ge(.8)
    df["speed"]=df.initial_speed
    df["hard"]=(df.near<1)|(df.speed>10)
    df["event"]=np.select([df.offroad.notna()&df.collision_any.notna(),df.offroad.notna(),df.collision_any.notna()],
                          ["both","offroad","collision"],default="other")
    df["condition"]=np.where(df.near<1,"near","other")
    return df


def export(kind,df):
    assert df.token.is_unique and df.score.notna().all()
    df["speed_band"]=pd.cut(df.speed,[-np.inf,2,5,10,np.inf],labels=["0-2","2-5","5-10","10+"])
    df["outcome"]=np.select([df.failure,df.success&df.hard,df.success],
                            ["failure","hard_success","success"],default="partial")
    df.sort_values("token").to_csv(OUT/f"{kind}.csv",index=False)
    table=df.groupby(["condition","speed_band","outcome"],observed=True).size().reset_index(name="count")
    table.to_csv(OUT/f"{kind}-groups.csv",index=False)
    picks=df.sort_values("token").groupby(["condition","speed_band","outcome"],observed=True).head(1)
    picks.to_csv(OUT/f"{kind}-representatives.csv",index=False)
    print(kind,len(df),df.outcome.value_counts().to_dict(),df.event.value_counts().to_dict(),flush=True)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser()
    parser.add_argument("sets",nargs="*",default=["alpasim","navsafe","hugsim","navtest","navhard"])
    for name in parser.parse_args().sets:
        if name=="alpasim":
            data=alpasim()
        elif name.startswith("nav") and name!="navsafe":
            data=nav(name=="navhard")
        else:
            data=closed_loop(name)
        export(name,data)
