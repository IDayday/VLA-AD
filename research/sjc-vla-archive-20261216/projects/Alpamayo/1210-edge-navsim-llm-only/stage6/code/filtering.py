"""Build eligibility and difficulty tags using training inputs only. All distances in m, angles in deg."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np
import pandas as pd
from source_data import ROOT, digest, read, write

TAGS=("recovery","curve","interaction","junction","obstacle","braking","ordinary")
TARGETS=dict(zip(TAGS,(16250,13000,9750,9750,6500,3250,6500),strict=True))


def join_inputs():
    base=ROOT/"work"
    scores=pd.read_pickle(base/"teacher.pkl")
    files=sorted((base/"actors").glob("[0-9]*.json"))
    with ThreadPoolExecutor(max_workers=10) as pool:
        actors=pd.DataFrame.from_records([row for block in pool.map(read,files) for row in block])
    assert actors.child.equals(scores.child) and actors.source_sha.equals(scores.source_sha)
    assert len(actors)==237372 and actors.child.is_unique
    labels=Counter(key for names in actors.classes for key in names)
    write(ROOT/"records/classes.json",dict(clips=len(actors),clips_by_class=labels))
    actors["classes"]=actors.classes.str.join("|")
    return scores.join(actors.drop(columns=["child","source_sha"]))


def derive(d):
    # Training-only envelopes. A jump during a warranted correction is allowed.
    ref=read(ROOT/"records/real-reference.json")
    speedbin=np.digitize(d.speed,[2.,5.,10.])
    bending=d.history_turn.abs().ge(2).astype(int)
    bins=8*[None]
    for key,value in ref["bins"].items():
        i,k=map(int,key.split("-"))
        bins[2*i+k]=value["q99"]
    def q99(field):
        return np.array([row[field] for row in bins])[2*speedbin+bending]
    d["speed_bin"]=speedbin
    d["steer"]=np.select([d.end_yaw>12,d.end_yaw< -12],["left","right"],default="straight")
    d["fast"]=d.speed>5
    d["near_exit"]=d.exit_time<=2.5
    d["pressure"]=d.lat0.abs()+d.yaw0.abs()/10
    d["residual"]=d.lat4.abs()+d.yaw4.abs()/10
    d["gain"]=d.pressure-d.residual
    d["margin_gain"]=d.margin4-d.margin0
    d["cross_traffic"]=(d.cross_gap<4)|(d.cutin_gap<3)|(d.intrusion_gap<2)
    d["close_side"]=(d.lateral<2.5)&(d.moving_gap<2.5)
    d["object_gap"]=d[["static_gap","cone_gap","vru_gap"]].min(axis=1)
    d["risk"]=d.near_exit | (d.margin0<.65) | (d.pressure>1.25) | d.cross_traffic | (d.object_gap<1)
    # Route convergence, no late rebound or overshoot. Also test the intermediate 1/2/3 s poses.
    bounded=(d.lat4.abs()<1.0)&(d.yaw4.abs()<9)&(d.margin4>=.1)
    stable=(d.lat3.abs()<1.2)&(d.yaw3.abs()<13)&(d.residual < d.lat3.abs()+d.yaw3.abs()/10+.35)
    settles=(d.lat2.abs()+d.yaw2.abs()/10<d.pressure+.65)&(d.lat1.abs()<d.lat0.abs()+1.3)
    initial=(d.lat0.abs()>=.6)|(d.yaw0.abs()>=6)
    d["corrected"]=initial & (d.gain>.5) & bounded & stable & settles & (d.length>3.5)
    d["justified"]=d.corrected | d.near_exit | d.cross_traffic | (d.object_gap<1) | (d.margin0<.6)
    d["jump_ref"]=q99("jump")
    d["jump_ratio"]=d.jump/d.jump_ref
    d["jump_limit"]=np.where(d.justified,np.maximum(d.jump_ref*1.4,3.0),np.minimum(d.jump_ref,3.0))
    blocked=(d.signal | (d.lead_gap<10) | d.cross_traffic | (d.object_gap<2))
    incompatible=((d.cmd==0)&(d.end_yaw< -20))|((d.cmd==2)&(d.end_yaw>20))|((d.cmd==1)&(d.turn>55))
    # Absolute safety gates and conservative treatment of uncertain geometry.
    failures={
        "duplicate":d.fingerprint.duplicated(),
        "collision":d.no_at_fault_collisions<1,
        "offroad":d.drivable_area_compliance<1,
        "direction":d.driving_direction_compliance<1,
        "ttc":d.time_to_collision_within_bound<1,
        "comfort":d.comfort<1,
        "progress":(d.score<.85)|((d.length<1.5)&~blocked),
        "route":(d.route_progress< -1)|(d.route_progress>d.length+9)|(d.route_turn>160)|
                (d[[f"lat{i}" for i in range(5)]].abs().max(axis=1)>4.5)|(d.yaw0.abs()>50)|
                (d.yaw4.abs()>40)|(d.margin0<-.15)|(d.margin4<-.15),
        "navigation":incompatible|(d.cmd==3),
        "dynamics":(d.accel>q99("accel")*1.5)|(d.jerk>q99("jerk")*1.6)|
                   (d.lat_acc>q99("lat_acc")*1.25)|(d.max_turn>q99("max_turn")*1.35)|
                   (d.peak_speed>q99("peak_speed")*1.35),
        "boundary_jump":d.jump>d.jump_limit,
        "oscillation":d.swing>np.maximum(q99("swing")*1.3,10),
        "drift":((d.residual>d.pressure+1.4)&(d.residual>2)&~d.cross_traffic)|
                ((d.lat4*d.lat0<0)&(d.lat4.abs()>1.25)&(d.lat0.abs()>.65)&~d.junction)
    }
    masks=pd.DataFrame(failures)
    d["reason"]=np.select(list(failures.values()),list(failures),default="pass")
    d["failed_flags"]=["|".join(k for i,k in enumerate(failures) if mask&(1<<i))
                       for mask in masks.values @ (1 << np.arange(len(masks.columns)))]
    d["quality_ok"]=d.reason=="pass"
    d["quality"]=d.score-.055*d.jump_ratio.clip(0,2)-.025*(d.lat_acc/q99("lat_acc")).clip(0,2)-.012*d.residual.clip(0,3)
    return classify(d)


def classify(d):
    d["road"]=np.select([d.junction,d.route_turn>12],["junction","bend"],default="other")
    approach=d.near_exit & (d.margin4>.35) & (d.residual<1.1) & (d.lat3.abs()<1.) & (d.length>=5)
    # A safe preventative response also counts if following the recent course would leave the road.
    d["prevented"]=approach & (d.margin3>.1) & (d.jump<=3) & (d.residual<d.pressure+.35)
    d["tag_recovery"]=d.corrected | d.prevented | (approach & ((d.gain>.2)|(d.margin_gain>.4)))
    d["tag_curve"]=(d.route_turn>=7)&(d.turn>=4)&(d.length>=5)&(d.residual<1.9)
    d["tag_interaction"]=d.cross_traffic | d.close_side
    d["tag_junction"]=d.junction & ((d.cmd!=1)|(d.turn>=10)|(d.moving_gap<4)|d.signal) & (d.length>2)
    d["tag_obstacle"]=(d.object_gap<=2.5)&(d.length>3)&((d.turn>3)|(d.speed_drop>.6)|(d.margin0<1.5))
    d["tag_braking"]=(d.speed_drop>1)&((d.lead_gap<25)|(d.required_decel>.5)|d.signal)
    d["tag_braking"] |= (d.lead_gap<2.5*d.speed) & (d.speed_drop>.35) & (d.lead_gap>.5)
    d["tag_ordinary"]=(d.jump<=3)&(d.pressure<1.4)&(d.residual<1.2)&(d.turn<12)&~d.near_exit&~d.cross_traffic&(d.length>2)
    # Magnitudes first, then percentile within comparable speed and road contexts.
    raw={
      "recovery":d.gain.clip(0,3)+.6*d.near_exit+.4*d.margin_gain.clip(0,1),
      "curve":(d.speed*d.route_turn/100).clip(0,3)+d.near_exit+(1-d.margin0).clip(0,1),
      "interaction":1.5*d.cross_traffic+(3-d.moving_gap).clip(0,3)/3+(3-d.ttc).clip(0,3)/3,
      "junction":(d.route_turn/45).clip(0,1)+d.cross_traffic+(5-d.moving_gap).clip(0,5)/5+.5*d.signal,
      "obstacle":(3-d.object_gap).clip(0,3)/2+(d.speed_drop/3).clip(0,1)+.5*d.near_exit,
      "braking":(d.required_decel/3).clip(0,1)+(d.speed_drop/5).clip(0,1)+(15-d.lead_gap).clip(0,15)/15,
      "ordinary":d.quality
    }
    for name,intensity in raw.items():
        eligible=d.quality_ok & d["tag_"+name]
        percentile=intensity.where(eligible).groupby([d.speed_bin,d.road]).rank(pct=True)
        d["rank_"+name]=(.4*percentile+.6*((d.quality-.65)/.35).clip(0,1)).fillna(-1)
    return d


if __name__=="__main__":
    data=derive(join_inputs())
    data.to_pickle(ROOT/"work/derived.pkl")
    eligible=data[data.quality_ok]
    print(data.reason.value_counts())
    print("qualified",len(eligible),"fast",int(eligible.fast.sum()),"parents",eligible.parent.nunique())
    print(eligible.groupby("fast")[["tag_"+k for k in TAGS]].sum().T)
    print(eligible.groupby("steer").size())
