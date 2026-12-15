"""Stress-test the best common action with a wider longitudinal choice set."""

import argparse
import time

import numpy as np

from feedback_data import TASK,save_arrays,save_json
from motion_evidence import ci_factory
from motion_observed import collect,read
from motion_price import model,subset
from world_action_menu import longitudinal_menu
from world_motion_design import moving_boxes
from world_pair_physics import DT,library,rollout_ego,signed_margin

ROOT=TASK/"inputs/world-motion"
OUT=TASK/"results/motion-action-range"


def decelerate(ego,frac,limit,steps=16):
    v=float(ego[3])
    target=frac*v
    result=np.zeros((steps,2))
    for i in range(steps):
        a=float(np.clip((target-v)/DT,-limit,1.))
        result[i,0]=a
        v+=DT*a
    return result


def cells():
    cases=read(ROOT/"manifest.json")["cases"]
    labels={r["id"]:r for r in read(TASK/"results/world-motion/common-menu.json")["rows"]}
    _,pairs=library()
    base=["proceed","yield45","yield75","yield25","stop4"]
    additional=[f for f in range(0,101,5) if f not in (25,45,75)]
    names=[*base,*[f"speed{n}" for n in additional]]
    scores=[]
    contacts=[]
    distances=[]
    for c in cases:
        y=labels[c["id"]]
        ego=np.asarray(y["ego"])
        controls=[*longitudinal_menu(ego,16),decelerate(ego,.75,2),decelerate(ego,.25,2),decelerate(ego,0.,4),
                  *[decelerate(ego,z/100.,2) for z in additional]]
        tracks=[rollout_ego(ego,u) for u in controls]
        distance=np.array([np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).sum() for path in tracks])
        actor=c["actor_anchor"]
        hit=np.zeros((2,len(tracks)),dtype=bool)
        for w,level in enumerate(("slow","fast")):
            boxes=moving_boxes(np.asarray(actor["xy_m"]),actor["yaw_rad"],pairs[c["pair_id"]]["added_actor"]["wlh_m"],
                               c["speed_m_s"][level],np.arange(17)*DT)
            for a,path in enumerate(tracks):
                hit[w,a]=any(signed_margin(p,b)<=0 for p,b in zip(path,boxes,strict=True))
        r=100*(~hit)*distance[None,:]/distance.max()
        if not np.allclose(r[:,:2],y["h4"]["score"],atol=1e-7):raise ValueError("Source two actions failed parity")
        scores.append(r);contacts.append(hit);distances.append(distance)
    g=np.array([c["group"] for c in cases]);f=np.array([c["fold"] for c in cases]);s=np.asarray(scores)
    save_arrays(OUT/"cells.npz",id=np.array([c["id"] for c in cases]),group=g,fold=f,actions=np.array(names),
                reward=s,contact=np.asarray(contacts),distance=np.asarray(distances))
    result={}
    for pop,ix in (("all",np.ones(len(s),bool)),("dev",f<3),("heldout",f==4)):
        ci=ci_factory(g[ix]);result[pop]={}
        for k in (2,5,len(names)):
            r=s[ix,:,:k]
            oracle=r.max(2).mean(1);fixed=r.mean(1).max(1)
            result[pop][str(k)]={"best_fixed":ci(fixed),"perfect_history":ci(oracle),"opportunity":ci(oracle-fixed),
                                 "strict_opportunity_states":int((oracle-fixed>1e-7).sum()),"cases":int(ix.sum())}
    save_json(OUT/"physical.json",result)


def fit(x,r,z):
    diff=r-r[:,:,:1]
    head=model(x["static"],diff.mean(1))
    nx=x["temporal"].shape[-1]
    temporal=model(x["temporal"].reshape(-1,nx),diff.reshape(-1,r.shape[-1]))
    st=head.predict(z["static"]).argmax(-1)
    hi=temporal.predict(z["temporal"].reshape(-1,nx)).argmax(-1).reshape(-1,2)
    return st,hi


def learn(channel,profile):
    src=collect("constant",channel)
    z=src if profile=="constant" else collect("endpoints",channel)
    with np.load(OUT/"cells.npz") as cells:
        ids={v:i for i,v in enumerate(cells["id"])}
        r=cells["reward"][:,:,:5]
    source=r[[ids[s] for s in src["parent"]]]
    observed=r[[ids[s] for s in z["parent"]]]
    st=np.zeros(len(observed),int);hi=np.zeros((len(observed),2),int)
    for f in np.unique(z["fold"]):
        tr=src["fold"]!=f;te=z["fold"]==f
        if set(src["group"][tr])&set(z["group"][te]):raise ValueError("Repeated reconstruction")
        st[te],hi[te]=fit(subset(src,tr),source[tr],subset(z,te))
    def summary(ix,stat,hist):
        v=observed[ix];i=np.arange(len(v))[:,None];w=np.arange(2)[None,:]
        base=v[i,w,stat[:,None]].mean(1);tem=v[i,w,hist].mean(1)
        ci=ci_factory(z["group"][ix]);fixed=v.mean(1).max(1)
        return {"cases":len(base),"static":ci(base),"history":ci(tem),"net":ci(tem-base),
                "history_unique":ci(tem-fixed),"changed":int((hist[:,0]!=hist[:,1]).sum())}
    all_rows=np.ones(len(st),bool);tr=src["fold"]<3;te=z["fold"]==4
    ss,hh=fit(subset(src,tr),source[tr],subset(z,te))
    save_json(OUT/f"{channel}-{profile}.json",{"all_oof":summary(all_rows,st,hi),
              "train0to2_test4":summary(te,ss,hh)})
    save_arrays(OUT/f"{channel}-{profile}.npz",id=z["id"],group=z["group"],fold=z["fold"],static=st,history=hi,
                train0to2_test4_static=ss,train0to2_test4_history=hh)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--wait",action="store_true")
    args=a.parse_args()
    cells()
    for c in ("lite","lean_vla","tracker"):
        gate={"lite":"lite","lean_vla":"qwen","tracker":"rcnn"}[c]
        p=TASK/f"results/motion-analysis/{gate}/state.json"
        while not p.exists() or read(p)["available"]!=268:
            if not args.wait:break
            time.sleep(20)
        else:
            for profile in ("constant","endpoints"):learn(c,profile)
