"""Train a privileged-development camera range prior and compare it with camera-free baselines."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image

from acquisition_api import build_model,QuerySession
from acquisition_lazy_decision import identify as lazy
from decision_policy import answer,local_model,priority_from_progress
from hug_board import DIRECTORY,SOURCE,select
from hug_geometry import GAP_EDGES,LENGTH_EDGES,WIDTH_EDGES,geometry_states
from hug_choice import full_table
from hug_runner import OUT as HUGOUT,data_for
from hug_truth import route_public
from study_common import PILOT,TASK,digest,load,save

OUT=TASK/"results/visual-prior"
OBS=TASK/"inputs/hug/camera-prior-inputs.json"
MODELS={"frcnn":"world-rgb-tracker","ssd":"world-ssdlite"}


def current_view(row):
    path=SOURCE/"rendered"/row["id"]
    with ZipFile(path/"frames.zip") as f:
        names=[n for n in f.namelist() if n.startswith(row["factual_history"]+"/CAM_FRONT/") and n.endswith(".png")]
        last=max(names,key=lambda s:int(Path(s).stem))
        im=Image.open(BytesIO(f.read(last))).convert("RGB")
    rgb=sha256(im.tobytes()+str(im.size).encode()).hexdigest()
    exposure=load(path/"RENDER.json")["exposures"][-1]
    sensor=exposure["cameras"]["CAM_FRONT"]
    transform=np.linalg.inv(np.asarray(exposure["ego_se3"]))@np.asarray(sensor["c2w"])
    obs={"camera_offset":float(transform[2,3]),"front_rgb_sha":rgb,"exposure_step":int(exposure["step"])}
    assert obs["exposure_step"]==row["step"]
    for k,model in MODELS.items():
        root=PILOT/"results"/model
        t=load(root/"motion"/(row["id"]+".json"))["worlds"][row["factual_history"]]
        if t["rgb_ids"][-1]!=rgb:raise ValueError("Detector did not see the registered factual frame")
        det=load(root/"detections"/(rgb+".json"))
        focal=t["track"]["focal_box"]
        obs[k]={"pixel_width":None if focal is None else float(focal[2]-focal[0]),"fx":float(sensor["intrinsic"]["W"]/(2*np.tan(np.deg2rad(sensor["intrinsic"]["fovx"])/2))),
                "detector_s":det["seconds_uncached_cpu"],"weight":model}
    return obs


def camera_inputs():
    rows={v["id"]:current_view(v) for v in select("all")}
    save(OBS,{"raw_image_hash_checked":True,"rows":rows,"source":digest(__file__)},immutable=True)
    print({k:sum(v[k]["pixel_width"] is not None for v in rows.values()) for k in MODELS},flush=True)


def training_boxes(rows):
    boxes=[]
    for r in rows:
        c=load(DIRECTORY/"physical"/(r["id"]+".json"))
        ego=np.asarray(c["ego_states_prefix"][-1]["ego_box"])
        a=np.asarray(c["actor_boxes_prefix"]["slow"][-1])
        g=(a[:2]-ego[:2])@[np.cos(ego[-1]),np.sin(ego[-1])]
        boxes.append([a[4],a[3],g])
    return np.asarray(boxes)


def cells():
    return np.stack(np.meshgrid(*[(x[:-1]+x[1:])/2 for x in (LENGTH_EDGES,WIDTH_EDGES,GAP_EDGES)],indexing="ij"),axis=-1).reshape(-1,3)


def calibrate(rows,obs):
    box=training_boxes(rows)
    xyz=cells()
    base=np.zeros(len(xyz))
    for b in box:
        v=np.exp(-.5*np.square((xyz-b)/[1.5,.4,6.]).sum(axis=1))
        base+=v/v.sum()
    base=.9*base/len(box)+.1/len(base)
    fits={}
    for name in MODELS:
        residual=[]
        for r,(l,w,g) in zip(rows,box):
            ctx=obs[r["id"]];cam=ctx[name]
            if cam["pixel_width"] is None:continue
            depth=g-l*.5-ctx["camera_offset"]
            if depth>0:residual.append(np.log(depth*cam["pixel_width"]/(cam["fx"]*w)))
        center=float(np.median(residual)) if residual else 0.
        sigma=max(.12,1.4826*float(np.median(np.abs(np.asarray(residual)-center)))) if residual else .5
        fits[name]={"bias":center,"sigma":sigma,"n":len(residual)}
    b0=b1=0
    for r in rows:
        rec=load(HUGOUT/"development"/(r["id"]+".json"))
        f=np.asarray(rec["whitebox"]["foreground"],bool)
        y=np.asarray(rec["methods"]["exhaustive"]["values"],bool)
        for a in np.flatnonzero(rec["eligible"]):
            uncovered=y[~f[:,a],a]
            if len(uncovered):
                if not (uncovered==uncovered[0]).all():raise ValueError("No common development background bit")
                b1+=int(uncovered[0]);b0+=int(not uncovered[0])
    return xyz,base,fits,(1+b1)/(2+b1+b0)


def update(xyz,base,fit,obs,model):
    if model=="geometry_prior" or obs[model]["pixel_width"] is None:return base
    camera=obs[model]
    depth=xyz[:,2]-xyz[:,0]*.5-obs["camera_offset"]
    ratio=np.maximum(depth,1e-6)*camera["pixel_width"]/(camera["fx"]*xyz[:,1])
    likelihood=np.exp(-.5*np.square((np.log(ratio)-fit[model]["bias"])/fit[model]["sigma"]))
    post=base*likelihood
    if post.sum()==0:return base
    return .9*post/post.sum()+.1*base


def evaluate(r,fit_rows,obs):
    c,d,first,_,_=data_for(r)
    eligible=route_public(c,d["world_poses"][first])[1]
    p=d["local_xy_yaw"][first]
    s=geometry_states(p,d["displacement"])
    xyz,base,fits,pb=calibrate(fit_rows,obs)
    pr=priority_from_progress(p[:,-1,0])
    result={}
    y=full_table(r)[:,first]
    for camera in ("geometry_prior","frcnn","ssd"):
        weights=update(xyz,base,fits,obs[r["id"]],camera)
        m=build_model(s,eligible=eligible,weights=weights,p_background=pb)
        prior=m.start().marginal @ m.bits
        chosen=int(np.lexsort((pr,prior.sum(axis=1)))[0])
        table={}
        for policy in ("local_optimal","fixed","gbs","ec2","lookahead"):
            q=QuerySession(model=m,policy=policy)
            while (cell:=q.next_query()) is not None:q.observe(*cell,int(y[cell]))
            if not np.array_equal(q.labels(),y):raise ValueError("A sensor estimate changed a hard outcome")
            table[policy]=q.count_queries
        decision={}
        for key,mm in (("local",local_model(m)),("joint",m)):
            ans=lazy(mm,pr,lambda w,a:int(y[w,a]))
            if ans["winner"]!=answer(y,pr):raise ValueError("Incorrect visual-query decision")
            decision[key]=ans["n_queries"]
        result[camera]={"full_queries":table,"lazy_decision":decision,"prior_selected":int(first[chosen]),
                        "prior_failure_worlds":int(y[:,chosen].sum()),"prior_winner_correct":chosen==answer(y,pr),
                        "prior_bit_wrong":int(np.count_nonzero((prior.T>.5)!=y)),
                        "prior_brier":float(np.square(prior.T-y).mean()),"posterior_gap_mean":float(weights@xyz[:,2])}
    return {"id":r["id"],"split":r["split"],"source":digest(OBS),"fits":fits,"p_background":pb,
            "training_reconstructions":[q["id"] for q in fit_rows],"methods":result}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("inputs","replay"))
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.stage=="inputs":camera_inputs()
    else:
        obs=load(OBS)["rows"]
        dev=select("development",limit=2 if args.smoke else None)
        for row in (dev if args.smoke else select("confirmation")):
            result=evaluate(row,[r for r in dev if r["id"]!=row["id"]],obs)
            save(OUT/("smoke" if args.smoke else "confirmation")/(row["id"]+".json"),result)
